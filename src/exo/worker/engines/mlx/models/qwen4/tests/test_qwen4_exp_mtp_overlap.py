# pyright: reportAny=false, reportUnknownMemberType=false, reportPrivateUsage=false, reportUnusedFunction=false
"""The overlapped speculative loop (generator/mtp_overlap.py) on two real ranks: two
processes on this machine, joined by MLX's ring, each with half of a tiny Qwen4 model on the
CPU. A stand-in for the drafter makes its guesses right or wrong at chosen depths.

Which steps have 1, 2 or 3 rows differs from the loop without overlap, and with it the
rounding, so equal tokens alone would show little. Each run therefore reports the steps that
stood, and the test replays exactly those on the whole model in one process, where nothing
runs early and nothing is undone: the logits of every step and the caches at the end must be
the same bits. With every guess wrong the steps themselves are the other loop's, bit for bit.
"""

import json
import multiprocessing
import os
import socket
import tempfile
import time
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, cast

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.cache import ArraysCache
from mlx_lm.tokenizer_utils import TokenizerWrapper

from exo.shared.types.text_generation import TextGenerationTaskParams
from exo.shared.types.worker.shards import PipelineShardMetadata
from exo.worker.engines.mlx.auto_parallel import pipeline_auto_parallel
from exo.worker.engines.mlx.generator import mtp_overlap, mtp_speculative
from exo.worker.engines.mlx.models.qwen4.qwen4_exp import (
    Model,
    QSAKVCache,
    Qwen4MoeModel,
)
from exo.worker.engines.mlx.models.qwen4.qwen4_exp_mtp import MTPTracker
from exo.worker.engines.mlx.models.qwen4.tests.test_qwen4_exp import (
    TINY,
    _attached_tiny_model,
)
from exo.worker.engines.mlx.models.qwen4.tests.test_qwen4_exp_mtp import (
    _random_head,
    _Tokenizer,
)
from exo.worker.engines.mlx.types import KVCacheType
from exo.worker.engines.mlx.types import Model as ExoModel

LAYERS, SPLIT = 8, 4
# Both stages hold recurrent and attention layers; the n-gram layer is on the first
CONFIG: dict[str, object] = TINY | {
    "num_hidden_layers": LAYERS,
    "layer_types": ["linear_attention"] * 2
    + ["full_attention", "linear_attention"] * 3,
}
# 230 cached tokens: the runs cross the caches' growth at 256 and the indexer's budget is
# long exceeded, so attention is sparse and blocks complete inside early steps
PROMPT = [int(t) for t in np.random.default_rng(4).integers(0, 240, size=232)]
COUNT = 40
Loop = Literal["overlapped", "speculative"]
Guesses = Literal["right", "wrong", "mixed", "the head's", 1, 2, 3, 4, 5]


@dataclass(frozen=True)
class Run:
    loop: Loop = "overlapped"
    guesses: Guesses = "right"  # a number: wrong at that depth of the chain only
    rows: int = 3  # of a step that isn't started early
    early_rows: int = 2
    count: int = COUNT
    stop_after: int | None = None  # the caller closes the generator after these tokens
    eos: tuple[int, ...] = ()
    sampled: bool = False
    processed: bool = False  # with a logits processor that reads the tokens so far
    die: tuple[int, int] | None = None  # (rank, forward): that process ends there
    switched_on: tuple[bool, bool] = (True, True)
    only_seed: int | None = None
    seed: int | None = None


@dataclass
class Report:
    """What one rank reports of a run."""

    tokens: list[int] = field(default_factory=list)
    finish: str | None = None
    steps: list[tuple[list[int], int]] = field(default_factory=list)  # (inputs, kept)
    logits: list[np.ndarray] = field(default_factory=list)
    caches: list[list[np.ndarray]] = field(default_factory=list)
    offsets: tuple[int, int] = (0, 0)
    early: int = 0  # steps this rank ran and undid or saw confirmed
    mode: str = ""
    error: str = ""
    seconds: float = 0.0


def _model(directory: Path) -> Model:
    model = _attached_tiny_model(directory, Qwen4MoeModel, CONFIG)
    head = _random_head(model.language_model.args)
    object.__setattr__(model.language_model, "mtp", MTPTracker(head, None))
    object.__setattr__(model.model, "keep_streams", True)
    return model


def _greedy(logprobs: mx.array) -> mx.array:
    return mx.argmax(logprobs, axis=-1)


def _sampled(logprobs: mx.array) -> mx.array:
    return mx.random.categorical(logprobs * 0.5)


def _no_repeats(tokens: mx.array, logits: mx.array) -> mx.array:
    """A logits processor that rules out the last tokens."""
    logits[:, tokens[-20:]] = -1e9
    return logits


def _plain(model: Model) -> list[int]:
    cache = model.make_cache()
    model(mx.array([PROMPT[:-2]]), cache)
    logits = model(mx.array([PROMPT[-2:]]), cache)
    out = [int(_greedy(logits[:, -1]).item())]
    while len(out) < COUNT + 16:
        out.append(int(_greedy(model(mx.array([[out[-1]]]), cache)[:, -1]).item()))
    return out


def _contents(cache: object) -> list[np.ndarray]:
    """Everything of a layer's cache that a later step reads."""
    if isinstance(cache, QSAKVCache):
        end = int(cache.offset)
        assert cache.keys is not None and cache.values is not None
        assert cache.index_keys is not None
        parts = [cache.keys[:, :, :end], cache.values[:, :, :end]]
        parts.append(cache.index_keys[:, :end])
        # The pooled blocks the next call would keep (QSAIndexer.pooled_keys)
        if cache.pooled is not None and cache.pooled_from is cache.index_keys:
            parts.append(cache.pooled[:, : min(cache.pooled_blocks, end // 4)])
    else:
        assert isinstance(cache, ArraysCache)
        parts = [cast(mx.array, state) for state in cache.cache]
    return [np.array(p.astype(mx.float32)) for p in parts]


def _stand_in(
    model: Model, plain: list[int], guesses: Guesses, patch: pytest.MonkeyPatch
) -> None:
    """The drafter's calls keep its cache in step; what they answer is made up."""
    rng = np.random.default_rng(7)
    at = [0, 0]  # the first row's draft position in ``plain``; chained drafts so far
    real_draft, real_chain = model.spec_draft, model.spec_chain

    def guess(position: int, depth: int) -> int:
        right = plain[position] if position < len(plain) else 0
        wrong = (
            guesses == "wrong"
            or guesses == depth
            or (guesses == "mixed" and rng.random() > 0.8)
        )
        return (right + 1) % 240 if wrong else right

    def draft(
        next_tokens: mx.array, caches: Sequence[object], first: int = 0
    ) -> tuple[mx.array, mx.array]:
        _, probs = real_draft(next_tokens, caches, first)
        rows = int(next_tokens.shape[0])
        at[0] = model.spec_offsets(caches)[0] - rows + 2 - len(PROMPT)
        at[1] = 0
        drafts = [guess(at[0] + i, 1) for i in range(rows)]
        return mx.array(drafts), mx.ones_like(probs) * 0.99

    def chain(
        token: int, row: int, caches: Sequence[object]
    ) -> tuple[mx.array, mx.array]:
        _, probs = real_chain(token, row, caches)
        if at[1] == 0:
            at[0] += row
        at[1] += 1
        drafted = guess(at[0] + at[1], at[1] + 1)
        return mx.array([drafted]), mx.ones_like(probs) * 0.99

    patch.setattr(model, "spec_draft", draft)
    patch.setattr(model, "spec_chain", chain)


def _gates(run: Run, patch: pytest.MonkeyPatch) -> None:
    patch.setattr(mtp_speculative, "_ADAPTIVE", run.guesses == "the head's")
    patch.setattr(mtp_speculative, "_MIN_P1", 0.0 if run.rows > 1 else 2.0)
    patch.setattr(mtp_speculative, "_CHAIN_P1", 0.0)
    patch.setattr(mtp_speculative, "_DEPTH2", 0.3 if run.rows > 2 else None)
    patch.setattr(mtp_overlap, "_EARLY_ROWS", run.early_rows)
    # Every guess starts a step, however many were wrong before it
    patch.setattr(mtp_overlap, "_EARLY_MIN_P", 0.0)
    for loop in (mtp_speculative, mtp_overlap):
        patch.setattr(loop, "_DRAFT_GATE", mtp_speculative.DraftGate())


def _one_run(
    model: Model, plain: list[int], run: Run, rank: int, group: mx.distributed.Group
) -> Report:
    report = Report()
    forwards = [0]
    with pytest.MonkeyPatch.context() as patch:
        _gates(run, patch)
        patch.setattr(mtp_overlap, "_ON", run.switched_on[rank])
        patch.setattr(mtp_overlap, "_ONLY_SEED", run.only_seed)
        if rank == 1 and run.guesses != "the head's":
            _stand_in(model, plain, run.guesses, patch)
        real_forward, real_restore = model.spec_forward, model.spec_restore
        real_rollback = model.spec_rollback

        def forward(inputs: mx.array, caches: Sequence[object]) -> mx.array | None:
            forwards[0] += 1
            if run.die == (rank, forwards[0]):
                os._exit(3)
            out = real_forward(inputs, caches)
            if out is not None:
                rows = cast(list[int], inputs[0].tolist())
                report.steps.append((rows, len(rows) - 1))
                report.logits.append(np.array(out.astype(mx.float32)))
            return out

        def rollback(caches: Sequence[object], n: int) -> None:
            if report.steps:
                inputs, kept = report.steps[-1]
                report.steps[-1] = (inputs, kept - n)
            real_rollback(caches, n)

        def restore(caches: Sequence[object], snapshot: object) -> None:
            report.early += 1
            real_restore(caches, snapshot)  # pyright: ignore[reportArgumentType]

        patch.setattr(model, "spec_forward", forward)
        patch.setattr(model, "spec_rollback", rollback)
        patch.setattr(model, "spec_restore", restore)
        cache = model.make_cache()
        mx.eval(model(mx.array([PROMPT[:-2]]), cache))
        exo_model = cast(ExoModel, cast(object, model))
        caches = cast(KVCacheType, cache)
        task = cast(
            TextGenerationTaskParams,
            cast(object, SimpleNamespace(logprobs=False, seed=run.seed)),
        )
        report.mode = mtp_speculative.mtp_decode_mode(
            exo_model, task, False, caches, group
        )
        tokenizer = _Tokenizer()
        tokenizer.eos_token_ids = run.eos
        mx.random.seed(11)
        generate = (
            mtp_overlap.mtp_overlap_stream_generate
            if run.loop == "overlapped"
            else mtp_speculative.mtp_stream_generate
        )
        stream = generate(
            exo_model,
            cast(TokenizerWrapper, cast(object, tokenizer)),
            PROMPT[-2:],
            run.count,
            cast(Callable[[mx.array], mx.array], _sampled if run.sampled else _greedy),
            [_no_repeats] if run.processed else [],
            caches,
            group,
        )
        for out in stream:
            report.tokens.append(out.token)
            report.finish = out.finish_reason
            # The runner's collectives between tokens: any message still under way would
            # be taken for one of these
            seen = mx.distributed.all_gather(
                mx.array([1000 * (rank + 1) + len(report.tokens)]), group=group
            )
            assert seen.tolist() == [1000 * r + len(report.tokens) for r in (1, 2)]
            if len(report.tokens) == run.stop_after:
                break
        stream.close()
        report.offsets = model.spec_offsets(cache)
        report.caches = [_contents(c) for c in cache[: len(model.layers)]]
    return report


def _rank(
    rank: int, hosts: str, directory: str, runs: list[Run], answers: object
) -> None:
    os.environ["MLX_HOSTFILE"], os.environ["MLX_RANK"] = hosts, str(rank)
    mx.set_default_device(mx.cpu)
    group = mx.distributed.init(backend="ring", strict=True)
    place = Path(directory) / str(rank)
    model = _model(place)
    plain = _plain(model)
    shard = SimpleNamespace(
        start_layer=SPLIT * rank,
        end_layer=SPLIT * (rank + 1),
        device_rank=rank,
        world_size=2,
    )
    for _ in pipeline_auto_parallel(
        model, group, cast(PipelineShardMetadata, cast(object, shard))
    ):
        pass
    if rank == 0:
        object.__setattr__(model.language_model, "mtp", None)
        object.__setattr__(model.model, "keep_streams", False)
    for run in runs:
        began = time.perf_counter()
        try:
            report = _one_run(model, plain, run, rank, group)
        except Exception as error:  # reported to the test, which fails on it
            report = Report(error=f"{type(error).__name__}: {error}")
        report.seconds = time.perf_counter() - began
        cast("multiprocessing.Queue[tuple[int, Report]]", answers).put((rank, report))
        if report.error:
            break


def _free_ports() -> list[int]:
    sockets = [socket.socket() for _ in range(2)]
    for s in sockets:
        s.bind(("127.0.0.1", 0))
    ports = [cast(int, s.getsockname()[1]) for s in sockets]
    for s in sockets:
        s.close()
    return ports


def _on_two_ranks(
    runs: list[Run], limit: float = 120, survivor: int | None = None
) -> list[tuple[Report, Report]]:
    """Both ranks' reports of every run; with ``survivor``, only that rank's, twice."""
    context = multiprocessing.get_context("spawn")
    answers: multiprocessing.Queue[tuple[int, Report]] = context.Queue()
    with tempfile.TemporaryDirectory() as directory:
        hosts = Path(directory) / "hosts.json"
        hosts.write_text(json.dumps([[f"127.0.0.1:{p}"] for p in _free_ports()]))
        ranks = [
            context.Process(
                target=_rank, args=(rank, str(hosts), directory, runs, answers)
            )
            for rank in range(2)
        ]
        for process in ranks:
            process.start()
        reports: tuple[list[Report], list[Report]] = ([], [])
        until = time.monotonic() + limit
        try:
            wanted = (0, 1) if survivor is None else (survivor,)
            while any(len(reports[r]) < len(runs) for r in wanted):
                rank, report = answers.get(timeout=max(until - time.monotonic(), 0.1))
                reports[rank].append(report)
                if report.error and survivor is None:
                    pytest.fail(f"rank {rank}: {report.error}")
        finally:
            for process in ranks:
                process.kill()
                process.join()
    if survivor is not None:
        return [(r, r) for r in reports[survivor]]
    return list(zip(*reports, strict=True))


@pytest.fixture(autouse=True, scope="module")
def _on_the_cpu() -> Generator[None]:
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


@pytest.fixture(scope="module")
def whole() -> Generator[tuple[Model, list[int]]]:
    with tempfile.TemporaryDirectory() as directory:
        model = _model(Path(directory))
        yield model, _plain(model)


def _assert_replays(model: Model, first: Report, last: Report) -> None:
    """The steps that stood, run one after the other on the whole model, give the same
    bits: nothing of an undone step is left on either rank."""
    cache = model.make_cache()
    model(mx.array([PROMPT[:-2]]), cache)
    for (inputs, kept), want in zip(last.steps, last.logits, strict=True):
        # The prompt's last two tokens come first and are no verify step
        verify = len(inputs) > 1 and inputs is not last.steps[0][0]
        if verify:
            model.spec_begin_verify(cache, len(inputs))
        out = model(mx.array([inputs]), cache)
        mx.eval(out)
        model.spec_end_verify()
        assert np.array_equal(np.array(out.astype(mx.float32)), want)
        if len(inputs) - 1 - kept:
            model.spec_rollback(cache, len(inputs) - 1 - kept)
    for layer, got in enumerate(first.caches + last.caches):
        for a, b in zip(got, _contents(cache[layer]), strict=True):
            assert np.array_equal(a, b), f"layer {layer}"


WRONG_SOMEWHERE: tuple[Guesses, ...] = ("right", "wrong", "mixed", 1, 2, 3, 4, 5)


@pytest.mark.parametrize("rows", [1, 2, 3])
def test_every_wrong_guess_is_undone(whole: tuple[Model, list[int]], rows: int) -> None:
    model, plain = whole
    runs = [
        Run(guesses=guesses, rows=rows, early_rows=early_rows)
        for early_rows in (1, 2, 3)
        for guesses in WRONG_SOMEWHERE
    ]
    undone = stood = 0
    for run, (first, last) in zip(runs, _on_two_ranks(runs), strict=True):
        assert first.mode == last.mode == "overlapped"
        assert first.tokens == last.tokens == plain[:COUNT], run
        assert first.offsets[0] == last.offsets[0]
        assert last.offsets[1] in (last.offsets[0], last.offsets[0] - 1)
        _assert_replays(model, first, last)
        undone += first.early
        if run.guesses == "right":
            # Every step after the first is started early and stands
            expected = 1 + rows + run.early_rows * (len(last.steps) - 2)
            assert COUNT <= expected < COUNT + run.early_rows + rows
            stood += 1
    assert undone > 100 and stood == 3


@pytest.mark.parametrize("rows", [1, 2, 3])
def test_with_every_guess_wrong_the_steps_are_the_other_loops(rows: int) -> None:
    """Same steps, so the same rounding and the same random numbers: the two loops agree
    bit for bit, greedy and sampled."""
    runs = [
        Run(loop=loop, guesses="wrong", rows=rows, sampled=sampled)
        for sampled in (False, True)
        for loop in ("overlapped", "speculative")
    ]
    reports = _on_two_ranks(runs)
    for overlapped, speculative in (reports[:2], reports[2:]):
        for mine, theirs in zip(overlapped, speculative, strict=True):
            assert mine.tokens == theirs.tokens
            assert mine.steps == theirs.steps
            assert all(map(np.array_equal, mine.logits, theirs.logits))
            for a, b in zip(mine.caches, theirs.caches, strict=True):
                assert all(map(np.array_equal, a, b))
        assert overlapped[0].early > 5


def test_a_request_can_end_anywhere(whole: tuple[Model, list[int]]) -> None:
    """Cancelled, at the end of the text or at the length, wherever in a step that falls:
    both ranks stop at the same token, nothing is left under way (the next request on the
    same ring is unharmed) and the caches are those of the steps that stood."""
    model, plain = whole
    guesses: tuple[Guesses, ...] = ("right", "mixed")
    runs = [Run(guesses=g, stop_after=n) for g in guesses for n in range(1, 12)]
    runs += [Run(guesses=g, eos=(plain[n],)) for g in guesses for n in range(12)]
    runs += [Run(guesses=g, count=n) for g in guesses for n in range(1, 12)]
    runs.append(Run())
    for run, (first, last) in zip(runs, _on_two_ranks(runs), strict=True):
        assert first.tokens == last.tokens and first.finish == last.finish, run
        _assert_replays(model, first, last)
        if run.stop_after is not None:
            assert first.tokens == plain[: run.stop_after]
        elif run.eos:
            assert first.finish == "stop"
            assert first.tokens == plain[: plain.index(run.eos[0]) + 1]
        else:
            assert first.finish == "length" and first.tokens == plain[: run.count]


def test_the_real_drafter_and_logits_processors(
    whole: tuple[Model, list[int]],
) -> None:
    """With the head's own guesses and the gate learning from this machine's step times, and
    with a processor that sees the tokens before each row, the tokens are the other loop's."""
    model, plain = whole
    cases: tuple[tuple[Guesses, bool], ...] = (
        ("the head's", False),
        ("the head's", True),
        ("mixed", True),
    )
    loops: tuple[Loop, ...] = ("overlapped", "speculative")
    runs = [
        Run(loop=loop, guesses=guesses, processed=processed)
        for guesses, processed in cases
        for loop in loops
    ]
    reports = _on_two_ranks(runs)
    assert reports[0][0].tokens == plain[:COUNT]
    for overlapped, speculative in zip(reports[::2], reports[1::2], strict=True):
        assert overlapped[0].tokens == overlapped[1].tokens == speculative[0].tokens
        assert overlapped[0].early
        _assert_replays(model, *overlapped)


def test_only_a_switch_on_both_ranks_overlaps() -> None:
    runs = [
        Run(loop="speculative", switched_on=on)
        for on in ((False, False), (True, False), (False, True))
    ]
    runs.append(Run(loop="speculative", only_seed=5))  # not the request's seed
    runs.append(Run(only_seed=5, seed=5))
    for run, (first, last) in zip(runs, _on_two_ranks(runs), strict=True):
        assert first.mode == last.mode == run.loop


@pytest.mark.parametrize("dying", [0, 1])
@pytest.mark.parametrize("forward", [4, 5])
def test_a_lost_peer_fails_the_other_rank(dying: int, forward: int) -> None:
    runs = [Run(die=(dying, forward))]
    ((report, _),) = _on_two_ranks(runs, limit=60, survivor=1 - dying)
    assert "connection to a peer was lost" in report.error
    assert report.seconds < 30
