# pyright: reportAny=false, reportUnknownMemberType=false, reportPrivateUsage=false, reportUnusedFunction=false
"""The overlapped speculative loop (generator/mtp_overlap.py) on two real ranks: two
processes on this machine, joined by MLX's ring, each with half of a tiny Qwen4 model on the
CPU. A stand-in for the drafter makes its guesses right or wrong at chosen depths.

Which steps have 1, 2 or 3 rows differs from the loop without overlap, and with it the
rounding, so equal tokens alone would show little. Each run therefore reports the steps that
stood, and the test replays exactly those on the whole model in one process, where nothing
runs early and nothing is undone: the logits of every step and the caches at the end must be
the same bits. With every guess wrong the steps themselves are the other loop's, bit for bit.

Conversations go through mlx_generate and its prefix cache: whatever the first turn did, the
second one must be, bit for bit, what it is after a first turn on the loop without overlap,
and what it is when the prefix cache keeps copies instead of lending its buffers. So do
conversations about pictures: made-up features take the place of the picture tokens. With
EXO_KEEP_REPLY the second turn goes on from the end of the first one's reply, and must be,
bit for bit, what the same steps give without a prefix cache.
"""

import contextlib
import importlib
import json
import multiprocessing
import os
import socket
import tempfile
import time
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, cast

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.generate import generate_step
from mlx_lm.models.cache import ArraysCache
from mlx_lm.sample_utils import make_sampler
from mlx_lm.tokenizer_utils import TokenizerWrapper
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from exo.shared.types.common import ModelId
from exo.shared.types.text_generation import (
    Base64Image,
    InputMessage,
    InputMessageContent,
    TextGenerationTaskParams,
)
from exo.shared.types.worker.shards import PipelineShardMetadata
from exo.worker.engines.mlx import cache as prefix_cache
from exo.worker.engines.mlx.auto_parallel import pipeline_auto_parallel
from exo.worker.engines.mlx.generator import generate, mtp_overlap, mtp_speculative
from exo.worker.engines.mlx.generator.draws import draws_by_place, in_order
from exo.worker.engines.mlx.generator.forced_tool_call import StartsWith
from exo.worker.engines.mlx.models.qwen4 import row_exact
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
from exo.worker.engines.mlx.models.qwen4.tests.test_qwen4_row_exact import four_kinds
from exo.worker.engines.mlx.types import KVCacheType
from exo.worker.engines.mlx.types import Model as ExoModel
from exo.worker.engines.mlx.vision import (
    MediaRegion,
    VisionProcessor,
    VisionResult,
    create_vision_embeddings,
)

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
    seed: int | None = None  # random numbers by seed and place (generator/draws.py)
    processed: bool = False  # with a logits processor that reads the tokens so far
    opening: tuple[int, ...] = ()  # what the reply is made to start with
    die: tuple[int, int] | None = None  # (rank, forward): that process ends there
    switched_on: tuple[bool, bool] = (True, True)
    # What the ranks' environment says of EXO_MTP_OVERLAP, instead of switched_on
    environment: Literal["unset", "0", "1", "yes"] | None = None


# A conversation: its prompt has a turn's header at TURN_AT, where prefill checkpoints
TURN, TURN_AT = 250, 200
TALK = [*PROMPT[:TURN_AT], TURN, *PROMPT[TURN_AT:]]
REPLY = 16  # tokens of an answer
OTHER_TALK = [*PROMPT[TURN_AT::-1], TURN, *PROMPT[:40]]  # a chat that shares nothing
PICTURE, PICTURE_TOKENS = 251, 30  # each picture is a run of this many of this token
PICTURE_AT = 20  # where a turn's first picture stands in its text
BEFORE_THE_REPLY = -2  # or there: decoding starts with the two tokens after the picture
OTHER_WORDS = "the first turn's words are not those without guess-ahead"


@dataclass(frozen=True)
class Talk:
    """Two turns through mlx_generate with the prefix cache."""

    first: Loop
    second: Loop
    guesses: Guesses
    cancelled_after: int | None = None  # the first turn, by the runner's callback
    edited: bool = False  # the second prompt replaces the last message, not follows it
    chunk: int = 4096  # prefill's step: a prompt this long is read through the pipeline
    lent: bool | None = (
        None  # follow-ups update their entry, in its buffers or in copies
    )
    unread: int | None = None  # the second prompt is first cancelled after these chunks
    interrupted: bool = False  # another chat has a turn between the two
    # The pictures each turn's own message brings; equal numbers are the same picture
    pictures: tuple[tuple[int, ...], tuple[int, ...]] = ((), ())
    picture_at: int = PICTURE_AT
    seed: int | None = None  # drawn at temperature 1 with it, not greedy
    keep: tuple[bool, bool] = (False, False)  # EXO_KEEP_REPLY on each rank
    length: int = REPLY  # the most tokens of the first answer
    ends_at: int | None = None  # the text of the first answer ends with this token
    stops_at: int | None = None  # or it holds a stop sequence that ends with this one
    changed: int | None = None  # the second prompt has another word here in the reply


@dataclass(frozen=True)
class RowExact:
    """What EXO_ROW_EXACT is on both ranks, with a tiny model that passes for a trellis
    coded one. The CPU has no kernel of its own for a single row, so what such a kernel
    does to the four kinds of layer that differ is planted, and large enough to change
    words."""

    on: bool


@dataclass(frozen=True)
class Prompt:
    tokens: tuple[int, ...]
    pictures: tuple[int, ...] = ()  # in the order of their runs of PICTURE
    seed: int | None = None  # as Talk's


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
    drafts: list[list[list[int]]] = field(default_factory=list)  # DraftGate.accepted
    expected: list[int] = field(default_factory=list)  # a talk's: decoded plainly
    reused: int = 0  # prompt tokens a second turn took from the prefix cache
    entries: list[tuple[list[int], list[list[np.ndarray]]]] = field(
        default_factory=list
    )  # the prefix cache at the end: each entry's tokens and caches
    first: "Report | None" = None  # a talk's first turn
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


def _picture_embeddings(
    model: ExoModel, tokens: mx.array, pictures: Sequence[int]
) -> mx.array:
    """The prompt's embeddings, with each picture's features in place of its tokens."""
    hidden = cast(Model, cast(object, model)).language_model.args.hidden_size
    features = [
        0.1 * mx.random.normal((PICTURE_TOKENS, hidden), key=mx.random.key(picture))
        for picture in pictures
    ]
    return create_vision_embeddings(model, tokens, mx.concatenate(features), PICTURE)


def _read(model: Model, prompt: list[int], pictures: Sequence[int]) -> list[object]:
    """The caches after all of the prompt but its last two tokens."""
    cache = model.make_cache()
    exo_model = cast(ExoModel, cast(object, model))
    with (
        generate.patch_embed_tokens(
            exo_model,
            _picture_embeddings(exo_model, mx.array(prompt), pictures),
            token_count=len(prompt),
        )
        if pictures
        else contextlib.nullcontext()
    ):
        mx.eval(model(mx.array([prompt[:-2]]), cache))
    return cast(list[object], cache)


def _plain(
    model: Model, prompt: list[int] = PROMPT, pictures: Sequence[int] = ()
) -> list[int]:
    """The greedy answer, one token at a time."""
    return _one_by_one(model, prompt, pictures, _greedy)


def _drawn(model: Model, seed: int) -> list[int]:
    """What plain decoding draws, with random numbers by seed and place."""
    return _one_by_one(model, PROMPT, (), in_order(_sampled, draws_by_place(seed)))


def _one_by_one(
    model: Model,
    prompt: list[int],
    pictures: Sequence[int],
    sampler: Callable[[mx.array], mx.array],
) -> list[int]:
    """The answer of mlx-lm's loop, which exo runs without guess-ahead."""
    steps = generate_step(
        mx.array(prompt[-2:]),
        model,
        max_tokens=COUNT + 16,
        sampler=sampler,
        prompt_cache=_read(model, prompt, pictures),
        prefill_step_size=1,
    )
    return [int(token) for token, _ in steps]


def _answer(model: Model, prompt: Prompt) -> list[int]:
    """What exo answers without guess-ahead."""
    sampler = _greedy
    if prompt.seed is not None:
        as_requested = make_sampler(temp=1.0, top_p=1.0, min_p=0.05, top_k=0)
        sampler = in_order(as_requested, draws_by_place(prompt.seed))
    return _one_by_one(model, list(prompt.tokens), prompt.pictures, sampler)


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
    model: Model,
    plain: list[int],
    guesses: Guesses,
    patch: pytest.MonkeyPatch,
    prompt_length: int = len(PROMPT),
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
        at[0] = model.spec_offsets(caches)[0] - rows + 2 - prompt_length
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


def _record(model: Model, report: Report, patch: pytest.MonkeyPatch) -> None:
    """Every step the last stage runs, with the rows of it that stood."""
    real_forward, real_rollback = model.spec_forward, model.spec_rollback

    def forward(inputs: mx.array, caches: Sequence[object]) -> mx.array | None:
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

    patch.setattr(model, "spec_forward", forward)
    patch.setattr(model, "spec_rollback", rollback)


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
    if run.environment is not None:
        with pytest.MonkeyPatch.context() as patch:
            patch.delenv("EXO_MTP_OVERLAP", raising=False)
            if run.environment != "unset":
                patch.setenv("EXO_MTP_OVERLAP", run.environment)
            importlib.reload(mtp_overlap)
    with pytest.MonkeyPatch.context() as patch:
        _gates(run, patch)
        if run.environment is None:
            patch.setattr(mtp_overlap, "_ON", run.switched_on[rank])
        if rank == 1 and run.guesses != "the head's":
            _stand_in(model, plain, run.guesses, patch)
        _record(model, report, patch)
        recorded_forward, real_restore = model.spec_forward, model.spec_restore

        def forward(inputs: mx.array, caches: Sequence[object]) -> mx.array | None:
            forwards[0] += 1
            if run.die == (rank, forwards[0]):
                os._exit(3)
            return recorded_forward(inputs, caches)

        def restore(caches: Sequence[object], snapshot: object) -> None:
            report.early += 1
            real_restore(caches, snapshot)  # pyright: ignore[reportArgumentType]

        patch.setattr(model, "spec_forward", forward)
        patch.setattr(model, "spec_restore", restore)
        cache = model.make_cache()
        mx.eval(model(mx.array([PROMPT[:-2]]), cache))
        exo_model = cast(ExoModel, cast(object, model))
        caches = cast(KVCacheType, cache)
        task = cast(
            TextGenerationTaskParams,
            cast(object, SimpleNamespace(logprobs=False)),
        )
        report.mode = mtp_speculative.mtp_decode_mode(exo_model, task, caches, group)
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
            [
                *([_no_repeats] if run.processed else []),
                *([StartsWith(run.opening)] if run.opening else []),
            ],
            caches,
            group,
            None if run.seed is None else draws_by_place(run.seed),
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
        report.drafts = mtp_overlap._DRAFT_GATE.accepted
        report.offsets = model.spec_offsets(cache)
        report.caches = [_contents(c) for c in cache[: len(model.layers)]]
    return report


def _word_tokenizer(eos: int = 256) -> TokenizerWrapper:
    """Token i is the word "i", but for the turn header's."""
    words = {str(i): i for i in range(256) if i != TURN} | {"<|im_start|>": TURN}
    words["?"] = 256
    model = Tokenizer(WordLevel(words, unk_token="?"))
    model.pre_tokenizer = WhitespaceSplit()
    return TokenizerWrapper(
        PreTrainedTokenizerFast(tokenizer_object=model, unk_token="?"),
        eos_token_ids=[eos],
    )


def _never(_cache: object) -> bool:
    return False


def _with_pictures(tokens: list[int], count: int, start: int) -> list[int]:
    """``tokens`` with ``count`` pictures from ``start`` on, a few words between them."""
    start %= len(tokens)
    out = tokens[:start]
    for n in range(count):
        at = start + 5 * n
        out += [PICTURE] * PICTURE_TOKENS + tokens[at : at + 5]
    return out + tokens[start + 5 * count :]


def _first_prompt(talk: Talk) -> Prompt:
    pictures = talk.pictures[0]
    tokens = _with_pictures(TALK, len(pictures), talk.picture_at)
    return Prompt(tuple(tokens), pictures, talk.seed)


def _reply_length(talk: Talk) -> int:
    """How many tokens the first answer has if nobody cancels it."""
    ends = [n + 1 for n in (talk.ends_at, talk.stops_at) if n is not None]
    return min([*ends, talk.length])


def _second_prompt(talk: Talk, plain: list[int]) -> Prompt:
    """What the client sends next: the conversation so far, or its last message edited."""
    if talk.edited:
        return Prompt((*TALK[: TURN_AT + 1], *PROMPT[:80]), seed=talk.seed)
    first, (_, pictures) = _first_prompt(talk), talk.pictures
    reply = plain[: talk.cancelled_after or _reply_length(talk)]
    if talk.changed is not None:
        reply[talk.changed] = (reply[talk.changed] + 1) % 240
    message = _with_pictures(PROMPT[20:100], len(pictures), talk.picture_at)
    tokens = (*first.tokens, *reply, TURN, *message)
    return Prompt(tokens, (*first.pictures, *pictures), talk.seed)


def _vision(prompt: Prompt) -> VisionProcessor:
    """Stands in for the vision tower: exo's own embeddings and regions, made-up features."""

    def process(model: ExoModel, **_: object) -> VisionResult:
        tokens, runs = mx.array(prompt.tokens), list[int]()
        for at, token in enumerate(prompt.tokens):
            if token == PICTURE and (not runs or at >= runs[-1] + PICTURE_TOKENS):
                runs.append(at)
        return VisionResult(
            prompt="",
            prompt_tokens=tokens,
            embeddings=_picture_embeddings(model, tokens, prompt.pictures),
            media_regions=[
                MediaRegion(str(picture), at, at + PICTURE_TOKENS)
                for picture, at in zip(prompt.pictures, runs, strict=True)
            ],
            image_token_id=PICTURE,
        )

    return cast(VisionProcessor, cast(object, SimpleNamespace(process=process)))


def _one_talk(
    model: Model,
    plains: dict[Prompt, list[int]],
    talk: Talk,
    rank: int,
    group: mx.distributed.Group,
) -> Report:
    """The report of the second turn."""
    kept = prefix_cache.KVPrefixCache(group)

    def turn(
        prompt: Prompt,
        loop: Loop,
        cancelled_after: int | None,
        unread: int | None = None,
        length: int = REPLY,
        eos: int = 256,
        stop: str | None = None,
    ) -> Report:
        report, caches = Report(), list[object]()
        tokenizer = _word_tokenizer(eos)
        plain = plains[prompt]
        with pytest.MonkeyPatch.context() as patch:
            _gates(Run(guesses=talk.guesses), patch)
            # The drafter's own guesses too, but the same steps on every machine
            patch.setattr(mtp_speculative, "_ADAPTIVE", False)
            patch.setattr(mtp_overlap, "_ON", loop == "overlapped")
            patch.setattr(generate, "PREFILL_STEP_SIZE", talk.chunk)
            patch.setattr(prefix_cache, "_MEMORY_THRESHOLD", 2.0)
            for module in (prefix_cache, generate):
                patch.setattr(module, "KEEP_REPLY", talk.keep[rank])
            if talk.lent is not None:
                patch.setattr(generate, "MIN_PREFIX_HIT_TO_UPDATE", 100)
            if talk.lent is False:
                patch.setattr(prefix_cache, "_can_lend", _never)
            if rank == 1 and talk.guesses != "the head's":
                _stand_in(model, plain, talk.guesses, patch, len(prompt.tokens))
            _record(model, report, patch)
            real_release = model.spec_release

            def release(used: Sequence[object]) -> None:
                caches[:] = used
                real_release(used)

            def on_token() -> None:
                # As the runner does between tokens, which is also where it cancels
                count = len(report.tokens) + 1
                seen = mx.distributed.all_gather(
                    mx.array([1000 * (rank + 1) + count]), group=group
                )
                assert seen.tolist() == [1000 + count, 2000 + count]
                if count == cancelled_after:
                    raise generate.PrefillCancelled

            real_take_back = kept.take_back

            def take_back(intact: bool = True) -> None:
                # The stream has been closed; after this the caches are the entry's alone
                assert caches or unread is not None
                if caches:
                    report.offsets = model.spec_offsets(caches)
                    report.caches = [_contents(c) for c in caches]
                real_take_back(intact)

            chunks_read = 0

            def on_chunk() -> None:
                nonlocal chunks_read
                chunks_read += 1
                seen = mx.distributed.all_gather(mx.array([chunks_read]), group=group)
                assert seen.tolist() == [chunks_read] * 2
                if chunks_read == unread:
                    raise generate.PrefillCancelled

            patch.setattr(kept, "take_back", take_back)
            patch.setattr(model, "spec_release", release)
            stream = generate.mlx_generate(
                cast(ExoModel, cast(object, model)),
                tokenizer,
                TextGenerationTaskParams(
                    model=ModelId("tiny"),
                    input=[InputMessage(role="user", content=InputMessageContent(""))],
                    max_output_tokens=length,
                    stop=stop,
                    temperature=0.0 if prompt.seed is None else 1.0,
                    seed=prompt.seed,
                    images=[Base64Image(str(p)) for p in prompt.pictures],
                    chat_template_messages=[{"role": "user", "content": ""}],
                ),
                tokenizer.decode(list(prompt.tokens)),
                kept,
                group,
                on_generation_token=on_token,
                distributed_prompt_progress_callback=on_chunk,
                vision_processor=_vision(prompt) if prompt.pictures else None,
            )
            try:
                for out in stream:
                    report.tokens.append(out.token)
                    report.finish = out.finish_reason
                    if out.usage is not None:
                        details = out.usage.prompt_tokens_details
                        report.reused = details.cached_tokens
            except generate.PrefillCancelled:
                report.finish = "cancelled"
        assert caches or unread, "the request decoded plainly"
        report.expected = plain[:REPLY]
        return report

    opening = _first_prompt(talk)
    plain = plains[opening]
    first = turn(
        opening,
        talk.first,
        talk.cancelled_after,
        length=talk.length,
        eos=256 if talk.ends_at is None else plain[talk.ends_at],
        stop=None if talk.stops_at is None else str(plain[talk.stops_at]),
    )
    cancelled = talk.cancelled_after is not None
    ended = talk.ends_at is not None or talk.stops_at is not None
    assert first.finish == ("cancelled" if cancelled else "stop" if ended else "length")
    if first.tokens != plain[: (talk.cancelled_after or _reply_length(talk) + 1) - 1]:
        raise AssertionError(OTHER_WORDS)
    second = _second_prompt(talk, plain)
    if talk.interrupted:
        assert turn(Prompt(tuple(OTHER_TALK)), talk.first, None).finish == "length"
    if talk.unread is not None:
        stopped = turn(second, talk.second, None, talk.unread)
        assert stopped.finish == "cancelled" and not stopped.tokens
    report = turn(second, talk.second, None)
    report.first = first
    report.entries = [
        (cast(list[int], prompt.tolist()), [_contents(c) for c in caches])
        for prompt, caches in zip(kept.prompts, kept.caches, strict=True)
    ]
    return report


def _pass_for_coded(model: Model, group: mx.distributed.Group, on: bool) -> None:
    """RowExact, before the model's first forward."""
    kinds = four_kinds(model)
    real = cast(Callable[[nn.Linear, mx.array], mx.array], nn.Linear.__call__)

    def as_on_metal(self: nn.Linear, x: mx.array) -> mx.array:
        y = real(self, x)
        return y * 1.5 if id(self) in kinds and x.size == x.shape[-1] else y

    nn.Linear.__call__ = as_on_metal
    row_exact.TrellisLinear = nn.Linear
    os.environ[row_exact.ROW_EXACT_ENV] = "1" if on else "0"
    assert row_exact.use_exact_rows(model, group) is on


def _rank(
    rank: int,
    hosts: str,
    directory: str,
    runs: Sequence[Run | Talk],
    answers: object,
    rows: RowExact | None,
) -> None:
    os.environ["MLX_HOSTFILE"], os.environ["MLX_RANK"] = hosts, str(rank)
    # With a GPU, prefill still reads its memory size from the default device's
    # device_info(), and the CPU's has none: keep the one read before the switch
    device_info = mx.device_info()
    mx.device_info = lambda: device_info
    mx.set_default_device(mx.cpu)
    group = mx.distributed.init(backend="ring", strict=True)
    place = Path(directory) / str(rank)
    model = _model(place)
    if rows is not None:
        _pass_for_coded(model, group, rows.on)
    plain = _plain(model)
    plains: dict[Prompt, list[int]] = {}

    def answer(prompt: Prompt) -> list[int]:
        if prompt not in plains:
            plains[prompt] = _answer(model, prompt)
        return plains[prompt]

    if any(isinstance(run, Talk) for run in runs):
        answer(Prompt(tuple(OTHER_TALK)))
    for run in runs:
        if isinstance(run, Talk):
            answer(_second_prompt(run, answer(_first_prompt(run))))
    drawn = {
        run.seed: _drawn(model, run.seed)
        for run in runs
        if isinstance(run, Run) and run.seed is not None
    }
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
            report = (
                _one_talk(model, plains, run, rank, group)
                if isinstance(run, Talk)
                else _one_run(
                    model,
                    plain if run.seed is None else drawn[run.seed],
                    run,
                    rank,
                    group,
                )
            )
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
    runs: Sequence[Run | Talk],
    limit: float = 120,
    survivor: int | None = None,
    rows: RowExact | None = None,
) -> list[tuple[Report, Report]]:
    """Both ranks' reports of every run; with ``survivor``, only that rank's, twice."""
    context = multiprocessing.get_context("spawn")
    answers: multiprocessing.Queue[tuple[int, Report]] = context.Queue()
    with tempfile.TemporaryDirectory() as directory:
        hosts = Path(directory) / "hosts.json"
        hosts.write_text(json.dumps([[f"127.0.0.1:{p}"] for p in _free_ports()]))
        ranks = [
            context.Process(
                target=_rank, args=(rank, str(hosts), directory, runs, answers, rows)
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


def test_sampled_tokens_do_not_depend_on_the_guesses(
    whole: tuple[Model, list[int]],
) -> None:
    """With random numbers by place, both loops draw the tokens that decoding without
    guess-ahead draws, whatever was guessed and thrown away."""
    model, greedy = whole
    plain = _drawn(model, 3)[:COUNT]
    assert plain != _drawn(model, 4)[:COUNT] and plain != greedy[:COUNT]
    guesses: tuple[Guesses, ...] = ("mixed", "the head's")
    loops: tuple[Loop, ...] = ("overlapped", "speculative")
    runs = [
        Run(loop=loop, guesses=g, sampled=True, seed=3)
        for g in guesses
        for loop in loops
    ]
    kept = dropped = 0
    for run, (first, last) in zip(runs, _on_two_ranks(runs), strict=True):
        assert first.tokens == last.tokens == plain, run
        kept += sum(stood for _, stood in last.steps[1:])
        dropped += sum(len(rows) - 1 - stood for rows, stood in last.steps[1:])
    assert kept > 10 and dropped > 10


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


def test_a_forced_opening_is_written_whatever_is_guessed(
    whole: tuple[Model, list[int]],
) -> None:
    """tool_choice's opening of a call (forced_tool_call.py): the drafts in its place are
    wrong or right, and both loops write it, then what the model says after it."""
    model, plain = whole
    # The first is where the stand-in drafter is right about two tokens, then wrong
    openings = ((*plain[:2], 7, 8), (9, 9, 7, 8, 9))
    guesses: tuple[Guesses, ...] = ("right", "wrong", "the head's")
    loops: tuple[Loop, ...] = ("overlapped", "speculative")
    runs = [
        Run(loop=loop, guesses=g, opening=opening)
        for opening in openings
        for g in guesses
        for loop in loops
    ]
    for run, (first, last) in zip(runs, _on_two_ranks(runs), strict=True):
        after = _plain(model, [*PROMPT, *run.opening])
        expected = [*run.opening, *after][:COUNT]
        assert first.tokens == last.tokens == expected, run
        _assert_replays(model, first, last)


def test_only_a_switch_on_both_ranks_overlaps() -> None:
    runs = [
        Run(loop="speculative", switched_on=on)
        for on in ((False, False), (True, False), (False, True))
    ]
    for run, (first, last) in zip(runs, _on_two_ranks(runs), strict=True):
        assert first.mode == last.mode == run.loop


def test_the_environment_switches_it() -> None:
    """Off unless EXO_MTP_OVERLAP is 1; any other value keeps it off."""
    runs = [
        Run(loop="speculative", environment="unset"),
        Run(loop="speculative", environment="0"),
        Run(environment="1"),
        Run(loop="speculative", environment="yes"),
    ]
    for run, (first, last) in zip(runs, _on_two_ranks(runs), strict=True):
        assert first.mode == last.mode == run.loop


def test_every_step_teaches_the_hit_rates() -> None:
    """Steps started early count like the others, and so does a guess that ended a step."""
    guesses: tuple[Guesses, ...] = ("right", 1, 2, 3)
    reports = _on_two_ranks([Run(guesses=g) for g in guesses])
    for wrong_at, (_, last) in zip(guesses, reports, strict=True):
        first, chained = ([sum(c) for c in zip(*b, strict=True)] for b in last.drafts)
        steps = len(last.steps) - 1  # after the prompt's
        assert first == [0 if wrong_at == 1 else steps, steps]
        if wrong_at == "right":
            # At least every row's, but for the last steps', which make no guess
            assert chained[0] == chained[1] >= COUNT - steps - 4
        elif wrong_at == 1:
            assert chained == [0, 0]  # nothing after a wrong draft counts
        elif wrong_at == 2:
            assert chained[0] == 0 < chained[1]
        else:
            assert 0 < chained[0] < chained[1]


def test_guesses_stop_where_they_keep_turning_out_wrong(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(mtp_overlap, "_EARLY_MIN_P", 0.2)
    monkeypatch.setattr(mtp_overlap, "_EARLY_ROWS", 2)
    head = SimpleNamespace(
        spec_chain=lambda token, _row, _caches: (  # pyright: ignore[reportUnknownLambdaType]
            mx.array([token + 1]),
            mx.array([0.75]),
        ),
        spec_head_trim=lambda _caches, _n: None,  # pyright: ignore[reportUnknownLambdaType]
    )
    drafter = mtp_overlap._Drafter(
        cast(mtp_overlap.OverlapModel, cast(object, head)),
        [],
        mtp_speculative.DraftGate(),
        set(),
    )

    def guess() -> tuple[list[int], float]:
        drafter.start(mx.array([5]), mx.array([0.95]), 0)
        return drafter.guess([5])

    tokens, chance = guess()
    assert tokens == [6, 7] and chance == pytest.approx(0.95 * 0.75)
    for _ in range(40):  # the second draft of a pair never holds, at this probability
        guess()
        drafter.learn(drafter.drop_chain(), [5, 9])
    assert guess() == ([], 0.0)
    for _ in range(200):  # and then it does
        guess()
        drafter.learn(drafter.drop_chain() + [(6, 0.75)], [5, 6])
    assert guess()[0] == [6, 7]


@pytest.mark.parametrize("second", ["speculative", "overlapped"])
def test_the_next_turn_after_an_overlapped_one(second: Loop) -> None:
    """A second turn restored from the prefix cache, after an answer that was finished or
    cancelled in any part of a step: the same steps, bits and caches (the drafter's too)
    whichever loop wrote that answer."""
    # The first turn's guesses, the token it was cancelled at, whether the second prompt
    # edits the last message (the restore is then at the turn's checkpoint), and prefill's
    # step (64: through the pipeline, over the loop's own layers)
    cases: tuple[tuple[Guesses, int | None, bool, int], ...] = (
        *(("right", end, False, 4096) for end in (None, 2, 5)),
        *(("mixed", end, False, 4096) for end in (None, 1, 2, 3)),
        *(("the head's", end, False, 4096) for end in (None, 3)),
        *(("mixed", end, True, 4096) for end in (None, 3)),
        *(("right", 2, edited, 64) for edited in (False, True)),
    )
    loops: tuple[Loop, ...] = ("overlapped", "speculative")
    talks = [Talk(first, second, *case) for case in cases for first in loops]
    reports = _on_two_ranks(talks)
    for talk, mine, theirs in zip(talks[::2], reports[::2], reports[1::2], strict=True):
        assert mine[0].tokens == mine[1].tokens == theirs[0].tokens, talk
        assert len(mine[0].tokens) == REPLY and mine[0].finish == "length"
        assert mine[0].reused == (TURN_AT if talk.edited else len(TALK) - 2), talk
        for a, b in zip(mine, theirs, strict=True):
            assert a.steps == b.steps and a.offsets == b.offsets, talk
            assert all(map(np.array_equal, a.logits, b.logits))
            for x, y in zip(a.caches, b.caches, strict=True):
                assert len(x) == len(y) and all(map(np.array_equal, x, y)), talk


@pytest.mark.parametrize("loop", ["speculative", "overlapped"])
def test_a_lent_entry_is_what_a_copy_would_be(loop: Loop) -> None:
    """The same conversations with the prefix cache's buffers lent to the requests and with
    copies: the same steps, bits and caches on both ranks, and the same entries left."""
    mixed = Talk(loop, loop, "mixed", chunk=64)
    cases = (
        mixed,
        replace(mixed, cancelled_after=3),
        replace(mixed, edited=True),
        replace(mixed, unread=1),
        replace(mixed, unread=2),
        replace(mixed, cancelled_after=2, unread=2, interrupted=True),
        Talk(loop, loop, "the head's"),
        replace(mixed, pictures=((1,), (2,))),
    )
    talks = [replace(case, lent=lent) for case in cases for lent in (True, False)]
    reports = _on_two_ranks(talks)
    for talk, lent, copied in zip(talks[::2], reports[::2], reports[1::2], strict=True):
        assert len(lent[0].tokens) == REPLY, talk
        for a, b in zip(lent, copied, strict=True):
            assert (a.tokens, a.steps, a.offsets) == (b.tokens, b.steps, b.offsets)
            opening = len(_first_prompt(talk).tokens)
            assert a.reused == b.reused == (TURN_AT if talk.edited else opening - 2)
            assert all(map(np.array_equal, a.logits, b.logits)), talk
            assert len(a.entries) == len(b.entries) == (2 if talk.interrupted else 1)
            pairs = [(a.caches, b.caches)]
            for (tokens, mine), (same_tokens, theirs) in zip(
                a.entries, b.entries, strict=True
            ):
                assert tokens == same_tokens, talk
                pairs.append((mine, theirs))
            for mine, theirs in pairs:
                for x, y in zip(mine, theirs, strict=True):
                    assert len(x) == len(y) and all(map(np.array_equal, x, y)), talk


@pytest.mark.parametrize("chunk", [4096, 64])
def test_answers_about_pictures(chunk: int) -> None:
    """Requests with pictures decode speculatively too, and say what they do a token at a
    time: about one picture or two, and in a second turn that goes on from the prefix cache
    without a picture of its own or with one."""
    pictures = (((1,), ()), ((1,), (2,)), ((1, 2), ()))
    guesses: tuple[Guesses, ...] = ("mixed", "the head's")
    loops: tuple[Loop, ...] = ("overlapped", "speculative")
    talks = [
        Talk(loop, loop, guess, chunk=chunk, pictures=shown)
        for shown in pictures
        for guess in guesses
        for loop in loops
    ]
    # _one_talk has checked the first turn's answer
    for talk, (first, last) in zip(talks, _on_two_ranks(talks), strict=True):
        assert first.tokens == last.tokens == last.expected, talk
        assert len(first.tokens) == REPLY and first.finish == "length"
        assert first.reused == len(_first_prompt(talk).tokens) - 2, talk
        assert any(len(inputs) > 1 for inputs, _ in last.steps[1:]), talk


def test_answers_about_pictures_keep_their_words() -> None:
    """With EXO_ROW_EXACT both loops give an answer about a picture the words it has
    without guess-ahead, greedy and drawn with a seed, also where the first step comes
    right after the picture and in the next turn."""
    loops: tuple[Loop, ...] = ("overlapped", "speculative")
    talks = [
        Talk(
            loop,
            loop,
            "mixed",
            lent=True,
            pictures=((1,), (2,)),
            picture_at=at,
            seed=seed,
        )
        for at in (PICTURE_AT, BEFORE_THE_REPLY)
        for seed in (None, 3)
        for loop in loops
    ]
    # _one_talk has checked the first turn's answer
    reports = _on_two_ranks(talks, rows=RowExact(True))
    dropped = 0
    for talk, (first, last) in zip(talks, reports, strict=True):
        assert first.tokens == last.tokens == last.expected, talk
        assert len(first.tokens) == REPLY and first.finish == "length"
        assert any(len(inputs) > 1 for inputs, _ in last.steps[1:]), talk
        dropped += sum(len(rows) - 1 - stood for rows, stood in last.steps[1:])
    assert dropped > 10
    answers = {tuple(last.expected) for _, last in reports}
    assert len(answers) == 4, "the seed and the picture's place change the answer"


def test_without_exact_rows_an_answer_about_a_picture_can_change() -> None:
    """What the test above would miss if a single row came out as in a longer step."""
    talk = Talk("speculative", "speculative", "mixed", pictures=((1,), ()))
    with pytest.raises(pytest.fail.Exception, match=OTHER_WORDS):
        _on_two_ranks([talk], rows=RowExact(False))


def _replay_talk(model: Model, talk: Talk, report: Report) -> None:
    """The conversation on the whole model without a prefix cache, cut where the ranks cut
    it: the prompt, the steps of the reply that stood, what the second prompt adds to the
    ``report.reused`` tokens, and the second reply's steps, which must be the same bits."""
    exo_model = cast(ExoModel, cast(object, model))
    tokenizer = _word_tokenizer()
    # Without the drafter's: nothing here is drafted
    cache = cast(KVCacheType, model.make_cache()[: len(model.layers)])
    first = report.first
    assert first is not None

    def read(tokens: Sequence[int], start: int) -> None:
        prompt = mx.array(list(tokens))
        generate.prefill(
            exo_model,
            tokenizer,
            _greedy,
            prompt[start:-1],
            cache,
            None,
            None,
            None,
            generate.plan_turn_checkpoints(tokenizer, prompt, start, cache),
        )

    def step(inputs: list[int], kept: int, verify: bool) -> np.ndarray:
        if verify:
            model.spec_begin_verify(cache, len(inputs))
        out = model(mx.array([inputs]), cast(list[ArraysCache | QSAKVCache], cache))
        mx.eval(out)
        model.spec_end_verify()
        if len(inputs) - 1 - kept:
            model.spec_rollback(cache, len(inputs) - 1 - kept)
        return np.array(out.astype(mx.float32))

    opening = _first_prompt(talk)
    read(opening.tokens, 0)
    for n, (inputs, kept) in enumerate(first.steps):
        step(inputs, kept, n > 0 and len(inputs) > 1)
    assert prefix_cache.cache_length(cache) == report.reused
    read(_second_prompt(talk, _answer(model, opening)).tokens, report.reused)
    for n, ((inputs, kept), want) in enumerate(
        zip(report.steps, report.logits, strict=True)
    ):
        assert np.array_equal(step(inputs, kept, n > 0 and len(inputs) > 1), want), talk


def _kept_tokens(talk: Talk, first: Report | None) -> int | None:
    """What the first turn's caches held of the prompt and the reply at its end, or None
    if they went past the reply."""
    assert first is not None
    read = len(_first_prompt(talk).tokens) + sum(
        1 + kept for _, kept in first.steps[1:]
    )
    return read if read <= len(_first_prompt(talk).tokens) + len(first.tokens) else None


@pytest.mark.parametrize("loop", ["speculative", "overlapped"])
def test_the_next_turn_goes_on_from_the_reply(
    whole: tuple[Model, list[int]], loop: Loop
) -> None:
    """Answers that end at the length or at the end of the text, in any part of a step. Only
    one whose last step went past its end is read again, as without EXO_KEEP_REPLY."""
    model, _ = whole
    both = Talk(loop, loop, "right", lent=True, keep=(True, True))
    guesses: tuple[Guesses, ...] = ("right", "mixed")
    talks = [replace(both, guesses=g, length=n) for g in guesses for n in range(1, 7)]
    talks += [replace(both, guesses=g, ends_at=n) for g in guesses for n in range(6)]
    talks += [replace(both, guesses="the head's", length=n) for n in (REPLY, 5)]
    past = 0
    for talk, reports in zip(talks, _on_two_ranks(talks), strict=True):
        kept = _kept_tokens(talk, reports[1].first)
        for report in reports:
            assert report.tokens == reports[1].expected, talk
            assert report.reused == (kept or len(TALK) - 2), talk
        if kept is None:
            past += 1
            # The end of the text is the last thing a step reads
            assert talk.ends_at is None, talk
        else:
            _replay_talk(model, talk, reports[1])
    assert past > 1


@pytest.mark.parametrize("loop", ["speculative", "overlapped"])
def test_a_reply_that_cannot_be_kept_changes_nothing(loop: Loop) -> None:
    """Changed by the client, cancelled, ended by a stop sequence inside a step, or kept on
    one rank only: the second turn has the steps and bits it has without EXO_KEEP_REPLY."""
    off = Talk(loop, loop, "right", lent=True)
    cases = (
        replace(off, changed=0),
        replace(off, guesses="mixed", changed=REPLY - 3),
        replace(off, edited=True),
        *(replace(off, cancelled_after=n) for n in (2, 3)),
        replace(off, changed=5, unread=1),
        replace(off, changed=2, interrupted=True),
        replace(off, pictures=((1,), (2,)), changed=4),
    )
    on = (True, True)
    talks = [replace(case, keep=keep) for case in cases for keep in (on, off.keep)]
    talks += [
        replace(off, keep=keep)
        for one in ((True, False), (False, True))
        for keep in (one, off.keep)
    ]
    reports = _on_two_ranks(talks)
    for talk, mine, theirs in zip(talks[::2], reports[::2], reports[1::2], strict=True):
        for a, b in zip(mine, theirs, strict=True):
            assert (a.tokens, a.steps, a.reused) == (b.tokens, b.steps, b.reused), talk
            assert a.offsets == b.offsets
            assert all(map(np.array_equal, a.logits, b.logits)), talk


@pytest.mark.parametrize("loop", ["speculative", "overlapped"])
def test_a_stop_sequence_ends_what_is_kept(
    whole: tuple[Model, list[int]], loop: Loop
) -> None:
    """The caller drops the stream there, in any part of a step."""
    model, _ = whole
    both = Talk(loop, loop, "right", lent=True, keep=(True, True))
    talks = [replace(both, stops_at=n) for n in range(8)]
    past = 0
    for talk, reports in zip(talks, _on_two_ranks(talks), strict=True):
        kept = _kept_tokens(talk, reports[1].first)
        past += kept is None
        for report in reports:
            assert report.tokens == reports[1].expected, talk
            assert report.reused == (kept or len(TALK) - 2), talk
        if kept is not None:
            _replay_talk(model, talk, reports[1])
    assert 0 < past < len(talks)


@pytest.mark.parametrize("chunk", [4096, 64])
def test_a_kept_reply_about_pictures(chunk: int) -> None:
    loops: tuple[Loop, ...] = ("overlapped", "speculative")
    talks = [
        Talk(
            loop,
            loop,
            "right",
            None,
            False,
            chunk,
            True,
            pictures=shown,
            keep=(True, True),
        )
        for shown in (((1,), ()), ((1,), (2,)), ((1, 2), ()), ((), (1,)))
        for loop in loops
    ]
    kept_replies = 0
    for talk, reports in zip(talks, _on_two_ranks(talks), strict=True):
        kept = _kept_tokens(talk, reports[1].first)
        kept_replies += kept is not None
        for report in reports:
            assert report.tokens == reports[1].expected, talk
            assert report.reused == (kept or len(_first_prompt(talk).tokens) - 2), talk
    assert kept_replies


@pytest.mark.parametrize("dying", [0, 1])
@pytest.mark.parametrize("forward", [4, 5])
def test_a_lost_peer_fails_the_other_rank(dying: int, forward: int) -> None:
    runs = [Run(die=(dying, forward))]
    ((report, _),) = _on_two_ranks(runs, limit=60, survivor=1 - dying)
    assert "connection to a peer was lost" in report.error
    assert report.seconds < 30
