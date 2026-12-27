# pyright: reportAny=false, reportPrivateUsage=false, reportUnusedFunction=false
"""One copy of a conversation: the prefix cache lends its buffers to the request that goes on
in them (KVPrefixCache). Each session here runs twice through mlx_generate, with lent buffers
and with copies, and must give the same tokens, scores and reused lengths, bit for bit,
whatever became of the requests before. In the lent run, everything in a returned buffer after
its entry's length is overwritten with NaN between requests: a later request that read
anything of an unfinished one would show it."""

import math
import time
from collections.abc import Generator, Iterator
from dataclasses import dataclass
from typing import Literal, cast

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.cache import ArraysCache, KVCache

from exo.shared.types.chunks import TokenChunk
from exo.shared.types.common import CommandId, ModelId
from exo.shared.types.events import RunnerEvent
from exo.shared.types.tasks import TaskId, TextGeneration
from exo.shared.types.text_generation import (
    InputMessage,
    InputMessageContent,
    TextGenerationTaskParams,
)
from exo.shared.types.worker.instances import InstanceId
from exo.shared.types.worker.runner_response import CancelledResponse, FinishedResponse
from exo.utils.channels import mp_channel
from exo.worker.engines.mlx import cache as prefix_cache
from exo.worker.engines.mlx.cache import KVPrefixCache
from exo.worker.engines.mlx.generator import generate, mtp_speculative
from exo.worker.engines.mlx.models.qwen4.qwen4_exp import (
    Model,
    QSAKVCache,
    Qwen4MoeModel,
)
from exo.worker.engines.mlx.models.qwen4.tests.test_qwen4_exp_mtp import _with_head
from exo.worker.engines.mlx.models.qwen4.tests.test_qwen4_exp_mtp_overlap import (
    TURN,
    _contents,
    _never,
    _word_tokenizer,
)
from exo.worker.engines.mlx.types import KVCacheType
from exo.worker.engines.mlx.types import Model as ExoModel
from exo.worker.engines.mlx.vision import MediaRegion, VisionProcessor, VisionResult
from exo.worker.runner.llm_inference import batch_generator
from exo.worker.runner.llm_inference.batch_generator import SequentialGenerator

Decoding = Literal["plain", "speculative"]
_WORDS = [int(t) for t in np.random.default_rng(11).integers(0, 240, size=2000)]
SYSTEM = [TURN, *_WORDS[:560]]  # long enough to be a root checkpoint
FIRST = [*SYSTEM, TURN, *_WORDS[600:630], TURN, *_WORDS[1:4]]
NEXT = [*FIRST, *_WORDS[700:712], TURN, *_WORDS[720:790], TURN, *_WORDS[1:4]]
EDITED = [*FIRST[:-3], *_WORDS[800:840], TURN, *_WORDS[1:4]]
NEW_CHAT = [*SYSTEM, TURN, *_WORDS[900:960], TURN, *_WORDS[1:4]]
REPLY = 12
PICTURE = slice(570, 585)  # in the first message


class _BrokenError(Exception):
    pass


@dataclass(frozen=True)
class _Request:
    prompt: list[int]
    unread: int | None = None  # cancelled after these chunks of the prompt
    cancelled_after: int | None = None  # and after these tokens of the reply
    broken_after: int | None = None  # an error at this token
    closed_after: int | None = None  # the caller drops the generator after these
    picture: int | None = None  # which one is at PICTURE of the prompt


@dataclass(frozen=True)
class _Answer:
    tokens: list[int]
    scores: list[float | None]
    reused: int | None


@pytest.fixture(autouse=True, scope="module")
def _on_the_cpu() -> Generator[None]:
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


@pytest.fixture(autouse=True)
def _limits(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(prefix_cache, "get_memory_used_percentage", lambda: 0.1)
    for module in (prefix_cache, generate):
        monkeypatch.setattr(module, "KEEP_REPLY", False)
    monkeypatch.setattr(generate, "MIN_PREFIX_HIT_TO_UPDATE", 100)
    monkeypatch.setattr(generate, "PREFILL_STEP_SIZE", 128)
    monkeypatch.setattr(mtp_speculative, "_ADAPTIVE", False)
    monkeypatch.setattr(mtp_speculative, "_MIN_P1", 0.0)
    monkeypatch.setattr(mtp_speculative, "_CHAIN_P1", 0.0)
    monkeypatch.setattr(mtp_speculative, "_DEPTH2", 0.0)
    yield


@pytest.fixture(scope="module")
def model(tmp_path_factory: pytest.TempPathFactory) -> Model:
    return _with_head(tmp_path_factory.mktemp("model"), Qwen4MoeModel)


def _prompts(kept: KVPrefixCache) -> list[list[int]]:
    return [cast(list[int], p.tolist()) for p in kept.prompts]


def _poison(kept: KVPrefixCache) -> None:
    """NaN in everything of the entries' buffers that is not theirs."""
    for cache in (c for entry in kept.caches for c in entry):
        if not isinstance(cache, QSAKVCache):
            continue
        end = cache.offset
        assert cache.keys is not None and cache.values is not None
        assert cache.index_keys is not None
        cache.keys[:, :, end:] = math.nan
        cache.values[:, :, end:] = math.nan
        cache.index_keys[:, end:] = math.nan
        if cache.pooled is not None:
            cache.pooled[:, end // 4 :] = math.nan


def _vision(prompt: list[int], picture: int) -> VisionResult:
    """What prepare_vision makes of a request with this picture: random embeddings."""
    rng = np.random.default_rng(picture)
    embeddings = rng.normal(size=(1, len(prompt), 64)).astype(np.float32)
    region = MediaRegion(f"picture {picture}", PICTURE.start, PICTURE.stop)
    return VisionResult("", mx.array(prompt), mx.array(embeddings), [region], 0)


def _ask(
    model: Model, kept: KVPrefixCache, request: _Request, decoding: Decoding
) -> _Answer:
    tokenizer = _word_tokenizer()
    chunks = 0
    tokens: list[int] = []
    scores: list[float | None] = []
    reused: int | None = None

    def on_chunk() -> None:
        nonlocal chunks
        chunks += 1
        if chunks == request.unread:
            raise generate.PrefillCancelled

    def on_token() -> None:
        if len(tokens) + 1 == request.cancelled_after:
            raise generate.PrefillCancelled
        if len(tokens) + 1 == request.broken_after:
            raise _BrokenError

    vision = (
        None if request.picture is None else _vision(request.prompt, request.picture)
    )

    def prepare_vision(**_request: object) -> VisionResult | None:
        return vision

    prepared = pytest.MonkeyPatch()
    prepared.setattr(generate, "prepare_vision", prepare_vision)
    stream = generate.mlx_generate(
        cast(ExoModel, cast(object, model)),
        tokenizer,
        TextGenerationTaskParams(
            model=ModelId("tiny"),
            input=[InputMessage(role="user", content=InputMessageContent(""))],
            max_output_tokens=REPLY,
            temperature=0.0,
            logprobs=decoding == "plain",
            top_logprobs=5 if decoding == "plain" else None,
        ),
        tokenizer.decode(request.prompt),
        kept,
        None,
        on_generation_token=on_token,
        distributed_prompt_progress_callback=on_chunk,
        vision_processor=cast(VisionProcessor, object()) if vision else None,
    )
    try:
        for out in stream:
            tokens.append(out.token)
            scores += [out.logprob, *(t.logprob for t in out.top_logprobs or [])]
            if out.usage is not None:
                reused = out.usage.prompt_tokens_details.cached_tokens
            if len(tokens) == request.closed_after:
                stream.close()
    except (generate.PrefillCancelled, _BrokenError):
        pass
    finally:
        prepared.undo()
    assert kept._loan is None
    return _Answer(tokens, scores, reused)


def _session(
    model: Model, requests: list[_Request], decoding: Decoding, lent: bool
) -> tuple[list[_Answer], KVPrefixCache]:
    kept = KVPrefixCache(None)
    answers: list[_Answer] = []
    with pytest.MonkeyPatch.context() as patch:
        if not lent:
            patch.setattr(prefix_cache, "_can_lend", _never)
        for request in requests:
            answers.append(_ask(model, kept, request, decoding))
            if lent:
                _poison(kept)
    return answers, kept


SESSIONS: dict[str, list[_Request]] = {
    "follow-up": [_Request(FIRST), _Request(NEXT)],
    "repeated question": [_Request(FIRST), _Request(FIRST), _Request(NEXT)],
    "last message edited": [_Request(FIRST), _Request(EDITED), _Request(NEXT)],
    "same system prompt": [_Request(FIRST), _Request(NEW_CHAT), _Request(NEXT)],
    "two chats in turns": [
        _Request(FIRST),
        _Request(NEW_CHAT),
        _Request(NEXT),
        _Request([*NEW_CHAT, *_WORDS[40:60], TURN, *_WORDS[1:4]]),
        _Request([*NEXT, *_WORDS[60:80], TURN, *_WORDS[1:4]]),
    ],
    "first one cancelled while read": [_Request(FIRST, unread=3), _Request(FIRST)],
    "follow-up cancelled while read": [
        _Request(FIRST),
        _Request(NEXT, unread=1),
        _Request(NEXT, unread=2),
        _Request(NEXT),
    ],
    "cancelled while written": [
        _Request(FIRST, cancelled_after=1),
        _Request(NEXT, cancelled_after=4),
        _Request(NEXT),
    ],
    "picture": [
        _Request(FIRST, picture=1),
        _Request(NEXT, picture=1, cancelled_after=3),
        _Request(NEXT, picture=1),
        _Request(FIRST, picture=2),
        _Request(FIRST),
        _Request(NEXT, picture=2),
    ],
    "generator closed": [_Request(FIRST, closed_after=3), _Request(NEXT)],
}


@pytest.mark.parametrize("decoding", ["plain", "speculative"])
@pytest.mark.parametrize("name", SESSIONS)
def test_a_session_is_the_same_with_one_copy(
    model: Model, name: str, decoding: Decoding
) -> None:
    lent, kept = _session(model, SESSIONS[name], decoding, lent=True)
    copied, copies = _session(model, SESSIONS[name], decoding, lent=False)
    assert lent == copied
    assert len(lent[-1].tokens) == REPLY
    assert _prompts(kept) == _prompts(copies)
    for mine, theirs in zip(kept.caches, copies.caches, strict=True):
        for a, b in zip(mine, theirs, strict=True):
            x, y = _contents(a), _contents(b)
            assert len(x) == len(y) and all(map(np.array_equal, x, y))


@pytest.mark.parametrize("decoding", ["plain", "speculative"])
def test_going_back_after_a_cancelled_follow_up(
    model: Model, decoding: Decoding
) -> None:
    """The follow-up cut the entry to the turn it was restored at. The old prompt, asked
    again, reads the rest once more and gets its answer."""
    requests = [_Request(FIRST), _Request(EDITED, unread=1), _Request(FIRST)]
    (first, _, again), _ = _session(model, requests, decoding, lent=True)
    assert again.tokens == first.tokens
    assert again.reused == len(FIRST) - 4  # the last turn's header


@pytest.mark.parametrize("decoding", ["plain", "speculative"])
def test_an_error_drops_only_the_entry_in_use(model: Model, decoding: Decoding) -> None:
    requests = [_Request(NEW_CHAT), _Request(FIRST, broken_after=4)]
    _, kept = _session(model, requests, decoding, lent=True)
    assert _prompts(kept) == [NEW_CHAT]
    answer = _ask(model, kept, _Request(NEXT), decoding)
    assert answer.reused == len(SYSTEM) and len(answer.tokens) == REPLY


@pytest.mark.parametrize("steps", [0, 5])
def test_a_request_cancelled_through_the_engine(
    model: Model, monkeypatch: pytest.MonkeyPatch, steps: int
) -> None:
    """As the runner cancels: while the follow-up is read, or written after some tokens.
    The same follow-up then gets the answer it gets from a cache that made copies."""
    tokenizer = _word_tokenizer()

    def render(
        _tokenizer: object, params: TextGenerationTaskParams, _model: object
    ) -> str:
        content = params.input[0].content
        return tokenizer.decode({"first": FIRST, "next": NEXT}[str(content)])

    monkeypatch.setattr(batch_generator, "_render_prompt", render)
    kept = KVPrefixCache(None)
    cancel_sender, cancel_receiver = mp_channel[TaskId]()
    event_sender, _events = mp_channel[RunnerEvent]()
    engine = SequentialGenerator(
        model=cast(ExoModel, cast(object, model)),
        tokenizer=tokenizer,
        group=None,
        kv_prefix_cache=kept,
        tool_parser=None,
        model_id=ModelId("tiny"),
        device_rank=0,
        cancel_receiver=cancel_receiver,
        event_sender=event_sender,
        check_for_cancel_every=1,
    )

    def run(text: str, cancel_after: int | None = None) -> list[int]:
        task = TextGeneration(
            instance_id=InstanceId("instance"),
            command_id=CommandId(),
            task_params=TextGenerationTaskParams(
                model=ModelId("tiny"),
                input=[InputMessage(role="user", content=InputMessageContent(text))],
                max_output_tokens=REPLY,
                temperature=0.0,
                bench=True,
                use_prefix_cache=True,
            ),
        )
        engine.submit(task)
        tokens: list[int] = []
        for step in range(100):
            if step == cancel_after:
                cancel_sender.send(task.task_id)
                time.sleep(0.2)  # through the queue's feeder thread
            for _, result in engine.step():
                if isinstance(result, TokenChunk):
                    tokens.append(result.token_id)
                if isinstance(result, (FinishedResponse, CancelledResponse)):
                    assert isinstance(result, CancelledResponse) == (
                        cancel_after is not None
                    )
                    return tokens
        raise AssertionError("the request did not end")

    assert len(run("first")) == REPLY
    cancelled = run("next", cancel_after=steps)
    assert len(cancelled) < REPLY and (steps == 0) == (not cancelled)
    assert kept._loan is None
    _poison(kept)
    answer = run("next")
    requests = [_Request(FIRST), _Request(NEXT)]
    (_, copied), _ = _session(model, requests, "speculative", lent=False)
    assert answer[: len(cancelled)] == cancelled and len(answer) == REPLY
    assert answer == copied.tokens


def _memory_in_use() -> int:
    """The GPU lets go of what an operation read only once its command buffer completes,
    which can be after the result is there."""
    mx.synchronize()
    return mx.get_active_memory()


def _written(tokens: int) -> list[KVCache | ArraysCache]:
    kv, state = KVCache(), ArraysCache(size=1)
    kv.update_and_fetch(mx.ones((1, 1, tokens, 64)), mx.ones((1, 1, tokens, 64)))
    filled = mx.full((1, 4), float(tokens))
    state[0] = filled
    mx.eval(kv.keys, kv.values, filled)
    return [state, kv]


def _write(cache: KVCacheType, tokens: int) -> None:
    kv = cache[1]
    assert isinstance(kv, KVCache)
    kv.update_and_fetch(mx.zeros((1, 1, tokens, 64)), mx.zeros((1, 1, tokens, 64)))
    mx.eval(kv.keys, kv.values)


def _tail(cache: KVCacheType, tokens: int) -> prefix_cache.CacheSnapshot:
    snapshot = prefix_cache.snapshot_ssm_states(cache)
    assert snapshot.token_count == tokens
    snapshot.kind = "tail"
    return snapshot


_NO_MODEL = cast(ExoModel, cast(object, None))


@pytest.mark.parametrize("lend", [True, False])
def test_writing_on_makes_no_second_copy(lend: bool) -> None:
    """The answer to a first prompt, then a follow-up that is read and answered."""
    tokens = 50_000
    prompt = mx.arange(tokens + 600)
    mx.eval(prompt)
    kept = KVPrefixCache(None)
    live: KVCacheType = _written(tokens - 2)
    one = sum(int(c.nbytes) for c in live)
    before = _memory_in_use()
    kept.add_kv_cache(prompt[:tokens], live, [_tail(live, tokens - 2)], lend=lend)
    _write(live, 1)
    extra = [_memory_in_use() - before]
    kept.take_back()
    del live

    live, _, index, _ = kept.get_kv_cache(
        _NO_MODEL, prompt, borrow_from=1000 if lend else None
    )
    assert index == 0
    before = _memory_in_use() if lend else before
    _write(live, 100)
    extra.append(_memory_in_use() - before)
    kept.take_back()
    for grown in extra:
        assert grown < 0.1 * one if lend else grown > 0.9 * one


def test_what_a_follow_up_borrows() -> None:
    """Only the entry it will update, and only when little is cut off it. An entry on loan
    is read as a copy, with the rows the borrower writes out of reach."""
    prompt = mx.arange(20_000)
    region = MediaRegion("picture", 9_000, 9_500)
    later = MediaRegion("later", 9_990, 9_995)

    def filled() -> KVPrefixCache:
        kept = KVPrefixCache(None)
        cache = _written(9_998)
        snapshots = [_tail(_written(n), n) for n in (600, 5_000, 9_900, 9_998)]
        for snapshot, kind in zip(
            snapshots, ("root", "turn", "turn", "tail"), strict=True
        ):
            snapshot.kind = kind
        kept.add_kv_cache(prompt[:10_000], cache, snapshots, [region, later])
        return kept

    def follow_up(shared: int, length: int) -> mx.array:
        return mx.concatenate([prompt[:shared], mx.arange(30_000, 30_000 + length)])

    for shared, length, restored, borrows in (
        (10_000, 50, 9_998, True),
        (9_950, 50, 9_900, True),
        (9_950, 12_000, 9_900, False),  # less than half of it: an entry of its own
        (6_000, 50, 5_000, False),  # 5,000 tokens would be cut off
        (700, 50, 600, False),  # the system prompt: a new chat
    ):
        kept = filled()
        entry = kept.caches[0][1]
        live, remaining, index, _ = kept.get_kv_cache(
            _NO_MODEL,
            follow_up(shared, length),
            [region, later],
            borrow_from=600,
        )
        assert index == 0 and len(remaining) == shared + length - restored
        assert (live[1] is entry) is borrows is (kept._loan is not None)
        state = live[0]
        assert isinstance(state, ArraysCache)
        assert cast(mx.array, state[0]).tolist() == [[float(restored)] * 4]
        assert len(kept.prompts[0]) == (restored if borrows else 10_000)
        assert max(s.token_count for s in kept._snapshots[0] or []) == (
            restored if borrows else 9_998
        )
        assert kept._media_regions[0] == (
            [region] if borrows and restored < later.start_pos else [region, later]
        )

    kept = filled()
    borrowed, *_ = kept.get_kv_cache(
        _NO_MODEL, follow_up(10_000, 50), [region, later], borrow_from=600
    )
    _write(borrowed, 40)
    other, _, _, _ = kept.get_kv_cache(
        _NO_MODEL, follow_up(9_950, 50), [region, later], borrow_from=600
    )
    copy = other[1]
    assert copy is not borrowed[1] and isinstance(copy, KVCache)
    assert copy.offset == 9_900
    _write(other, 40)
    kept.take_back()
    back = kept.caches[0][1]
    assert isinstance(back, KVCache) and back is not borrowed[1]
    assert back.offset == 9_998 and back.keys is not None
    assert np.all(np.array(back.keys[:, :, :9_998]) == 1)
    emptied = borrowed[1]
    assert isinstance(emptied, KVCache) and emptied.keys is None


def test_a_returned_entry_holds_nothing_unevaluated() -> None:
    """A lazy array would keep the buffers from before the last writes alive."""
    kept, live = KVPrefixCache(None), QSAKVCache()

    def write(tokens: int) -> None:
        live.update_index(mx.ones((1, tokens, 512)))
        live.store_pooled(live.pooled_blocks, mx.ones((1, tokens // 4, 512)))
        live.update_and_fetch(
            mx.ones((1, 1, tokens, 512)), mx.ones((1, 1, tokens, 512))
        )

    write(4096)
    mx.eval(vars(live))
    kept.add_kv_cache(mx.arange(4096), [live], lend=True)
    write(4)  # grows every buffer, and nobody reads them
    kept.take_back()
    held = _memory_in_use()
    mx.eval([vars(c) for c in kept.caches[0]])
    assert _memory_in_use() == held


def test_an_entry_evicted_while_lent_stays_away() -> None:
    kept = KVPrefixCache(None)
    live = _written(98)
    kept.add_kv_cache(mx.arange(100), live, [_tail(live, 98)], lend=True)
    kept._remove(0)
    kept.add_kv_cache(mx.arange(500, 600), _written(98))
    _write(live, 5)
    kept.take_back()
    assert [int(p[0].item()) for p in kept.prompts] == [500]
    assert prefix_cache.cache_length(live) == 103  # still the request's own
