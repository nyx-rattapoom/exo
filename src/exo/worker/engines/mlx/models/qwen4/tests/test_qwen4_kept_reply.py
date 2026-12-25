# pyright: reportAny=false, reportPrivateUsage=false, reportUnusedFunction=false
"""EXO_KEEP_REPLY: a prefix cache entry also covers the reply (KVPrefixCache.keep_reply). A
follow-up that repeats it exactly goes on from its end; every other one gets the tokens,
scores and reused length it gets without the switch, bit for bit. As in
test_qwen4_lent_cache.py, everything in a buffer after its entry's length is NaN between the
requests. The two-rank cases are in test_qwen4_exp_mtp_overlap.py."""

from typing import cast

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.cache import ArraysCache, KVCache

from exo.worker.engines.mlx import cache as prefix_cache
from exo.worker.engines.mlx.cache import CacheSnapshot, KVPrefixCache
from exo.worker.engines.mlx.generator import generate
from exo.worker.engines.mlx.models.qwen4.qwen4_exp import Model
from exo.worker.engines.mlx.models.qwen4.tests import test_qwen4_lent_cache
from exo.worker.engines.mlx.models.qwen4.tests.test_qwen4_exp_mtp_overlap import (
    TURN,
    _contents,
    _word_tokenizer,
)
from exo.worker.engines.mlx.models.qwen4.tests.test_qwen4_lent_cache import (
    _NO_MODEL,
    _WORDS,
    FIRST,
    NEW_CHAT,
    REPLY,
    Decoding,
    _Answer,
    _ask,
    _poison,
    _prompts,
    _Request,
    _tail,
    _write,
    _written,
)
from exo.worker.engines.mlx.types import KVCacheType
from exo.worker.engines.mlx.types import Model as ExoModel

# Its fixtures too
_on_the_cpu = test_qwen4_lent_cache._on_the_cpu
_limits = test_qwen4_lent_cache._limits
model = test_qwen4_lent_cache.model

DECODING: tuple[Decoding, ...] = ("plain", "speculative")
MESSAGE = [TURN, *_WORDS[720:760], TURN, *_WORDS[1:4]]


@pytest.fixture(autouse=True)
def _kept(monkeypatch: pytest.MonkeyPatch, _limits: None) -> None:
    _switch(monkeypatch, True)


def _switch(patch: pytest.MonkeyPatch, on: bool) -> None:
    for module in (prefix_cache, generate):
        patch.setattr(module, "KEEP_REPLY", on)


def _session(
    model: Model, requests: list[_Request], decoding: Decoding, keep: bool = True
) -> tuple[list[_Answer], KVPrefixCache]:
    kept = KVPrefixCache(None)
    answers: list[_Answer] = []
    with pytest.MonkeyPatch.context() as patch:
        _switch(patch, keep)
        for request in requests:
            answers.append(_ask(model, kept, request, decoding))
            _poison(kept)
    return answers, kept


def _reply(
    model: Model, prompt: list[int], decoding: Decoding, **request: int
) -> list[int]:
    (answer,), _ = _session(model, [_Request(prompt, **request)], decoding)
    return answer.tokens


def _kinds(kept: KVPrefixCache) -> list[list[tuple[str, int]]]:
    return [[(s.kind, s.token_count) for s in found or []] for found in kept._snapshots]


@pytest.mark.parametrize("picture", [None, 1])
@pytest.mark.parametrize("decoding", DECODING)
def test_three_turns_read_only_what_is_new(
    model: Model, decoding: Decoding, picture: int | None
) -> None:
    kept, prompt, reused = KVPrefixCache(None), FIRST, list[int | None]()
    covered = list[int]()
    for _ in range(3):
        answer = _ask(model, kept, _Request(prompt, picture=picture), decoding)
        reused.append(answer.reused)
        (entry,), (snapshots,) = _prompts(kept), _kinds(kept)
        assert entry == [*prompt, *answer.tokens][: len(entry)]
        assert len(entry) >= len(prompt) + REPLY - 2
        kinds = [kind for kind, _ in snapshots]
        assert kinds.count("reply") == kinds.count("tail") == 1
        assert ("reply", len(entry)) in snapshots
        assert ("tail", len(prompt) - 2) in snapshots
        covered.append(len(entry))
        _poison(kept)
        prompt = [*prompt, *answer.tokens, *MESSAGE]
    assert reused == [0, *covered[:2]]


def test_a_follow_up_scores_as_the_same_steps_without_a_cache(model: Model) -> None:
    """One token at a time, so that the steps can be repeated here."""
    first = _reply(model, FIRST, "plain")
    prompt = [*FIRST, *first, *MESSAGE]
    (_, answer), _ = _session(model, [_Request(FIRST), _Request(prompt)], "plain")
    assert answer.reused == len(FIRST) + REPLY
    exo_model = cast(ExoModel, cast(object, model))
    tokenizer, cache = _word_tokenizer(), cast(KVCacheType, model.make_cache())

    def read(tokens: list[int], start: int) -> None:
        ids = mx.array(tokens)
        stops = generate.plan_turn_checkpoints(tokenizer, ids, start, cache)
        generate.prefill(
            exo_model, tokenizer, lambda x: mx.argmax(x, axis=-1), ids[start:-1],
            cache, None, None, None, stops,
        )  # fmt: skip

    def write(tokens: list[int]) -> list[float]:
        scores: list[float] = []
        for token, following in zip(tokens, [*tokens[1:], None], strict=True):
            logits = model(mx.array([[token]]), cache)[0, -1]  # pyright: ignore[reportArgumentType]
            logprobs = logits - mx.logsumexp(logits, keepdims=True)
            mx.eval(logprobs)
            if following is not None:
                scores.append(float(logprobs[following].item()))
        return scores

    read(FIRST, 0)
    write([*FIRST[-2:], *first])
    read(prompt, len(FIRST) + REPLY)
    scores = write([*prompt[-2:], *answer.tokens])[1:]
    assert answer.scores[::6] == scores


@pytest.mark.parametrize("decoding", DECODING)
def test_what_does_not_repeat_the_reply_is_as_before(
    model: Model, decoding: Decoding
) -> None:
    reply = _reply(model, FIRST, decoding)
    changed = [*reply[:5], (reply[5] + 1) % 240, *reply[6:]]
    sessions = {
        "changed": [_Request(FIRST), _Request([*FIRST, *changed, *MESSAGE])],
        "cut short": [_Request(FIRST), _Request([*FIRST, *reply[:4], *MESSAGE])],
        "asked again": [_Request(FIRST), _Request(FIRST)],
        "edited": [_Request(FIRST), _Request([*FIRST[:-3], *_WORDS[800:840], *MESSAGE])],
        "new chat": [_Request(FIRST), _Request(NEW_CHAT)],
        "cancelled": [
            _Request(FIRST, cancelled_after=4),
            _Request([*FIRST, *reply[:3], *MESSAGE]),
        ],
        "closed": [_Request(FIRST, closed_after=3), _Request([*FIRST, *reply[:3], *MESSAGE])],
        "other picture": [
            _Request(FIRST, picture=1),
            _Request([*FIRST, *reply, *MESSAGE], picture=2),
        ],
    }  # fmt: skip
    for name, requests in sessions.items():
        mine, _ = _session(model, requests, decoding)
        before, _ = _session(model, requests, decoding, keep=False)
        assert mine == before, name


@pytest.mark.parametrize("decoding", DECODING)
def test_a_cancelled_follow_up_leaves_the_kept_reply(
    model: Model, decoding: Decoding
) -> None:
    reply = _reply(model, FIRST, decoding)
    follow_up = [*FIRST, *reply, *MESSAGE]
    asked = [_Request(FIRST), _Request(follow_up, unread=1), _Request(follow_up)]
    (_, _, again), kept = _session(model, asked, decoding)
    (_, straight), other = _session(model, [asked[0], asked[2]], decoding)
    assert again == straight and (again.reused or 0) > len(FIRST)
    for mine, theirs in zip(kept.caches[0], other.caches[0], strict=True):
        assert all(map(np.array_equal, _contents(mine), _contents(theirs)))


def test_the_same_prompt_after_an_empty_reply(
    model: Model, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reply's end is then the prompt's, and decoding still needs its last two tokens."""
    (end, *_) = _reply(model, FIRST, "speculative")
    monkeypatch.setattr(
        test_qwen4_lent_cache, "_word_tokenizer", lambda: _word_tokenizer(end)
    )
    (first, again), kept = _session(
        model, [_Request(FIRST), _Request(FIRST)], "speculative"
    )
    assert first.tokens == again.tokens == [end]
    assert again.reused == len(FIRST) - 2 and _prompts(kept) == [FIRST]


def _answered(
    kept: KVPrefixCache, tokens: int, reply: int
) -> tuple[mx.array, KVCacheType]:
    """An entry of ``tokens`` prompt tokens and a reply of ``reply`` more."""
    prompt, live = mx.arange(tokens), cast(KVCacheType, _written(tokens - 2))
    kept.add_kv_cache(prompt, live, [_tail(live, tokens - 2)], lend=True)
    _write(live, 2 + reply)
    state = live[0]
    assert isinstance(state, ArraysCache)
    state[0] = mx.full((1, 4), float(tokens + reply))
    kept.keep_reply(prompt, list(range(50_000, 50_000 + reply)), live)
    kept.take_back()
    return prompt, live


def test_a_long_reply_does_not_make_a_copy() -> None:
    """A prompt that changes a long reply borrows the entry all the same, and a follow-up
    writes neither into the snapshot at the reply's end nor into the entry's own state."""
    kept = KVPrefixCache(None)
    prompt, _ = _answered(kept, 10_000, 6_000)
    entry = kept.caches[0][1]
    assert isinstance(entry, KVCache) and entry.offset == 16_000
    other = mx.concatenate([prompt, mx.array([7, 8, 9])])
    live, remaining, _, _ = kept.get_kv_cache(_NO_MODEL, other, borrow_from=1000)
    assert live[1] is entry and entry.offset == 9_998 and len(remaining) == 5
    kept.take_back()
    assert _prompts(kept) == [list(range(9_998))]

    kept = KVPrefixCache(None)
    _, _ = _answered(kept, 10_000, 6_000)
    follow_up = mx.concatenate([kept.prompts[0], mx.arange(5)])
    live, remaining, _, _ = kept.get_kv_cache(_NO_MODEL, follow_up, borrow_from=1000)
    assert len(remaining) == 5
    live[0][0] = mx.zeros((1, 4))  # pyright: ignore[reportIndexIssue]
    reply_end = (kept._snapshots[0] or [])[-1]
    for state in (reply_end.states[0], kept.caches[0][0]):
        assert isinstance(state, ArraysCache)
        assert cast(mx.array, state[0]).tolist() == [[16_000.0] * 4]


def test_a_kept_reply_is_one_more_state() -> None:
    kept = KVPrefixCache(None)
    _answered(kept, 10_000, 50)
    (kinds,) = _kinds(kept)
    assert kinds == [("tail", 9_998), ("reply", 10_050)]
    older = CacheSnapshot([None], 5, "reply")
    for others in ([CacheSnapshot([None], 4)], [CacheSnapshot([None], 4, "tail")]):
        newer = CacheSnapshot([None], 9, "reply")
        found = prefix_cache.retain_snapshots([older, *others, newer])
        assert [s.token_count for s in found] == [4, 9]
