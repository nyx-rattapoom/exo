"""Turn-boundary checkpoints: prefill stops at the end of the system prompt (pinned root)
and at the last <|im_start|>, snapshots the recurrent state there, and the prefix cache
keeps a bounded set of snapshots per entry."""

import math
from collections.abc import Iterator
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_lm.models.cache import ArraysCache, KVCache
from mlx_lm.tokenizer_utils import TokenizerWrapper
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

import exo.worker.engines.mlx.cache as cache_module
from exo.worker.engines.mlx.cache import (
    CacheSnapshot,
    KVPrefixCache,
    SnapshotKind,
    TurnCheckpoint,
    chunk_sizes,
    retain_snapshots,
    turn_boundary_checkpoints,
)
from exo.worker.engines.mlx.generator.generate import (
    plan_turn_checkpoints,
    prefill,
)
from exo.worker.engines.mlx.models.qwen3.qwen4_exp import Model as Qwen4ExpModel
from exo.worker.engines.mlx.models.qwen3.qwen4_exp import QSAKVCache
from exo.worker.engines.mlx.mtp.decode import HeadPrimer, MtpRuntime
from exo.worker.engines.mlx.types import KVCacheType, Model

TURN = 1  # <|im_start|>
VOCAB = ["<unk>", "<|im_start|>", "<|im_end|>"] + [f"w{i}" for i in range(29)]


# ── Pure functions ──────────────────────────────────────────────────────── #


def _conversation(system: int, user: int, header: int = 3) -> list[int]:
    """[TURN, system tokens..., TURN, user tokens..., TURN, header tokens...]."""
    return [TURN] + [5] * system + [TURN] + [6] * user + [TURN] + [7] * header


def test_cuts_at_the_root_and_the_last_turn() -> None:
    tokens = _conversation(system=20, user=10)
    root, last = 21, 32
    assert tokens[root] == TURN and tokens[last] == TURN
    assert turn_boundary_checkpoints(tokens, 0, len(tokens) - 2, TURN, 8) == [
        TurnCheckpoint(root, "root"),
        TurnCheckpoint(last, "turn"),
    ]


def test_a_short_system_prompt_is_no_root() -> None:
    tokens = _conversation(system=20, user=10)
    assert turn_boundary_checkpoints(tokens, 0, len(tokens) - 2, TURN, 64) == [
        TurnCheckpoint(32, "turn")
    ]


def test_cuts_only_inside_the_prefill() -> None:
    tokens = _conversation(system=20, user=10)
    # Resumed after the root: only the last turn is left
    assert turn_boundary_checkpoints(tokens, 21, len(tokens) - 2, TURN, 8) == [
        TurnCheckpoint(32, "turn")
    ]
    # Resumed at the last turn: nothing
    assert turn_boundary_checkpoints(tokens, 32, len(tokens) - 2, TURN, 8) == []
    # A prefill that ends before the last turn
    assert turn_boundary_checkpoints(tokens, 0, 30, TURN, 8) == [
        TurnCheckpoint(21, "root")
    ]


def test_the_root_and_the_last_turn_at_one_position_is_the_root() -> None:
    tokens = [TURN] + [5] * 20 + [TURN] + [7] * 3
    assert turn_boundary_checkpoints(tokens, 0, len(tokens) - 2, TURN, 8) == [
        TurnCheckpoint(21, "root")
    ]


def test_the_root_follows_every_leading_system_message() -> None:
    system = 9
    # Qwen4: the reasoning effort and the tools, then the client's system prompt
    tokens = [TURN, system] + [5] * 20 + [TURN, system] + [5] * 30 + [TURN, 6, 6]
    tokens += [TURN, 7, 7, 7]
    root, last = 54, 57
    assert tokens[root] == TURN and tokens[root + 1] != system
    assert tokens[last] == TURN
    assert turn_boundary_checkpoints(
        tokens, 0, len(tokens) - 2, TURN, 8, system_token=system
    ) == [TurnCheckpoint(root, "root"), TurnCheckpoint(last, "turn")]
    # Without the role token: the first boundary
    assert turn_boundary_checkpoints(tokens, 0, len(tokens) - 2, TURN, 8)[0] == (
        TurnCheckpoint(22, "root")
    )


def test_no_turn_token_no_cuts() -> None:
    assert turn_boundary_checkpoints([5] * 40, 0, 38, TURN, 8) == []


def test_chunk_sizes_without_stops_are_the_fixed_steps() -> None:
    assert chunk_sizes(10_240, 4096) == [4096, 4096, 2048]
    assert chunk_sizes(0, 4096) == []
    assert chunk_sizes(4096, 4096) == [4096]


def test_chunk_sizes_end_at_every_stop() -> None:
    sizes = chunk_sizes(10_000, 4096, [3000, 9000])
    assert sizes == [3000, 4096, 1904, 1000]
    ends = [sum(sizes[: i + 1]) for i in range(len(sizes))]
    assert 3000 in ends and 9000 in ends and ends[-1] == 10_000
    # Stops outside (0, total) and repeats change nothing
    assert chunk_sizes(100, 64, [0, 100, 150, 40, 40]) == [40, 60]


def _snapshot(token_count: int, kind: SnapshotKind = "chunk") -> CacheSnapshot:
    return CacheSnapshot(states=[], token_count=token_count, kind=kind)


def test_untagged_snapshots_are_kept_whole() -> None:
    snapshots = [_snapshot(i * 100) for i in range(40)]
    assert retain_snapshots(snapshots) is snapshots


def test_retention_is_bounded() -> None:
    snapshots = (
        [_snapshot(50, "root")]
        + [_snapshot(100 + i, "chunk") for i in range(20)]
        + [_snapshot(1000 + i, "turn") for i in range(20)]
        + [_snapshot(2000 + i, "tail") for i in range(3)]
    )
    kept = retain_snapshots(snapshots, keep_turns=8, keep_chunks=4)
    positions = [s.token_count for s in kept]
    assert positions == sorted(positions)
    assert [s.token_count for s in kept if s.kind == "root"] == [50]
    assert [s.token_count for s in kept if s.kind == "tail"] == [2002]
    assert [s.token_count for s in kept if s.kind == "turn"] == list(range(1012, 1020))
    assert [s.token_count for s in kept if s.kind == "chunk"] == list(range(116, 120))


def test_retention_keeps_one_snapshot_per_position_and_none_at_zero() -> None:
    root = _snapshot(300, "root")
    kept = retain_snapshots(
        [_snapshot(0), _snapshot(300), root, _snapshot(400, "tail")]
    )
    assert kept[0] is root
    assert [s.token_count for s in kept] == [300, 400]


# ── The prefix cache ───────────────────────────────────────────────────── #


def _kv_cache(length: int) -> KVCache:
    cache = KVCache()
    cache.update_and_fetch(mx.zeros((1, 1, length, 4)), mx.zeros((1, 1, length, 4)))
    return cache


def _state_snapshot(
    token_count: int, kind: SnapshotKind, hidden: mx.array | None = None
) -> CacheSnapshot:
    state = ArraysCache(size=1)
    state[0] = mx.full((1, 4), float(token_count))
    return CacheSnapshot(
        states=[state, None], token_count=token_count, kind=kind, mtp_hidden=hidden
    )


def test_an_update_bounds_the_entry_snapshots() -> None:
    prefix_cache = KVPrefixCache(None)
    prompt = mx.arange(4000)
    turns = [_state_snapshot(100 * i, "turn") for i in range(1, 30)]
    prefix_cache.add_kv_cache(
        prompt[:3000],
        [ArraysCache(size=1), _kv_cache(2998)],
        [_state_snapshot(64, "root"), *turns],
    )
    prefix_cache.update_kv_cache(
        0,
        prompt,
        [ArraysCache(size=1), _kv_cache(3998)],
        [_state_snapshot(3000, "chunk"), _state_snapshot(3998, "tail")],
        restore_pos=3000,
    )
    kept = prefix_cache._snapshots[0]  # pyright: ignore[reportPrivateUsage]
    assert kept is not None
    assert [s.kind for s in kept].count("turn") == 8
    assert kept[0].kind == "root" and kept[-1].kind == "tail"


def test_an_update_restored_at_the_root_adds_an_entry_with_the_root() -> None:
    prefix_cache = KVPrefixCache(None)
    hidden = mx.ones((1, 1, 4))
    root = _state_snapshot(500, "root", hidden)
    first = mx.arange(2000)
    prefix_cache.add_kv_cache(
        first,
        [ArraysCache(size=1), _kv_cache(1998)],
        [root, _state_snapshot(1998, "tail")],
    )
    assert prefix_cache.is_root_restore(0, 500)
    assert not prefix_cache.is_root_restore(0, 1998)
    restored = prefix_cache.restored_mtp_hidden(0, 500)
    assert restored is not None and restored.tolist() == hidden.tolist()
    assert prefix_cache.restored_mtp_hidden(0, 1998) is None

    second = mx.concatenate([mx.arange(500), mx.arange(5000, 6000)])
    prefix_cache.update_kv_cache(
        0,
        second,
        [ArraysCache(size=1), _kv_cache(1498)],
        [_state_snapshot(1000, "chunk"), _state_snapshot(1498, "chunk")],
        restore_pos=500,
    )
    assert [p.tolist() for p in prefix_cache.prompts] == [
        first.tolist(),
        second.tolist(),
    ]
    kept = prefix_cache._snapshots[1]  # pyright: ignore[reportPrivateUsage]
    assert kept is not None
    assert [(s.token_count, s.kind) for s in kept] == [
        (500, "root"),
        (1000, "chunk"),
        (1498, "chunk"),
    ]


# ── Prefill with a toy recurrent model ─────────────────────────────────── #


class _ToyRecurrent(nn.Module):
    """A recurrent layer (ArraysCache: s_t = s_{t-1} / 2 + embed(x_t)) and an attention
    layer's KV cache; logits from the state."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(len(VOCAB), 8)
        self.out = nn.Linear(8, len(VOCAB))
        self.layers = [nn.Identity(), nn.Identity()]
        self.calls: list[int] = []

    def make_cache(self) -> list[ArraysCache | KVCache]:
        return [ArraysCache(size=1), KVCache()]

    def __call__(
        self,
        inputs: mx.array,
        cache: KVCacheType | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        assert cache is not None
        recurrent, attention = cast(list[ArraysCache | KVCache], cache)
        assert isinstance(recurrent, ArraysCache) and isinstance(attention, KVCache)
        self.calls.append(int(inputs.shape[1]))
        embedded = self.embed(inputs)
        previous = cast(mx.array | None, recurrent[0])
        state = previous if previous is not None else mx.zeros((1, 8))
        states: list[mx.array] = []
        for t in range(int(inputs.shape[1])):
            state = state / 2 + embedded[:, t]
            states.append(state)
        recurrent[0] = state
        hidden = mx.stack(states, axis=1)
        attention.update_and_fetch(hidden[:, None], hidden[:, None])
        return self.out(hidden)


@pytest.fixture
def tokenizer() -> TokenizerWrapper:
    backend = Tokenizer(
        WordLevel({t: i for i, t in enumerate(VOCAB)}, unk_token="<unk>")
    )
    backend.pre_tokenizer = WhitespaceSplit()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        additional_special_tokens=["<|im_start|>", "<|im_end|>"],
    )
    return TokenizerWrapper(fast)


def _greedy(logits: mx.array) -> mx.array:
    return mx.argmax(logits, axis=-1)


def _prefill(
    model: _ToyRecurrent,
    tokenizer: TokenizerWrapper,
    tokens: mx.array,
    checkpoints: list[TurnCheckpoint] | None,
    cache: KVCacheType | None = None,
) -> tuple[KVCacheType, list[CacheSnapshot]]:
    cache = cache if cache is not None else model.make_cache()
    _, _, snapshots = prefill(
        cast(Model, cast(object, model)),
        tokenizer,
        _greedy,
        tokens[:-1],
        cache,
        None,
        None,
        None,
        checkpoints=checkpoints,
    )
    return cache, snapshots


def _close(a: list[float], b: list[float]) -> bool:
    return len(a) == len(b) and all(
        math.isclose(x, y, rel_tol=1e-6, abs_tol=1e-6)
        for x, y in zip(a, b, strict=True)
    )


def _state(cache: KVCacheType) -> list[float]:
    recurrent = cache[0]
    assert isinstance(recurrent, ArraysCache)
    value = cast(object, recurrent[0])
    assert isinstance(value, mx.array)
    return cast(list[float], value.reshape(-1).tolist())


def test_turn_token_comes_from_the_tokenizer(tokenizer: TokenizerWrapper) -> None:
    model = _ToyRecurrent()
    tokens = mx.array(_conversation(system=600, user=40))
    plan = plan_turn_checkpoints(tokenizer, tokens, 0, model.make_cache())
    assert plan == [TurnCheckpoint(601, "root"), TurnCheckpoint(642, "turn")]
    # A cache without recurrent state: nothing to checkpoint
    assert plan_turn_checkpoints(tokenizer, tokens, 0, [KVCache()]) is None


def test_prefill_snapshots_at_the_checkpoints(tokenizer: TokenizerWrapper) -> None:
    model = _ToyRecurrent()
    tokens = mx.array(_conversation(system=600, user=40, header=4))
    plan = plan_turn_checkpoints(tokenizer, tokens, 0, model.make_cache())
    assert plan is not None
    cache, snapshots = _prefill(model, tokenizer, tokens, plan)
    tagged = {s.token_count: s.kind for s in snapshots}
    assert tagged[601] == "root" and tagged[642] == "turn"
    assert tagged[len(tokens) - 2] == "tail"
    assert len({s.token_count for s in snapshots}) == len(snapshots)

    # Parity with prefills that stop there by themselves
    for snapshot in snapshots:
        if snapshot.kind in ("root", "turn"):
            reference, _ = _prefill(
                model, tokenizer, tokens[: snapshot.token_count + 2], None
            )
            assert _close(_state(cast(KVCacheType, snapshot.states)), _state(reference))

    # The cache left for decoding is the one a prefill without checkpoints leaves
    plain, plain_snapshots = _prefill(model, tokenizer, tokens, None)
    assert _close(_state(cache), _state(plain))
    assert all(s.kind == "chunk" for s in plain_snapshots)


def test_a_rewritten_turn_resumes_at_the_turn_boundary(
    tokenizer: TokenizerWrapper,
) -> None:
    model = _ToyRecurrent()
    first = _conversation(system=600, user=40, header=4)
    last_turn = 642
    prefix_cache = KVPrefixCache(None)
    tokens = mx.array(first)
    plan = plan_turn_checkpoints(tokenizer, tokens, 0, model.make_cache())
    cache, snapshots = _prefill(model, tokenizer, tokens, plan)
    prefix_cache.add_kv_cache(tokens, cache, snapshots)

    # The next request renders this turn differently from its header on
    second = mx.array(first[:last_turn] + [TURN] + [8] * 30 + [TURN] + [7] * 4)
    restored, remaining, index, _ = prefix_cache.get_kv_cache(
        cast(Model, cast(object, model)), second
    )
    assert index == 0
    assert len(second) - len(remaining) == last_turn
    reference, _ = _prefill(model, tokenizer, tokens[: last_turn + 2], None)
    assert _close(_state(restored), _state(reference))

    # Without the checkpoints, the snapshot before it is the start of the prompt
    plain_cache = KVPrefixCache(None)
    plain, plain_snapshots = _prefill(model, tokenizer, tokens, None)
    plain_cache.add_kv_cache(tokens, plain, plain_snapshots)
    _, plain_remaining, _, _ = plain_cache.get_kv_cache(
        cast(Model, cast(object, model)), second
    )
    assert len(plain_remaining) == len(second)


def _request(
    model: _ToyRecurrent,
    tokenizer: TokenizerWrapper,
    prefix_cache: KVPrefixCache,
    tokens: mx.array,
) -> int:
    """One request as mlx_generate serves it (restore, checkpoint plan, prefill, then
    the entry update or a new entry); the prefix hit length."""
    cache, remaining, index, _ = prefix_cache.get_kv_cache(
        cast(Model, cast(object, model)), tokens
    )
    hit = len(tokens) - len(remaining)
    plan = plan_turn_checkpoints(
        tokenizer,
        tokens,
        hit,
        cache,
        restored_at_root=index is not None
        and hit > 0
        and prefix_cache.is_root_restore(index, hit),
    )
    _, snapshots = _prefill(model, tokenizer, remaining, plan, cache)
    if index is not None and hit / len(tokens) >= 0.5:
        prefix_cache.update_kv_cache(index, tokens, cache, snapshots, restore_pos=hit)
    else:
        prefix_cache.add_kv_cache(tokens, cache, snapshots)
    return hit


@pytest.fixture
def no_memory_pressure() -> Iterator[None]:
    with patch.object(cache_module, "get_memory_used_percentage", return_value=0.1):
        yield


@pytest.mark.usefixtures("no_memory_pressure")
def test_chats_sharing_only_the_system_prompt_keep_their_own_entries(
    tokenizer: TokenizerWrapper,
) -> None:
    model = _ToyRecurrent()
    prefix_cache = KVPrefixCache(None)
    root = 601
    chat_a = _conversation(system=600, user=40)
    chat_b = chat_a[: root + 1] + [8] * 40 + [TURN] + [7] * 3
    assert _request(model, tokenizer, prefix_cache, mx.array(chat_a)) == 0
    assert _request(model, tokenizer, prefix_cache, mx.array(chat_b)) == root

    # Chat A's next turn resumes after its whole first prompt, not at the root
    next_a = chat_a + [9] * 20 + [TURN] + [6] * 10 + [TURN] + [7] * 3
    assert _request(model, tokenizer, prefix_cache, mx.array(next_a)) == len(chat_a) - 2


@pytest.mark.usefixtures("no_memory_pressure")
def test_the_root_outlives_its_entry_and_newer_chunks(
    tokenizer: TokenizerWrapper, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cache_module, "_MAX_ENTRIES", 1)
    model = _ToyRecurrent()
    prefix_cache = KVPrefixCache(None)
    root = 601
    chat_a = _conversation(system=600, user=40)
    _request(model, tokenizer, prefix_cache, mx.array(chat_a))
    # A long chat from the root: more than 4 chunk ends after it, and its entry
    # evicts chat A's (the cache holds one)
    chat_b = chat_a[: root + 1] + [8] * (5 * 4096 + 100) + [TURN] + [7] * 3
    assert _request(model, tokenizer, prefix_cache, mx.array(chat_b)) == root
    assert [len(p) for p in prefix_cache.prompts] == [len(chat_b)]

    chat_c = chat_a[: root + 1] + [9] * 40 + [TURN] + [7] * 3
    restored, remaining, index, _ = prefix_cache.get_kv_cache(
        cast(Model, cast(object, model)), mx.array(chat_c)
    )
    assert index == 0 and len(chat_c) - len(remaining) == root
    reference, _ = _prefill(model, tokenizer, mx.array(chat_a[: root + 2]), None)
    assert _close(_state(restored), _state(reference))


# ── The MTP heads after a restore ──────────────────────────────────────── #


class _RecordingHead:
    def __init__(self) -> None:
        self.calls: list[tuple[list[float], int]] = []

    def forward(
        self, hidden: mx.array, embedded: mx.array, cache: KVCache
    ) -> tuple[mx.array, mx.array]:
        self.calls.append(
            (cast(list[float], hidden[0, :, 0].tolist()), int(embedded.shape[1]))
        )
        cache.update_and_fetch(
            mx.zeros((1, 1, hidden.shape[1], 2)), mx.zeros((1, 1, hidden.shape[1], 2))
        )
        return hidden, hidden


def test_the_head_primer_pairs_the_kept_hidden_with_the_first_token() -> None:
    head = _RecordingHead()

    def embed(ids: mx.array) -> mx.array:
        return mx.zeros((*ids.shape, 4))

    runtime = SimpleNamespace(head=head, inner=SimpleNamespace(embed_tokens=embed))
    previous = mx.full((1, 1, 4), 7.0)
    primer = HeadPrimer(
        cast(MtpRuntime, cast(object, runtime)),
        mx.arange(6),
        KVCache(),
        limit=4,
        previous_hidden=previous,
    )
    chunk = mx.broadcast_to(mx.arange(4, dtype=mx.float32)[None, :, None], (1, 4, 4))
    primer(chunk)
    assert head.calls[0] == ([7.0], 1)
    assert head.calls[1] == ([0.0, 1.0, 2.0, 3.0], 4)
    assert primer.primed == 5
    assert primer.last_hidden is not None
    assert primer.last_hidden.tolist() == [[[3.0] * 4]]
    # Only once (the trailing re-feed of the last token is ignored)
    primer(chunk[:, :1])
    assert len(head.calls) == 2 and primer.ignored_chunks == 1


class _Tracker:
    def __init__(self, recent: list[tuple[int, mx.array]]) -> None:
        self.current: QSAKVCache | None = None
        self.recent = recent


def test_qwen4_head_resumes_with_the_kept_streams() -> None:
    head_cache = QSAKVCache()
    head_cache.update_and_fetch(mx.zeros((1, 1, 10, 2)), mx.zeros((1, 1, 10, 2)))
    stream = mx.ones((1, 1, 2, 4))
    tracker = _Tracker([(3, mx.zeros((1, 1, 2, 4)))])
    stage = SimpleNamespace(
        language_model=SimpleNamespace(mtp=tracker), layers=[object(), object()]
    )
    caches: list[object] = [ArraysCache(size=2), QSAKVCache(), head_cache]
    model = cast(Qwen4ExpModel, cast(object, stage))
    Qwen4ExpModel.spec_restore_head(model, caches, 8, stream)
    assert head_cache.offset == 7
    assert tracker.current is head_cache
    assert tracker.recent == [(7, stream)]
    assert Qwen4ExpModel.spec_stream_at(model, caches, 7) is stream
    assert Qwen4ExpModel.spec_stream_at(model, caches, 6) is None
    # Streams the head kept for another request's caches
    other: list[object] = [ArraysCache(size=2), QSAKVCache(), QSAKVCache()]
    assert Qwen4ExpModel.spec_stream_at(model, other, 7) is None
