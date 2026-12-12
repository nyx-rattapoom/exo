"""Int8 recurrent-state snapshots (EXO_SNAPSHOT_INT8): the codec's round-trip error, which
states it encodes, the exact-mode switch, where prefill keeps checkpoints, and restores."""

import math
from collections.abc import Iterator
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
    retain_snapshots,
    settle_prefill_snapshots,
    snapshot_limits,
)
from exo.worker.engines.mlx.generator.generate import plan_turn_checkpoints, prefill
from exo.worker.engines.mlx.state_codec import (
    BLOCK,
    ERROR_BOUND,
    EncodedArraysCache,
    Int8Array,
    decode,
    encode,
    encode_arrays_cache,
    is_encodable,
)
from exo.worker.engines.mlx.types import KVCacheType, Model

TURN = 1  # <|im_start|>
VOCAB = ["<unk>", "<|im_start|>", "<|im_end|>"] + [f"w{i}" for i in range(29)]
STATE_SHAPE = (1, 2, 4, 2 * BLOCK)


@pytest.fixture
def int8_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cache_module, "SNAPSHOT_INT8", True)


@pytest.fixture
def exact_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cache_module, "SNAPSHOT_INT8", False)


@pytest.fixture
def no_memory_pressure() -> Iterator[None]:
    with patch.object(cache_module, "get_memory_used_percentage", return_value=0.1):
        yield


def _values(a: mx.array) -> list[float]:
    return cast(list[float], a.astype(mx.float32).reshape(-1).tolist())


def _block_errors(original: mx.array, decoded: mx.array) -> tuple[mx.array, mx.array]:
    """Per block of the last axis: the largest |error| and max|original|."""
    *rows, width = original.shape
    blocks = original.reshape(*rows, width // BLOCK, BLOCK)
    errors = mx.abs(decoded.reshape(*rows, width // BLOCK, BLOCK) - blocks)
    return mx.max(errors, axis=-1), mx.max(mx.abs(blocks), axis=-1)


# ── The codec ───────────────────────────────────────────────────────────── #


def test_round_trip_error_is_within_half_a_step_of_each_block() -> None:
    mx.random.seed(0)
    # Rows of very different magnitudes, an all-zero block and a block of one spike
    magnitudes = mx.exp(mx.random.uniform(-6, 3, (2, 4, 8, 1)) * math.log(10))
    state = mx.random.normal((2, 4, 8, 4 * BLOCK)) * magnitudes
    state[0, 0, 0, :BLOCK] = 0.0
    state[0, 0, 1, :BLOCK] = 0.0
    state[0, 0, 1, 5] = -7.5
    encoded = encode(state)
    assert encoded.codes.dtype == mx.int8 and encoded.scales.dtype == mx.bfloat16
    decoded = decode(encoded)
    assert decoded.shape == state.shape and decoded.dtype == mx.float32

    worst, peak = _block_errors(state, decoded)
    assert bool(mx.all(worst <= ERROR_BOUND * peak / 127 + 1e-30).item())
    assert _values(decoded[0, 0, 0, :BLOCK]) == [0.0] * BLOCK
    # The spike's block keeps its zeros and gets the spike back closely
    assert _values(decoded[0, 0, 1, :5]) == [0.0] * 5
    assert math.isclose(_values(decoded[0, 0, 1, 5:6])[0], -7.5, rel_tol=2**-8)


def test_round_trip_keeps_the_dtype_and_quarters_the_bytes() -> None:
    state = mx.random.normal((1, 32, 128, 128))
    encoded = encode(state)
    assert encoded.nbytes <= 0.27 * state.nbytes
    half = state.astype(mx.bfloat16)
    assert decode(encode(half)).dtype == mx.bfloat16


def test_relative_error_of_a_gaussian_state_is_small() -> None:
    mx.random.seed(1)
    state = mx.random.normal((1, 8, 64, 128))
    decoded = decode(encode(state))
    relative = float(
        (mx.linalg.norm(decoded - state) / mx.linalg.norm(state)).item()  # type: ignore[reportUnknownMemberType]
    )
    # A step is ~1/50 of a typical value here; uniform rounding error is step / sqrt(12)
    assert relative < 0.01


def test_only_recurrent_states_are_encoded() -> None:
    conv = mx.random.normal((1, 3, 2 * BLOCK))
    recurrent = mx.random.normal(STATE_SHAPE)
    context = mx.array([[3, 4, 5]], dtype=mx.int32)
    assert is_encodable(recurrent)
    assert not is_encodable(conv) and not is_encodable(context)
    assert not is_encodable(mx.random.normal((1, 2, 4, BLOCK + 1)))

    snapshot = ArraysCache(size=4)
    snapshot.cache = [conv, recurrent, context, None]
    encoded = encode_arrays_cache(snapshot)
    assert isinstance(encoded, EncodedArraysCache)
    assert isinstance(encoded.entries[1], Int8Array)
    assert encoded.nbytes < snapshot_nbytes(snapshot)

    restored = encoded.decode()
    conv_back, recurrent_back, context_back, empty = restored.cache
    assert conv_back is not None and context_back is not None and empty is None
    assert _values(conv_back) == _values(conv)
    assert context_back.dtype == mx.int32 and _values(context_back) == _values(context)
    assert recurrent_back is not None
    assert bool(mx.allclose(recurrent_back, recurrent, atol=0.05).item())

    # Nothing to encode: the snapshot itself
    plain = ArraysCache(size=1)
    plain.cache = [conv]
    assert encode_arrays_cache(plain) is plain


def snapshot_nbytes(cache: ArraysCache) -> int:
    return sum(int(entry.nbytes) for entry in cache.cache if entry is not None)


# ── The exact-mode switch and the prefix cache ─────────────────────────── #


def _kv_cache(length: int) -> KVCache:
    cache = KVCache()
    cache.update_and_fetch(mx.zeros((1, 1, length, 4)), mx.zeros((1, 1, length, 4)))
    return cache


def _recurrent_snapshot(token_count: int, kind: SnapshotKind) -> CacheSnapshot:
    state = ArraysCache(size=2)
    state.cache = [
        mx.full((1, 3, 2 * BLOCK), float(token_count)),
        mx.random.normal(STATE_SHAPE) * token_count,
    ]
    return CacheSnapshot(states=[state, None], token_count=token_count, kind=kind)


def _restore(prefix_cache: KVPrefixCache, prompt: mx.array) -> tuple[ArraysCache, int]:
    cache, remaining, index, _ = prefix_cache.get_kv_cache(
        cast(Model, cast(object, None)), prompt
    )
    assert index is not None
    restored = cache[0]
    assert isinstance(restored, ArraysCache)
    return restored, len(prompt) - len(remaining)


def _stored_entry(
    root_state: list[mx.array],
) -> tuple[KVPrefixCache, CacheSnapshot]:
    prefix_cache = KVPrefixCache(None)
    root = _recurrent_snapshot(1000, "root")
    root_entries = cast(ArraysCache, root.states[0]).cache
    root_state.extend(entry for entry in root_entries if entry is not None)
    prefix_cache.add_kv_cache(
        mx.arange(3000),
        [ArraysCache(size=2), _kv_cache(2998)],
        [root, _recurrent_snapshot(2998, "tail")],
    )
    return prefix_cache, root


@pytest.mark.usefixtures("exact_mode", "no_memory_pressure")
def test_exact_mode_stores_and_restores_states_bit_exact() -> None:
    original: list[mx.array] = []
    prefix_cache, root = _stored_entry(original)
    assert isinstance(root.states[0], ArraysCache)

    other = mx.concatenate([mx.arange(2000), mx.arange(5000, 5100)])
    restored, hit = _restore(prefix_cache, other)
    assert hit == 1000
    assert [_values(cast(mx.array, e)) for e in restored.cache] == [
        _values(e) for e in original
    ]


@pytest.mark.usefixtures("int8_mode", "no_memory_pressure")
def test_int8_mode_stores_encoded_states_and_decodes_them_on_restore() -> None:
    original: list[mx.array] = []
    prefix_cache, root = _stored_entry(original)
    assert isinstance(root.states[0], EncodedArraysCache)
    entry_bytes = prefix_cache._entry_bytes[0]  # pyright: ignore[reportPrivateUsage]

    other = mx.concatenate([mx.arange(2000), mx.arange(5000, 5100)])
    restored, hit = _restore(prefix_cache, other)
    assert hit == 1000
    conv, recurrent = restored.cache
    assert conv is not None and recurrent is not None
    # The conv state exact, the recurrent state within the codec's bound
    assert _values(conv) == _values(original[0])
    assert recurrent.dtype == mx.float32
    worst, peak = _block_errors(original[1], recurrent)
    assert bool(mx.all(worst <= ERROR_BOUND * peak / 127 + 1e-30).item())

    # A second restore decodes afresh: restoring does not consume the entry
    again, _ = _restore(prefix_cache, other)
    assert _values(cast(mx.array, again.cache[1])) == _values(recurrent)

    exact_bytes = sum(int(e.nbytes) for e in original) * 2 + _kv_cache(2998).nbytes
    assert entry_bytes < exact_bytes


def test_int8_entries_keep_three_times_the_snapshots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cache_module, "SNAPSHOT_INT8", False)
    exact = snapshot_limits()
    monkeypatch.setattr(cache_module, "SNAPSHOT_INT8", True)
    assert snapshot_limits() == (exact[0] * 3, exact[1] * 3)


# ── Where prefill keeps checkpoints ────────────────────────────────────── #


def _pipeline_prefill_positions(
    turn_at: int, total: int
) -> list[tuple[int, SnapshotKind]]:
    """Where a 2-rank pipeline prefill snapshots: at the start, at every chunk end
    (chunks of 2,048 that restart at the turn boundary), and after the tail and the last
    token."""
    positions: list[tuple[int, SnapshotKind]] = [(0, "chunk")]
    done = 0
    boundaries: list[tuple[int, SnapshotKind]] = [
        (turn_at, "turn"),
        (total - 1, "chunk"),
    ]
    for boundary, kind in boundaries:
        while done < boundary:
            done = min(done + 2048, boundary)
            positions.append((done, kind if done == boundary else "chunk"))
    positions.append((total + 1, "chunk"))
    return positions


def _pipeline_prefill_snapshots(turn_at: int, total: int) -> list[CacheSnapshot]:
    """The snapshots prefill holds at the end, settled as it appends them."""
    snapshots: list[CacheSnapshot] = []
    for position, kind in _pipeline_prefill_positions(turn_at, total):
        snapshots.append(CacheSnapshot(states=[], token_count=position, kind=kind))
        settle_prefill_snapshots(snapshots, tagged=True)
    return snapshots


def _with_tail(snapshots: list[CacheSnapshot]) -> list[CacheSnapshot]:
    """What prefill returns: the last token's snapshot dropped, the one before it the tail."""
    returned = snapshots[:-1]
    if returned[-1].kind == "chunk":
        returned[-1].kind = "tail"
    return returned


@pytest.mark.usefixtures("int8_mode")
def test_int8_prefill_keeps_chunk_ends_every_4096_tokens_and_the_branch_points() -> (
    None
):
    total = 40_000
    snapshots = _with_tail(_pipeline_prefill_snapshots(turn_at=30_001, total=total))
    positions = [s.token_count for s in snapshots]
    kinds = {s.token_count: s.kind for s in snapshots}
    assert kinds[30_001] == "turn" and kinds[total - 1] == "tail"
    chunk_ends = [p for p in positions if kinds[p] == "chunk" and p > 0]
    # No two kept snapshots closer than 4,096 tokens, except the tail and what it follows
    for before, after in zip(positions[:-2], positions[1:-1], strict=True):
        assert after - before >= 4096 or kinds[after] != "chunk"
    # Held while reading: at most the chunk ends the entry keeps
    _, keep_chunks = snapshot_limits()
    assert len(chunk_ends) <= keep_chunks
    kept = retain_snapshots(snapshots)
    assert [s.token_count for s in kept if s.kind == "chunk"] == chunk_ends


@pytest.mark.usefixtures("exact_mode")
def test_exact_prefill_holds_only_what_the_entry_keeps() -> None:
    total = 128 * 1024
    held = _with_tail(_pipeline_prefill_snapshots(turn_at=100_001, total=total))
    _, keep_chunks = snapshot_limits()
    # The start, the newest chunk ends, the turn and the tail: not a snapshot per chunk
    assert len(held) <= keep_chunks + 3

    # The entry keeps exactly what it kept when prefill held every snapshot
    every = _with_tail(
        [
            CacheSnapshot(states=[], token_count=position, kind=kind)
            for position, kind in _pipeline_prefill_positions(100_001, total)
        ]
    )
    assert [(s.token_count, s.kind) for s in retain_snapshots(held)] == [
        (s.token_count, s.kind) for s in retain_snapshots(every)
    ]
    # Chunk ends are 2,048 apart, as before
    chunk_ends = [s.token_count for s in held if s.kind == "chunk" and s.token_count]
    assert all(b - a == 2048 for a, b in zip(chunk_ends, chunk_ends[1:], strict=False))


@pytest.mark.usefixtures("exact_mode")
def test_exact_untagged_prefill_snapshots_are_all_kept() -> None:
    snapshots: list[CacheSnapshot] = []
    for position in range(0, 40_000, 2048):
        snapshots.append(CacheSnapshot(states=[], token_count=position))
        settle_prefill_snapshots(snapshots, tagged=False)
    assert [s.token_count for s in snapshots] == list(range(0, 40_000, 2048))


# ── Prefill and restore with a toy recurrent model ─────────────────────── #


class _ToyRecurrent(nn.Module):
    """A recurrent layer whose state is shaped like a GDN state, (1, heads, Dv, Dk):
    s_t = s_{t-1} / 2 + embed(x_t); and an attention layer's KV cache. Logits from the
    state."""

    def __init__(self) -> None:
        super().__init__()
        width = math.prod(STATE_SHAPE)
        self.embed = nn.Embedding(len(VOCAB), width)
        self.out = nn.Linear(width, len(VOCAB))
        self.layers = [nn.Identity(), nn.Identity()]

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
        embedded = self.embed(inputs)
        previous = cast(mx.array | None, recurrent[0])
        state = previous if previous is not None else mx.zeros(STATE_SHAPE)
        states: list[mx.array] = []
        for t in range(int(inputs.shape[1])):
            state = state / 2 + embedded[:, t].reshape(*STATE_SHAPE)
            states.append(state.reshape(1, -1))
        recurrent[0] = state
        hidden = mx.stack(states, axis=1)
        attention.update_and_fetch(hidden[:, None, :, :4], hidden[:, None, :, :4])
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


def _conversation(system: int, user: int, header: int = 3) -> list[int]:
    return [TURN] + [5] * system + [TURN] + [6] * user + [TURN] + [7] * header


def _prefill(
    model: _ToyRecurrent,
    tokenizer: TokenizerWrapper,
    tokens: mx.array,
    tagged: bool,
) -> tuple[KVCacheType, list[CacheSnapshot]]:
    cache: KVCacheType = model.make_cache()
    plan = plan_turn_checkpoints(tokenizer, tokens, 0, cache) if tagged else None
    _, _, snapshots = prefill(
        cast(Model, cast(object, model)),
        tokenizer,
        _greedy,
        tokens[:-1],
        cache,
        None,
        None,
        None,
        checkpoints=plan,
    )
    return cache, snapshots


def _state(cache: KVCacheType) -> mx.array:
    recurrent = cache[0]
    assert isinstance(recurrent, ArraysCache)
    value = cast(object, recurrent[0])
    assert isinstance(value, mx.array)
    return value


@pytest.mark.usefixtures("no_memory_pressure")
def test_int8_prefill_leaves_an_exact_cache_and_restores_close_to_exact(
    tokenizer: TokenizerWrapper, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _ToyRecurrent()
    tokens = mx.array(_conversation(system=600, user=40, header=4))
    last_turn = 642

    monkeypatch.setattr(cache_module, "SNAPSHOT_INT8", False)
    exact_cache, exact_snapshots = _prefill(model, tokenizer, tokens, tagged=True)
    exact_turn = next(s for s in exact_snapshots if s.token_count == last_turn)
    exact_state = _state(cast(KVCacheType, exact_turn.states))

    monkeypatch.setattr(cache_module, "SNAPSHOT_INT8", True)
    cache, snapshots = _prefill(model, tokenizer, tokens, tagged=True)
    # The cache decoding continues from is the exact one
    assert _values(_state(cache)) == _values(_state(exact_cache))
    assert [(s.token_count, s.kind) for s in snapshots] == [
        (s.token_count, s.kind) for s in exact_snapshots
    ]

    prefix_cache = KVPrefixCache(None)
    prefix_cache.add_kv_cache(tokens, cache, snapshots)
    stored = prefix_cache._snapshots[0]  # pyright: ignore[reportPrivateUsage]
    assert stored is not None
    assert all(isinstance(s.states[0], EncodedArraysCache) for s in stored)

    # A next turn that rewrote this one resumes at the turn boundary, decoded
    second = mx.array(
        _conversation(system=600, user=40)[:last_turn] + [TURN] + [8] * 30 + [TURN]
    )
    restored, remaining, index, _ = prefix_cache.get_kv_cache(
        cast(Model, cast(object, model)), second
    )
    assert index == 0 and len(second) - len(remaining) == last_turn
    worst, peak = _block_errors(exact_state, _state(restored))
    assert bool(mx.all(worst <= ERROR_BOUND * peak / 127 + 1e-30).item())


# ── The reply probe ─────────────────────────────────────────────────────── #


@pytest.mark.usefixtures("no_memory_pressure")
def test_the_reply_probe_counts_the_reply_tokens_a_next_prompt_repeats() -> None:
    prefix_cache = KVPrefixCache(None)
    prompt = mx.arange(3000)
    prefix_cache.add_kv_cache(prompt, [_kv_cache(2998)])
    assert prefix_cache.reply_probe(0, prompt, 3000) is None

    reply = [7000 + i for i in range(50)]
    prefix_cache.note_reply(prompt, reply)
    # Not the stored array: nothing noted
    prefix_cache.note_reply(mx.arange(3000), [1, 2, 3])

    # The next turn repeats 40 reply tokens, then its re-rendered tool call differs
    next_turn = mx.concatenate(
        [prompt, mx.array(reply[:40]), mx.array([1, 2, 3]), mx.arange(9000, 9100)]
    )
    assert prefix_cache.reply_probe(0, next_turn, 3000) == 40
    # Diverged two tokens short of the prompt's end (the reasoning stripped)
    assert prefix_cache.reply_probe(0, next_turn, 2998) == 0

    # A new prompt for the entry forgets the reply
    prefix_cache.update_kv_cache(
        0, next_turn, [_kv_cache(3141)], None, restore_pos=2998
    )
    assert prefix_cache.reply_probe(0, next_turn, 3143) is None


@pytest.mark.usefixtures("no_memory_pressure")
def test_the_reply_probe_switched_off_records_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cache_module, "REPLY_PROBE", False)
    prefix_cache = KVPrefixCache(None)
    prompt = mx.arange(3000)
    prefix_cache.add_kv_cache(prompt, [_kv_cache(2998)])

    reply = [7000 + i for i in range(50)]
    prefix_cache.note_reply(prompt, reply)

    next_turn = mx.concatenate([prompt, mx.array(reply)])
    assert prefix_cache.reply_probe(0, next_turn, 3000) is None
