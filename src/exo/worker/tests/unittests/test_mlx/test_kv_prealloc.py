"""Whole-prompt KV preallocation on MLX (EXO_PREFILL_KV_PREALLOC): sizing a cache's
growth step so prefill allocates once, restoring it after, and the prefix cache keeping
only the tokens an entry has (kv_preallocation has the planning tests)."""

from types import SimpleNamespace
from typing import cast

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
from mlx_lm.tokenizer_utils import TokenizerWrapper
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

import exo.worker.engines.mlx.cache as cache_module
import exo.worker.engines.mlx.generator.generate as generate_module
import exo.worker.engines.mlx.utils_mlx as utils_mlx_module
from exo.shared.types.memory import Memory
from exo.worker.engines.mlx.cache import (
    KVPrefixCache,
    preallocate_kv_cache,
    restore_kv_cache_steps,
)
from exo.worker.engines.mlx.generator.generate import prefill
from exo.worker.engines.mlx.kv_preallocation import (
    preallocation_target,
    rounded_up_to_granularity,
)
from exo.worker.engines.mlx.models.qwen4.qwen4_exp import QSAKVCache
from exo.worker.engines.mlx.prefill_chunks import (
    ChunkCost,
    ChunkCostTracker,
    ChunkSample,
)
from exo.worker.engines.mlx.types import KVCacheType, Model

needs_metal = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")

VOCAB = ["<unk>"] + [f"w{i}" for i in range(31)]


def _evaluate(cache: list[KVCache]) -> None:
    mx.eval([entry.state for entry in cache])  # pyright: ignore[reportArgumentType]


@needs_metal
def test_preallocation_allocates_once_and_later_chunks_write_in_place() -> None:
    cache = [KVCache()]
    target = 4096
    saved = preallocate_kv_cache(cast(KVCacheType, cache), target)
    assert len(saved) == 1

    keys = mx.zeros((1, 2, 512, 8))
    values = mx.zeros((1, 2, 512, 8))
    cache[0].update_and_fetch(keys, values)
    _evaluate(cache)
    allocated = cache[0].keys
    assert allocated is not None
    assert allocated.shape[2] == target

    for _ in range(3):
        cache[0].update_and_fetch(keys, values)
        _evaluate(cache)
    # No growth: the same arrays every chunk wrote into
    assert cache[0].keys is allocated
    assert cache[0].offset == 4 * 512

    restore_kv_cache_steps(saved)
    assert cache[0].step == 256


@needs_metal
def test_preallocation_sizes_only_what_is_left_of_the_target() -> None:
    cache = [KVCache()]
    cache[0].update_and_fetch(mx.zeros((1, 1, 1024, 8)), mx.zeros((1, 1, 1024, 8)))
    _evaluate(cache)
    saved = preallocate_kv_cache(cast(KVCacheType, cache), 4096)
    assert cache[0].step == rounded_up_to_granularity(4096 - 1024)
    restore_kv_cache_steps(saved)

    # Already holding the target: nothing to change
    assert preallocate_kv_cache(cast(KVCacheType, cache), 512) == []


@needs_metal
def test_preallocation_reaches_through_a_cache_list() -> None:
    inner = KVCache()
    cache = [CacheList(inner, ArraysCache(2))]
    saved = preallocate_kv_cache(cast(KVCacheType, cache), 2048)
    assert [entry for entry, _ in saved] == [inner]
    restore_kv_cache_steps(saved)
    assert inner.step == 256


@needs_metal
@pytest.mark.parametrize("qwen", [False, True])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize(("offset", "capacity"), [(4096, 12288), (8000, 12352)])
def test_restored_prefix_grows_to_the_target_on_the_first_chunk(
    qwen: bool, nested: bool, offset: int, capacity: int
) -> None:
    entry = QSAKVCache() if qwen else KVCache()
    keys = mx.ones((1, 1, 8192, 8))
    if isinstance(entry, QSAKVCache):
        mx.eval(entry.update_index(keys[:, 0]))
    entry.update_and_fetch(keys, keys)
    _evaluate([entry])
    entry.trim(8192 - offset)
    cache = cast(KVCacheType, [CacheList(entry) if nested else entry])
    saved = preallocate_kv_cache(cache, 12288)
    chunk = mx.ones((1, 1, 2048, 8))
    if isinstance(entry, QSAKVCache):
        mx.eval(entry.update_index(chunk[:, 0]))
    entry.update_and_fetch(chunk, chunk)
    _evaluate([entry])
    allocated = entry.keys
    assert allocated is not None and allocated.shape[2] == capacity
    while entry.offset + 2048 <= 12288:
        if isinstance(entry, QSAKVCache):
            mx.eval(entry.update_index(chunk[:, 0]))
        entry.update_and_fetch(chunk, chunk)
        _evaluate([entry])
        assert entry.keys is allocated
    if isinstance(entry, QSAKVCache):
        assert entry.index_keys is not None
        assert entry.index_keys.shape[1] == capacity
    restore_kv_cache_steps(saved)
    assert entry.step == 256


@needs_metal
@pytest.mark.parametrize("heads", [1, 2])
@pytest.mark.parametrize("qwen", [False, True])
@pytest.mark.parametrize("update", [False, True])
def test_stored_prefix_releases_the_reservation(
    heads: int, qwen: bool, update: bool
) -> None:
    prefix_cache = KVPrefixCache(None)

    def store() -> None:
        entry = QSAKVCache() if qwen else KVCache()
        cache = cast(KVCacheType, [CacheList(entry)])
        saved = preallocate_kv_cache(cache, 65536)
        keys = mx.ones((1, heads, 1024, 8))
        if isinstance(entry, QSAKVCache):
            mx.eval(entry.update_index(keys[:, 0]))
            entry.pooled_from = entry.index_keys
        entry.update_and_fetch(keys, keys)
        _evaluate([entry])
        restore_kv_cache_steps(saved)
        tokens = mx.zeros((1024,), dtype=mx.int32)
        if update:
            prefix_cache.add_kv_cache(mx.array([0]), cast(KVCacheType, [KVCache()]))
            prefix_cache.update_kv_cache(0, tokens, cache, None, restore_pos=0)
        else:
            prefix_cache.add_kv_cache(tokens, cache)

    mx.synchronize()
    before = mx.get_active_memory()
    store()
    mx.synchronize()
    assert mx.get_active_memory() - before < 1024**2
    container = prefix_cache.caches[0][0]
    assert isinstance(container, CacheList)
    inners = cast(list[object], getattr(container, "caches"))
    stored = cast(KVCache, inners[0])
    assert stored.keys is not None and stored.keys.shape[2] == 1024
    assert mx.all(stored.keys == 1).item()
    if isinstance(stored, QSAKVCache):
        assert stored.index_keys is not None and stored.index_keys.shape[1] == 1024
        assert stored.pooled_from is stored.index_keys
        assert mx.all(stored.index_keys == 1).item()


@needs_metal
@pytest.mark.parametrize("as_list", [False, True])
def test_compaction_detaches_every_quantized_component(as_list: bool) -> None:
    def compact() -> tuple[mx.array, ...]:
        arrays = tuple(
            mx.ones((1, 1, 65536, 8), dtype=dtype)
            for dtype in (mx.uint32, mx.float16, mx.float16)
        )
        mx.eval(arrays)
        return cast(
            tuple[mx.array, ...],
            cache_module._cut(  # pyright: ignore[reportPrivateUsage]
                list(arrays) if as_list else arrays, 1024, detach=True
            ),
        )

    mx.synchronize()
    before = mx.get_active_memory()
    stored = compact()
    mx.synchronize()
    assert mx.get_active_memory() - before < 1024**2
    assert len(stored) == 3
    for array in stored:
        assert array.shape == (1, 1, 1024, 8)
        assert mx.all(array == 1).item()


@needs_metal
def test_the_prefix_cache_keeps_only_the_tokens_an_entry_has() -> None:
    cache = [KVCache()]
    target = 4096
    saved = preallocate_kv_cache(cast(KVCacheType, cache), target)
    cache[0].update_and_fetch(mx.zeros((1, 2, 1024, 8)), mx.zeros((1, 2, 1024, 8)))
    _evaluate(cache)
    restore_kv_cache_steps(saved)
    active_keys = cache[0].keys
    assert active_keys is not None and active_keys.shape[2] == target

    stored = cache_module._stored_cache(  # pyright: ignore[reportPrivateUsage]
        cast(KVCacheType, cache)
    )
    stored_keys = cast(KVCache, stored[0]).keys
    assert stored_keys is not None
    assert stored_keys.shape[2] == cache[0].offset
    # The active cache keeps its room for the output
    assert cache[0].keys is active_keys
    # Same tokens
    assert mx.array_equal(stored_keys, active_keys[..., : cache[0].offset, :]).item()


# ── prefill() with a toy model ─────────────────────────────────────────── #


class _Toy(nn.Module):
    """An attention layer's KV cache holding each token's embedding; logits from the
    embeddings."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(len(VOCAB), 8)
        self.out = nn.Linear(8, len(VOCAB))
        self.layers = [nn.Identity()]
        self.capacities: list[int] = []

    def make_cache(self) -> list[KVCache]:
        return [KVCache()]

    def __call__(
        self,
        inputs: mx.array,
        cache: KVCacheType | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        assert cache is not None
        attention = cache[0]
        assert isinstance(attention, KVCache)
        hidden = self.embed(inputs)
        attention.update_and_fetch(hidden[:, None], hidden[:, None])
        assert attention.keys is not None
        self.capacities.append(attention.keys.shape[2])
        return self.out(hidden)


@pytest.fixture
def tokenizer() -> TokenizerWrapper:
    backend = Tokenizer(
        WordLevel({t: i for i, t in enumerate(VOCAB)}, unk_token="<unk>")
    )
    backend.pre_tokenizer = WhitespaceSplit()
    return TokenizerWrapper(
        PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>")
    )


def _prefill(
    model: _Toy,
    tokenizer: TokenizerWrapper,
    tokens: mx.array,
) -> tuple[mx.array, int]:
    cache = model.make_cache()
    prefill(
        cast(Model, cast(object, model)),
        tokenizer,
        lambda logits: mx.argmax(logits, axis=-1),
        tokens,
        cast(KVCacheType, cache),
        None,
        None,
        None,
    )
    keys = cache[0].keys
    assert keys is not None
    mx.eval(keys)
    return keys, cache[0].offset


def _seed_a_cost() -> None:
    # 64 bytes kept and 32 bytes transient per token: a 64-token chunk
    tracker = ChunkCostTracker()
    tracker.record(
        [ChunkSample(tokens=64, transient_bytes=64 * 32, retained_bytes=64 * 64)],
        64,
    )
    generate_module._chunk_costs = tracker  # pyright: ignore[reportPrivateUsage]


@needs_metal
def test_prefill_preallocates_the_prompt_once_it_has_a_cost(
    tokenizer: TokenizerWrapper, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(generate_module, "PREFILL_STEP_SIZE", 64)
    monkeypatch.setattr(
        utils_mlx_module.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=Memory.from_gb(64).in_bytes),
    )
    model = _Toy()
    mx.eval(model.parameters())
    tokens = mx.array([(i * 7) % (len(VOCAB) - 1) + 1 for i in range(512)])
    target = preallocation_target(len(tokens))

    # Off by default
    monkeypatch.delenv("EXO_PREFILL_KV_PREALLOC", raising=False)
    _seed_a_cost()
    fixed_keys, fixed_offset = _prefill(model, tokenizer, tokens)
    assert model.capacities[0] == 256

    monkeypatch.setenv("EXO_PREFILL_KV_PREALLOC", "1")
    _seed_a_cost()
    model.capacities.clear()
    preallocated_keys, offset = _prefill(model, tokenizer, tokens)
    assert model.capacities[0] == 768
    assert generate_module._chunk_costs.cost == ChunkCost(  # pyright: ignore[reportPrivateUsage]
        transient_bytes_per_token=32, retained_bytes_per_token=64
    )
    assert preallocated_keys.shape[2] == rounded_up_to_granularity(target)
    assert offset == fixed_offset
    assert mx.array_equal(
        preallocated_keys[..., :offset, :], fixed_keys[..., :offset, :]
    ).item()


@needs_metal
def test_prefill_falls_back_when_the_preallocation_would_not_fit(
    tokenizer: TokenizerWrapper, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(generate_module, "PREFILL_STEP_SIZE", 64)
    monkeypatch.setenv("EXO_PREFILL_KV_PREALLOC", "1")
    monkeypatch.setattr(
        generate_module,
        "prefill_room",
        lambda: Memory.from_bytes(1024),
    )
    _seed_a_cost()
    model = _Toy()
    mx.eval(model.parameters())
    tokens = mx.array([(i * 7) % (len(VOCAB) - 1) + 1 for i in range(512)])

    _prefill(model, tokenizer, tokens)
    assert model.capacities[0] == 256


@needs_metal
def test_prefill_budgets_the_entire_buffer_on_a_prefix_hit(
    tokenizer: TokenizerWrapper, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(generate_module, "PREFILL_STEP_SIZE", 64)
    monkeypatch.setenv("EXO_PREFILL_KV_PREALLOC", "1")
    monkeypatch.setattr(generate_module, "prefill_room", lambda: Memory.from_gb(4))
    tracker = ChunkCostTracker()
    tracker.record(
        [
            ChunkSample(
                tokens=64,
                transient_bytes=Memory.from_gb(0.8).in_bytes,
                retained_bytes=Memory.from_gb(0.125).in_bytes,
            )
        ],
        64,
    )
    monkeypatch.setattr(generate_module, "_chunk_costs", tracker)
    model = _Toy()
    cache = model.make_cache()
    mx.eval(model(mx.ones((1, 1024), dtype=mx.int32), cast(KVCacheType, cache)))
    prefix_cache = KVPrefixCache(None)
    prefix_cache.add_kv_cache(mx.ones((1024,), dtype=mx.int32), cast(KVCacheType, cache))
    restored, remaining, index, _ = prefix_cache.get_kv_cache(
        cast(Model, cast(object, model)), mx.array([1] * 1024 + [2] * 257)
    )
    assert index == 0 and len(remaining) == 257
    model.capacities.clear()
    prefill(
        cast(Model, cast(object, model)),
        tokenizer,
        lambda logits: mx.argmax(logits, axis=-1),
        remaining[:-1],
        restored,
        None,
        None,
        None,
    )
    entry = cast(KVCache, restored[0])
    assert entry.keys is not None
    assert model.capacities[0] == 1280
