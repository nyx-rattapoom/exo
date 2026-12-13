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
    preallocate_kv_cache,
    restore_kv_cache_steps,
)
from exo.worker.engines.mlx.generator.generate import prefill
from exo.worker.engines.mlx.kv_preallocation import (
    preallocation_target,
    rounded_up_to_granularity,
)
from exo.worker.engines.mlx.prefill_chunks import (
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
    output_tokens: int,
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
        output_tokens=output_tokens,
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
def test_prefill_preallocates_the_prompt_and_output_once_it_has_a_cost(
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
    output_tokens = 128
    target = preallocation_target(len(tokens), output_tokens)

    # Off by default
    monkeypatch.delenv("EXO_PREFILL_KV_PREALLOC", raising=False)
    _seed_a_cost()
    fixed_keys, fixed_offset = _prefill(model, tokenizer, tokens, output_tokens)
    assert fixed_keys.shape[2] < target

    monkeypatch.setenv("EXO_PREFILL_KV_PREALLOC", "1")
    _seed_a_cost()
    preallocated_keys, offset = _prefill(model, tokenizer, tokens, output_tokens)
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

    keys, _ = _prefill(model, tokenizer, tokens, 128)
    assert keys.shape[2] < preallocation_target(len(tokens), 128)
