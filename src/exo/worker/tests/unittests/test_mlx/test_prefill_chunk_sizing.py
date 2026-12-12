"""Memory-aware prefill chunk sizing on MLX (EXO_PREFILL_ADAPTIVE_CHUNKS): the meter that
measures a prefill's chunks, a rank's proposal, and prefill() reading a prompt in the
agreed chunks once it has measured one (prefill_chunks has the planning tests)."""

from types import SimpleNamespace
from typing import cast

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_lm.models.cache import KVCache
from mlx_lm.tokenizer_utils import TokenizerWrapper
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

import exo.worker.engines.mlx.generator.generate as generate_module
import exo.worker.engines.mlx.prefill_chunks as prefill_chunks_module
import exo.worker.engines.mlx.utils_mlx as utils_mlx_module
from exo.shared.types.memory import Memory
from exo.worker.engines.mlx.generator.generate import prefill
from exo.worker.engines.mlx.prefill_chunks import (
    NO_PROPOSAL,
    ChunkCost,
    ChunkCostTracker,
    ChunkSizing,
)
from exo.worker.engines.mlx.types import KVCacheType, Model
from exo.worker.engines.mlx.utils_mlx import (
    PrefillChunkMeter,
    agree_prefill_chunk,
    propose_prefill_chunk,
)

needs_metal = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")

MIB = 1024**2
VOCAB = ["<unk>"] + [f"w{i}" for i in range(31)]


@needs_metal
def test_the_meter_measures_each_chunk() -> None:
    meter = PrefillChunkMeter()
    kept = mx.zeros((4 * MIB // 4,), dtype=mx.float32)
    mx.eval(kept)
    scratch = mx.ones((64 * MIB // 4,), dtype=mx.float32)
    mx.eval(scratch)
    del scratch
    # Metal releases a buffer once the command buffer that used it has completed
    mx.synchronize()
    meter.chunk_read(256)
    # The same position again (a hand-over between readers) is not a chunk
    meter.chunk_read(256)
    meter.chunk_read(512)

    assert [sample.tokens for sample in meter.samples] == [256, 256]
    first, second = meter.samples
    # The peak held both arrays; only the kept one stays
    assert first.transient_bytes >= 68 * MIB
    assert 4 * MIB <= first.retained_bytes < 64 * MIB
    # The second chunk allocated nothing: its peak is the memory it started with
    assert second.transient_bytes < MIB
    assert abs(second.retained_bytes) < MIB
    del kept


TINY_COST = ChunkCost(transient_bytes_per_token=1, retained_bytes_per_token=0)


@needs_metal
def test_a_rank_proposes_only_with_sizing_on_and_a_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        utils_mlx_module.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=Memory.from_gb(64).in_bytes),
    )
    on = ChunkSizing(enabled=True, cap=8192)
    off = ChunkSizing(enabled=False, cap=8192)
    assert propose_prefill_chunk(off, TINY_COST, 2048, 64 * 1024) == NO_PROPOSAL
    assert propose_prefill_chunk(on, None, 2048, 64 * 1024) == NO_PROPOSAL
    assert propose_prefill_chunk(on, TINY_COST, 2048, 64 * 1024) == 8192
    # A huge transient: the fixed size
    huge = ChunkCost(
        transient_bytes_per_token=Memory.from_gb(1).in_bytes, retained_bytes_per_token=0
    )
    assert propose_prefill_chunk(on, huge, 2048, 64 * 1024) == 2048


def test_a_single_rank_agrees_with_itself() -> None:
    assert agree_prefill_chunk(6144, 2048, None) == 6144
    assert agree_prefill_chunk(NO_PROPOSAL, 2048, None) == 2048


# ── prefill() with a toy model ─────────────────────────────────────────── #


class _Toy(nn.Module):
    """An attention layer's KV cache holding each token's embedding; logits from the
    embeddings. Records the width of every forward."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(len(VOCAB), 8)
        self.out = nn.Linear(8, len(VOCAB))
        self.layers = [nn.Identity()]
        self.calls: list[int] = []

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
        self.calls.append(int(inputs.shape[1]))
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
    model: _Toy, tokenizer: TokenizerWrapper, tokens: mx.array
) -> tuple[list[int], mx.array]:
    model.calls.clear()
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
    keys = cache[0].state[0]
    assert keys is not None
    mx.eval(keys)
    return list(model.calls), keys


@needs_metal
def test_prefill_reads_in_the_agreed_chunks_once_it_has_measured_one(
    tokenizer: TokenizerWrapper, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(generate_module, "PREFILL_STEP_SIZE", 64)
    monkeypatch.setattr(generate_module, "_chunk_costs", ChunkCostTracker())
    monkeypatch.setattr(prefill_chunks_module, "CHUNK_GRANULARITY", 32)
    monkeypatch.setattr(
        utils_mlx_module.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=Memory.from_gb(64).in_bytes),
    )
    monkeypatch.setenv("EXO_PREFILL_MAX_CHUNK_TOKENS", "256")
    model = _Toy()
    mx.eval(model.parameters())
    tokens = mx.array([(i * 7) % (len(VOCAB) - 1) + 1 for i in range(2048)])

    monkeypatch.delenv("EXO_PREFILL_ADAPTIVE_CHUNKS", raising=False)
    fixed_calls, fixed_keys = _prefill(model, tokenizer, tokens)
    assert max(fixed_calls) == 64
    # Off, nothing is measured
    assert generate_module._chunk_costs.cost is None  # pyright: ignore[reportPrivateUsage]

    monkeypatch.setenv("EXO_PREFILL_ADAPTIVE_CHUNKS", "1")
    # Nothing measured yet: the fixed size, measured
    first_calls, first_keys = _prefill(model, tokenizer, tokens)
    assert first_calls == fixed_calls
    assert generate_module._chunk_costs.cost is not None  # pyright: ignore[reportPrivateUsage]
    # Then the biggest chunk the cap and the prompt allow (2,048 / 8 = 256)
    sized_calls, sized_keys = _prefill(model, tokenizer, tokens)
    assert max(sized_calls) == 256
    assert sum(sized_calls) == sum(fixed_calls)

    assert mx.array_equal(first_keys, fixed_keys).item()
    assert mx.array_equal(sized_keys, fixed_keys).item()
