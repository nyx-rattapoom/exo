"""Memory-aware prefill chunk sizing on MLX (EXO_PREFILL_ADAPTIVE_CHUNKS): the meter that
measures a prefill's chunks, a rank's proposal, and prefill() reading a prompt in the
agreed chunks once it has measured one (prefill_chunks has the planning tests)."""

from collections.abc import Iterator
from dataclasses import dataclass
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
from exo.shared.types.common import ModelId
from exo.shared.types.memory import Memory
from exo.shared.types.text_generation import TextGenerationTaskParams
from exo.worker.engines.mlx.generator.generate import prefill
from exo.worker.engines.mlx.memory_peak import get_peak_memory, reset_peak_memory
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


@dataclass
class _MemoryCounters:
    active: int = 10_000_000_000
    peak: int = 10_000_000_000

    def reset(self) -> None:
        self.peak = self.active


@pytest.fixture
def memory_counters(monkeypatch: pytest.MonkeyPatch) -> Iterator[_MemoryCounters]:
    counters = _MemoryCounters()
    monkeypatch.setattr(mx, "get_active_memory", lambda: counters.active)
    monkeypatch.setattr(mx, "get_peak_memory", lambda: counters.peak)
    monkeypatch.setattr(mx, "reset_peak_memory", counters.reset)
    reset_peak_memory()
    try:
        yield counters
    finally:
        reset_peak_memory()


@pytest.mark.parametrize(
    ("before_prefill", "decode_peak", "expected_peak"),
    [
        (10_000_000_000, 17_000_000_000, 20_000_000_000),
        (22_000_000_000, 17_000_000_000, 22_000_000_000),
        (10_000_000_000, 23_000_000_000, 23_000_000_000),
    ],
)
def test_chunk_resets_preserve_the_reporting_intervals_peak(
    memory_counters: _MemoryCounters,
    before_prefill: int,
    decode_peak: int,
    expected_peak: int,
) -> None:
    memory_counters.peak = before_prefill
    meter = PrefillChunkMeter()
    memory_counters.peak = 20_000_000_000
    meter.chunk_read(2048)
    memory_counters.peak = 18_000_000_000
    meter.chunk_read(4096)
    memory_counters.peak = decode_peak
    assert get_peak_memory() == expected_peak
    assert [sample.transient_bytes for sample in meter.samples] == [
        10_000_000_000,
        8_000_000_000,
    ]
    PrefillChunkMeter()
    assert get_peak_memory() == expected_peak
    reset_peak_memory()
    memory_counters.peak = 12_000_000_000
    assert get_peak_memory() == 12_000_000_000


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
@pytest.mark.parametrize("override", ["1024", "16384"])
def test_a_rank_proposes_only_with_sizing_on_and_a_cost(
    monkeypatch: pytest.MonkeyPatch, override: str
) -> None:
    monkeypatch.setattr(
        utils_mlx_module.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=Memory.from_gb(64).in_bytes),
    )
    monkeypatch.setenv("EXO_PREFILL_ADAPTIVE_CHUNKS", "1")
    monkeypatch.setenv("EXO_PREFILL_MAX_CHUNK_TOKENS", override)
    on = ChunkSizing.from_environment()
    off = ChunkSizing(enabled=False)
    assert propose_prefill_chunk(off, TINY_COST, 2048, 64 * 1024) == NO_PROPOSAL
    assert propose_prefill_chunk(on, None, 2048, 64 * 1024) == NO_PROPOSAL
    assert propose_prefill_chunk(on, TINY_COST, 2048, 64 * 1024) == 8192
    # A huge transient: the fixed size
    huge = ChunkCost(
        transient_bytes_per_token=Memory.from_gb(1).in_bytes, retained_bytes_per_token=0
    )
    assert propose_prefill_chunk(on, huge, 2048, 64 * 1024) == 2048


@pytest.mark.parametrize("prefill_target", [None, "0", "60", "18"])
@pytest.mark.parametrize(("runner_gb", "expected_chunk"), [(20, 2048), (40, 8192)])
def test_proposals_respect_the_current_runner_limit(
    monkeypatch: pytest.MonkeyPatch,
    prefill_target: str | None,
    runner_gb: int,
    expected_chunk: int,
) -> None:
    runner_limit = Memory.from_gb(runner_gb).in_bytes
    current_limit = runner_limit

    def set_memory_limit(limit: int) -> int:
        nonlocal current_limit
        previous = current_limit
        current_limit = limit
        return previous

    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(
        mx,
        "device_info",
        lambda: {"max_recommended_working_set_size": Memory.from_gb(83).in_bytes},
    )
    monkeypatch.setattr(mx, "set_memory_limit", set_memory_limit)
    monkeypatch.setattr(mx, "get_active_memory", lambda: Memory.from_gb(16).in_bytes)
    monkeypatch.setattr(mx, "get_cache_memory", lambda: 0)
    monkeypatch.setattr(
        utils_mlx_module.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=Memory.from_gb(100).in_bytes),
    )
    if prefill_target is None:
        monkeypatch.delenv("EXO_MLX_PREFILL_MEMORY_LIMIT_GB", raising=False)
    else:
        monkeypatch.setenv("EXO_MLX_PREFILL_MEMORY_LIMIT_GB", prefill_target)
    cost = ChunkCost(
        transient_bytes_per_token=Memory.from_gb(3).in_bytes / 2048,
        retained_bytes_per_token=0,
    )
    expected = 2048 if prefill_target == "18" else expected_chunk
    assert (
        propose_prefill_chunk(ChunkSizing(enabled=True), cost, 2048, 65536) == expected
    )
    assert current_limit == runner_limit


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
    # Then the biggest chunk the prompt allows (2,048 / 8 = 256)
    sized_calls, sized_keys = _prefill(model, tokenizer, tokens)
    assert max(sized_calls) == 256
    assert sum(sized_calls) == sum(fixed_calls)

    assert mx.array_equal(first_keys, fixed_keys).item()
    assert mx.array_equal(sized_keys, fixed_keys).item()


class _MemoryToy(_Toy):
    def __init__(self, counters: _MemoryCounters, decode_peak: int) -> None:
        super().__init__()
        self.counters = counters
        self.decode_peak = decode_peak

    def __call__(
        self,
        inputs: mx.array,
        cache: KVCacheType | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        peak = 20_000_000_000 if inputs.shape[1] > 2 else self.decode_peak
        self.counters.peak = max(self.counters.peak, peak)
        return super().__call__(inputs, cache, input_embeddings)


@needs_metal
@pytest.mark.parametrize("adaptive", ["0", "1"])
@pytest.mark.parametrize("decode_peak", [17_000_000_000, 23_000_000_000])
def test_generation_reports_the_larger_of_prefill_and_decode_peaks(
    tokenizer: TokenizerWrapper,
    monkeypatch: pytest.MonkeyPatch,
    memory_counters: _MemoryCounters,
    adaptive: str,
    decode_peak: int,
) -> None:
    monkeypatch.setenv("EXO_PREFILL_ADAPTIVE_CHUNKS", adaptive)
    monkeypatch.setattr(generate_module, "PREFILL_STEP_SIZE", 64)
    monkeypatch.setattr(generate_module, "_chunk_costs", ChunkCostTracker())
    model = _MemoryToy(memory_counters, decode_peak)
    task = TextGenerationTaskParams(
        model=ModelId("test/toy"), input=[], max_output_tokens=1, temperature=0.0
    )
    responses = list(
        generate_module.mlx_generate(
            cast(Model, cast(object, model)),
            tokenizer,
            task,
            " ".join(["w1"] * 256),
            None,
            None,
        )
    )
    stats = responses[-1].stats
    assert stats is not None
    expected_gb = 20.0 if decode_peak == 17_000_000_000 else 23.0
    assert stats.peak_memory_usage == Memory.from_gb(expected_gb)
