"""Memory-aware prefill chunk sizing (prefill_chunks): what a rank proposes from its
measured chunk cost and memory room, and what the ranks agree on."""

import pytest

from exo.shared.types.memory import Memory
from exo.worker.engines.mlx.prefill_chunks import (
    CHUNK_GRANULARITY,
    DEFAULT_MAX_CHUNK_TOKENS,
    MIN_CHUNKS_PER_PROMPT,
    NO_PROPOSAL,
    SYSTEM_MEMORY_RESERVE,
    TRANSIENT_SAFETY_FACTOR,
    ChunkCost,
    ChunkCostTracker,
    ChunkSample,
    ChunkSizing,
    adaptive_chunks_enabled,
    agreed_chunk,
    chunk_cost,
    largest_safe_chunk,
    max_chunk_tokens,
    memory_room,
)

FIXED = 2048
CAP = 8192
KIB = 1024
# 1 MiB of transient per token: a 2,048-token chunk takes 2 GiB above what MLX holds
COST = ChunkCost(transient_bytes_per_token=1024 * KIB, retained_bytes_per_token=0)


def _propose(
    room: Memory,
    prompt_tokens: int = 128 * 1024,
    cost: ChunkCost | None = COST,
    cap: int = CAP,
) -> int:
    return largest_safe_chunk(
        fixed=FIXED, cap=cap, prompt_tokens=prompt_tokens, room=room, cost=cost
    )


@pytest.mark.parametrize(
    ("value", "enabled"),
    [(None, False), ("", False), ("0", False), ("true", False), ("1", True)],
)
def test_sizing_is_opt_in(value: str | None, enabled: bool) -> None:
    assert adaptive_chunks_enabled(value) is enabled


@pytest.mark.parametrize(
    ("value", "cap"),
    [
        (None, DEFAULT_MAX_CHUNK_TOKENS),
        ("", DEFAULT_MAX_CHUNK_TOKENS),
        ("x", DEFAULT_MAX_CHUNK_TOKENS),
        ("0", DEFAULT_MAX_CHUNK_TOKENS),
        ("-4096", DEFAULT_MAX_CHUNK_TOKENS),
        ("16384", 16384),
    ],
)
def test_max_chunk_tokens(value: str | None, cap: int) -> None:
    assert max_chunk_tokens(value) == cap


def test_sizing_reads_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EXO_PREFILL_ADAPTIVE_CHUNKS", raising=False)
    monkeypatch.delenv("EXO_PREFILL_MAX_CHUNK_TOKENS", raising=False)
    assert ChunkSizing.from_environment() == ChunkSizing(
        enabled=False, cap=DEFAULT_MAX_CHUNK_TOKENS
    )
    monkeypatch.setenv("EXO_PREFILL_ADAPTIVE_CHUNKS", "1")
    monkeypatch.setenv("EXO_PREFILL_MAX_CHUNK_TOKENS", "6144")
    assert ChunkSizing.from_environment() == ChunkSizing(enabled=True, cap=6144)


def test_nothing_measured_proposes_nothing() -> None:
    assert _propose(Memory.from_gb(100), cost=None) == NO_PROPOSAL
    assert (
        _propose(
            Memory.from_gb(100),
            cost=ChunkCost(transient_bytes_per_token=0, retained_bytes_per_token=0),
        )
        == NO_PROPOSAL
    )


def test_the_chunk_fits_the_room_with_the_safety_factor() -> None:
    # 5 GiB of room at 1 MiB a token and a factor of 1.25: 4,096 tokens
    room = Memory.from_gb(5)
    tokens = int(
        room.in_bytes / (COST.transient_bytes_per_token * TRANSIENT_SAFETY_FACTOR)
    )
    assert tokens == 4096
    assert _propose(room) == 4096
    # A little less room rounds down to the granularity
    assert _propose(room - Memory.from_mb(1)) == 4096 - CHUNK_GRANULARITY


def test_the_chunk_never_goes_below_the_fixed_size() -> None:
    assert _propose(Memory.from_gb(1)) == FIXED
    assert _propose(Memory.from_bytes(0)) == FIXED
    assert _propose(Memory.from_gb(-3)) == FIXED


def test_the_chunk_stops_at_the_cap() -> None:
    assert _propose(Memory.from_gb(100)) == CAP
    assert _propose(Memory.from_gb(100), cap=6144) == 6144
    # A cap under the fixed size keeps the fixed size
    assert _propose(Memory.from_gb(100), cap=1024) == FIXED


def test_a_short_prompt_keeps_the_fixed_size() -> None:
    # A 4K prompt would read as one or two chunks: the pipeline's wait at either end
    # would grow, so it keeps the fixed size
    assert _propose(Memory.from_gb(100), prompt_tokens=4096) == FIXED
    assert _propose(Memory.from_gb(100), prompt_tokens=16 * 1024) == FIXED
    # 32K: an eighth of the prompt
    assert _propose(Memory.from_gb(100), prompt_tokens=32 * 1024) == 4096
    assert (
        _propose(Memory.from_gb(100), prompt_tokens=33_086)
        == (33_086 // MIN_CHUNKS_PER_PROMPT) // CHUNK_GRANULARITY * CHUNK_GRANULARITY
    )


def test_the_prompts_cache_comes_out_of_the_room() -> None:
    retaining = ChunkCost(
        transient_bytes_per_token=COST.transient_bytes_per_token,
        retained_bytes_per_token=16 * KIB,
    )
    # 128K tokens at 16 KiB: 2 GiB of cache, leaving 5 GiB of the 7 for the chunk
    assert _propose(Memory.from_gb(7), cost=retaining) == 4096
    assert _propose(Memory.from_gb(7)) == 5632


def test_the_room_is_the_tighter_of_mlx_and_the_system() -> None:
    budget = Memory.from_gb(18)
    # MLX has 4 GiB left; the system has 10 free plus 1 cached
    assert memory_room(
        budget, Memory.from_gb(14), Memory.from_gb(10), Memory.from_gb(1)
    ) == Memory.from_gb(4)
    # The system has 2 GiB free plus 1 GiB in MLX's cache, less the reserve
    assert (
        memory_room(budget, Memory.from_gb(10), Memory.from_gb(2), Memory.from_gb(1))
        == Memory.from_gb(3) - SYSTEM_MEMORY_RESERVE
    )
    # Over budget: no room
    assert memory_room(
        budget, Memory.from_gb(19), Memory.from_gb(10), Memory.from_bytes(0)
    ) == Memory.from_gb(-1)


def test_the_ranks_take_the_smallest_proposal() -> None:
    assert agreed_chunk([6144, 4096], FIXED) == 4096
    assert agreed_chunk([8192], FIXED) == 8192
    assert agreed_chunk([FIXED, 8192], FIXED) == FIXED


def test_a_rank_without_a_proposal_keeps_the_fixed_size() -> None:
    assert agreed_chunk([NO_PROPOSAL, 8192], FIXED) == FIXED
    assert agreed_chunk([8192, NO_PROPOSAL], FIXED) == FIXED
    assert agreed_chunk([NO_PROPOSAL], FIXED) == FIXED
    assert agreed_chunk([], FIXED) == FIXED
    # A proposal under the fixed size (another rank's smaller fixed size) is not taken
    assert agreed_chunk([1024, 8192], FIXED) == FIXED


def _sample(tokens: int, transient_kib: int, retained_kib: int = 0) -> ChunkSample:
    return ChunkSample(
        tokens=tokens,
        transient_bytes=transient_kib * KIB,
        retained_bytes=retained_kib * KIB,
    )


def test_the_transient_comes_from_full_size_chunks() -> None:
    samples = [
        _sample(FIXED, 2048 * 900, 2048 * 8),
        _sample(FIXED, 2048 * 1100, 2048 * 4),
        # A chunk cut short by a stop: fixed costs over few tokens, not a rate
        _sample(100, 100 * 9000, 100 * 50),
        # The prompt's last token
        _sample(1, 50_000),
    ]
    cost = chunk_cost(samples, FIXED)
    assert cost is not None
    assert cost.transient_bytes_per_token == 1100 * KIB
    # What the prefill kept, over all its tokens
    assert cost.retained_bytes_per_token == (2048 * 12 + 100 * 50) * KIB / (
        2 * 2048 + 100 + 1
    )


def test_what_one_chunk_holds_and_the_next_releases_is_not_kept() -> None:
    # On a pipeline a chunk's work can still hold memory when the next chunk starts
    samples = [
        _sample(FIXED, 2048 * 1000, 2048 * 100),
        _sample(FIXED, 2048 * 1000, -2048 * 96),
        _sample(FIXED, 2048 * 1000, 2048 * 100),
        _sample(FIXED, 2048 * 1000, -2048 * 96),
    ]
    cost = chunk_cost(samples, FIXED)
    assert cost is not None
    assert cost.retained_bytes_per_token == 2 * KIB


def test_no_full_size_chunk_no_cost() -> None:
    assert chunk_cost([_sample(100, 1000), _sample(1, 10)], FIXED) is None
    assert chunk_cost([], FIXED) is None


def test_memory_released_during_a_prefill_costs_nothing() -> None:
    assert chunk_cost([_sample(FIXED, -5, -2048)], FIXED) == ChunkCost(
        transient_bytes_per_token=0, retained_bytes_per_token=0
    )


def test_each_measured_prefill_replaces_the_cost() -> None:
    tracker = ChunkCostTracker()
    assert tracker.cost is None
    tracker.record([_sample(FIXED, 2048 * 1000)], FIXED)
    assert tracker.cost is not None
    assert tracker.cost.transient_bytes_per_token == 1000 * KIB
    # A prefill without a full-size chunk measures nothing and keeps the cost
    tracker.record([_sample(10, 10 * 5000)], FIXED)
    assert tracker.cost.transient_bytes_per_token == 1000 * KIB
    # A prefill at a bigger chunk replaces it
    tracker.record([_sample(4096, 4096 * 700)], 4096)
    assert tracker.cost.transient_bytes_per_token == 700 * KIB
