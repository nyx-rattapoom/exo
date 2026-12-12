"""Memory-aware prefill chunk sizing (EXO_PREFILL_ADAPTIVE_CHUNKS, off unless "1").

prefill() reads a prompt in chunks of a fixed size: 4,096 tokens, or 4,096 / ranks on a
pipeline (2,048 on two nodes). Each chunk is one round of work per rank, so a bigger chunk
means fewer rounds (fewer per-chunk syncs, sends and graph builds) at the cost of a bigger
transient: the activations a chunk allocates and frees, which grow with its width.

With sizing on, each rank measures what its prefills cost: the peak memory of a full-size
chunk above what MLX held when the chunk started, per token, and the memory the whole
prefill kept, per token and, before the next prefill, proposes the largest chunk whose
transient fits the memory it has left after that prompt's cache. The ranks take the
smallest proposal, so all of them read the prompt in the same chunks. A rank with nothing
measured yet, or sizing off, proposes nothing, and then every rank keeps the fixed size.

A chunk never goes below the fixed size, above EXO_PREFILL_MAX_CHUNK_TOKENS (8,192 by
default), or above 1/MIN_CHUNKS_PER_PROMPT of the prompt: on a pipeline, the first rank
idles for one chunk before the prompt starts and the last rank idles for one after, so
fewer, bigger chunks lengthen that wait (a 4K prompt stays at the fixed size).

After oMLX's prefill_transient_tracker.py (jundot/omlx, Apache-2.0), which sizes chunks
from a per-token transient it measures the same way. This module only plans; the
measurements and the cross-rank agreement live in utils_mlx (they need MLX).
"""

import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, final

from exo.shared.types.memory import Memory

ADAPTIVE_CHUNKS_ENV: Final = "EXO_PREFILL_ADAPTIVE_CHUNKS"
MAX_CHUNK_ENV: Final = "EXO_PREFILL_MAX_CHUNK_TOKENS"
DEFAULT_MAX_CHUNK_TOKENS: Final = 8192
# Chunk sizes are multiples of this many tokens
CHUNK_GRANULARITY: Final = 512
# A chunk is at most this fraction of the prompt it reads (see the module docstring)
MIN_CHUNKS_PER_PROMPT: Final = 8
# A chunk's predicted transient is its measured transient per token times this (oMLX: 1.2)
TRANSIENT_SAFETY_FACTOR: Final = 1.25
# System memory a chunk leaves free for everything that is not MLX
SYSTEM_MEMORY_RESERVE: Final = Memory.from_gb(1)
# No proposal: the rank has nothing measured (or sizing is off), so every rank keeps the
# fixed size
NO_PROPOSAL: Final = 0


def adaptive_chunks_enabled(value: str | None) -> bool:
    return value is not None and value.strip() == "1"


def max_chunk_tokens(value: str | None) -> int:
    """The largest chunk: EXO_PREFILL_MAX_CHUNK_TOKENS, or DEFAULT_MAX_CHUNK_TOKENS when it
    is unset or not a positive integer."""
    if value is None or value.strip() == "":
        return DEFAULT_MAX_CHUNK_TOKENS
    try:
        tokens = int(value)
    except ValueError:
        return DEFAULT_MAX_CHUNK_TOKENS
    return tokens if tokens > 0 else DEFAULT_MAX_CHUNK_TOKENS


@final
@dataclass(frozen=True)
class ChunkCost:
    """What a prefill chunk costs a rank, per token it reads: the transient (peak memory
    above what MLX held when the chunk started) and what the prefill left behind (its
    cache)."""

    transient_bytes_per_token: float
    retained_bytes_per_token: float


@final
@dataclass(frozen=True)
class ChunkSample:
    """One measured chunk: its tokens, peak memory above the memory MLX held when it
    started, and the change in that memory by its end."""

    tokens: int
    transient_bytes: int
    retained_bytes: int


def chunk_cost(samples: Sequence[ChunkSample], chunk: int) -> ChunkCost | None:
    """A prefill's cost per token. The transient is the largest rate of its full-size
    chunks (a chunk cut short by a stop or the prompt's end has the same fixed costs over
    fewer tokens). What it kept is the whole prefill's growth over all its tokens: what one
    chunk holds when the next starts (its work still in flight on a pipeline) the next
    one releases, so a single chunk's change overstates it many times over. None when no
    chunk was full-size."""
    full = [sample for sample in samples if sample.tokens == chunk > 0]
    if not full:
        return None
    return ChunkCost(
        transient_bytes_per_token=max(
            max(0, sample.transient_bytes) / sample.tokens for sample in full
        ),
        retained_bytes_per_token=max(
            0, sum(sample.retained_bytes for sample in samples)
        )
        / sum(sample.tokens for sample in samples),
    )


def memory_room(
    budget: Memory,
    active: Memory,
    system_available: Memory,
    mlx_cache: Memory,
) -> Memory:
    """The memory a prefill chunk can take on this rank: the least of what MLX's budget
    has above its active memory and what the system has free (plus MLX's buffer cache,
    which a chunk reuses) above SYSTEM_MEMORY_RESERVE."""
    return min(budget - active, system_available + mlx_cache - SYSTEM_MEMORY_RESERVE)


def largest_safe_chunk(
    *,
    fixed: int,
    cap: int,
    prompt_tokens: int,
    room: Memory,
    cost: ChunkCost | None,
) -> int:
    """This rank's proposal for a prefill of ``prompt_tokens``: the largest chunk (a
    multiple of CHUNK_GRANULARITY, at most ``cap`` and 1/MIN_CHUNKS_PER_PROMPT of the
    prompt) whose transient, with TRANSIENT_SAFETY_FACTOR, fits ``room`` less the cache the
    prompt adds. ``fixed`` when no bigger chunk fits, NO_PROPOSAL without a measured
    cost."""
    if cost is None or cost.transient_bytes_per_token <= 0:
        return NO_PROPOSAL
    room_bytes = room.in_bytes - cost.retained_bytes_per_token * prompt_tokens
    by_memory = room_bytes / (cost.transient_bytes_per_token * TRANSIENT_SAFETY_FACTOR)
    by_prompt = prompt_tokens // MIN_CHUNKS_PER_PROMPT
    chunk = min(cap, by_prompt, int(max(0.0, by_memory)))
    chunk -= chunk % CHUNK_GRANULARITY
    return max(fixed, chunk)


def agreed_chunk(proposals: Sequence[int], fixed: int) -> int:
    """The chunk every rank reads with: the smallest proposal, or ``fixed`` when any rank
    made none (and never below ``fixed``)."""
    if not proposals or any(proposal <= NO_PROPOSAL for proposal in proposals):
        return fixed
    return max(fixed, min(proposals))


@final
class ChunkCostTracker:
    """The chunk cost a rank measured in its latest prefill with a full-size chunk. Each
    such prefill replaces it, so one noisy prefill only shapes the next one."""

    def __init__(self) -> None:
        self._cost: ChunkCost | None = None

    @property
    def cost(self) -> ChunkCost | None:
        return self._cost

    def record(self, samples: Sequence[ChunkSample], chunk: int) -> None:
        cost = chunk_cost(samples, chunk)
        if cost is not None:
            self._cost = cost


@final
@dataclass(frozen=True)
class ChunkSizing:
    """The environment's settings for chunk sizing."""

    enabled: bool
    cap: int

    @classmethod
    def from_environment(cls) -> "ChunkSizing":
        return cls(
            enabled=adaptive_chunks_enabled(os.environ.get(ADAPTIVE_CHUNKS_ENV)),
            cap=max_chunk_tokens(os.environ.get(MAX_CHUNK_ENV)),
        )
