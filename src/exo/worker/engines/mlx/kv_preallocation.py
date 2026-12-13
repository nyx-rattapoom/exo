"""Whole-prompt KV preallocation (configuration: README.md#environment-variables).

mlx-lm's KV caches grow in steps of 256 tokens (their ``step``): when a chunk does not
fit, the cache allocates another step and copies everything it already held into the new
arrays. Over a long prefill that copies the whole cache once per chunk, so a 128K prompt
copies millions of token rows, and the copies cost both time and transient memory.

Sizing the cache for the whole prompt (plus the requested output) once, before prefill
starts, makes the first chunk allocate every token's cache and every later chunk write
into it: no growth, no copy. A cache that would not fit the room a prefill has falls back
to today's growth.

The safety estimate reuses what memory-aware chunk sizing measured (prefill_chunks): the
cache a token retains and the transient a prefill chunk allocates, both in bytes per
token. This module only plans; setting the caches' steps and measuring live in cache.py
and utils_mlx.py (they need MLX).
"""

import os
from dataclasses import dataclass
from typing import Final, final

from exo.shared.types.memory import Memory
from exo.worker.engines.mlx.prefill_chunks import TRANSIENT_SAFETY_FACTOR, ChunkCost

PREALLOCATE_KV_ENV: Final = "EXO_PREFILL_KV_PREALLOC"
# mlx-lm grows a KV cache in multiples of this many tokens (KVCache.step and friends)
PREALLOCATION_GRANULARITY: Final = 256
# Tokens reserved beyond the prompt and the requested output: the extra token prefill
# leaves for stream_generate to read and the two it then trims.
PREALLOCATION_SLACK_TOKENS: Final = 256


def kv_preallocation_enabled(value: str | None) -> bool:
    return value is not None and value.strip() == "1"


@final
@dataclass(frozen=True)
class KVPreallocation:
    """The environment's setting for whole-prompt KV preallocation."""

    enabled: bool

    @classmethod
    def from_environment(cls) -> "KVPreallocation":
        return cls(
            enabled=kv_preallocation_enabled(os.environ.get(PREALLOCATE_KV_ENV)),
        )


def preallocation_target(prompt_tokens: int, output_tokens: int) -> int:
    """The cache length to size for: the prompt, the requested output, and the slack."""
    return prompt_tokens + output_tokens + PREALLOCATION_SLACK_TOKENS


def rounded_up_to_granularity(tokens: int) -> int:
    return -(-tokens // PREALLOCATION_GRANULARITY) * PREALLOCATION_GRANULARITY


def preallocation_step(target_tokens: int, offset: int, step: int) -> int:
    """The ``step`` to set on a cache holding ``offset`` tokens so that its next growth
    covers ``target_tokens``: the remaining tokens rounded up, never below ``step``.
    ``step`` unchanged when the cache already holds the target."""
    if target_tokens <= offset:
        return step
    return max(step, rounded_up_to_granularity(target_tokens - offset))


def preallocation_fits(
    room: Memory,
    cost: ChunkCost,
    target_tokens: int,
    chunk: int,
) -> bool:
    """Whether a cache of ``target_tokens`` plus a ``chunk``-token transient fits
    ``room``, with the same safety factor the chunk sizer applies to the transient."""
    cache_bytes = cost.retained_bytes_per_token * target_tokens
    transient_bytes = cost.transient_bytes_per_token * chunk * TRANSIENT_SAFETY_FACTOR
    return room.in_bytes >= cache_bytes + transient_bytes
