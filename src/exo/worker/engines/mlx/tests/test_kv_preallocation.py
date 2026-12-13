"""Whole-prompt KV preallocation (kv_preallocation): the target it sizes for, the step it
sets, and whether that fits the room a prefill has."""

import pytest

from exo.shared.types.memory import Memory
from exo.worker.engines.mlx.kv_preallocation import (
    PREALLOCATION_GRANULARITY,
    PREALLOCATION_SLACK_TOKENS,
    KVPreallocation,
    kv_preallocation_enabled,
    preallocation_fits,
    preallocation_step,
    preallocation_target,
    rounded_up_to_granularity,
)
from exo.worker.engines.mlx.prefill_chunks import (
    TRANSIENT_SAFETY_FACTOR,
    ChunkCost,
)

KIB = 1024
# 1 MiB of transient per token, 16 KiB of cache per token
COST = ChunkCost(
    transient_bytes_per_token=1024 * KIB, retained_bytes_per_token=16 * KIB
)


@pytest.mark.parametrize(
    ("value", "enabled"),
    [(None, False), ("", False), ("0", False), ("true", False), ("1", True)],
)
def test_preallocation_is_opt_in(value: str | None, enabled: bool) -> None:
    assert kv_preallocation_enabled(value) is enabled


def test_preallocation_reads_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EXO_PREFILL_KV_PREALLOC", raising=False)
    assert KVPreallocation.from_environment() == KVPreallocation(enabled=False)
    monkeypatch.setenv("EXO_PREFILL_KV_PREALLOC", "1")
    assert KVPreallocation.from_environment() == KVPreallocation(enabled=True)


def test_the_target_is_the_prompt_and_the_slack() -> None:
    assert preallocation_target(4096) == 4352
    assert PREALLOCATION_SLACK_TOKENS == 256


@pytest.mark.parametrize(
    ("tokens", "rounded"),
    [(0, 0), (1, 256), (256, 256), (257, 512), (4096, 4096), (4097, 4352)],
)
def test_rounding_to_mlx_lms_growth_granularity(tokens: int, rounded: int) -> None:
    assert PREALLOCATION_GRANULARITY == 256
    assert rounded_up_to_granularity(tokens) == rounded


def test_the_step_covers_what_is_left_of_the_target() -> None:
    # A fresh cache for 4,096 tokens
    assert preallocation_step(4096, 0, 256) == 4096
    # A prefix already holds 1,000: the rest, rounded up
    assert preallocation_step(4096, 1000, 256) == rounded_up_to_granularity(3096)
    # Never below the step the cache already grows by
    assert preallocation_step(4096, 4096 - 128, 2048) == 2048
    # Already holding the target: unchanged
    assert preallocation_step(4096, 4096, 256) == 256
    assert preallocation_step(4096, 5000, 256) == 256


def test_preallocation_fits_the_room_with_the_transient() -> None:
    target, chunk = 4096, 2048
    cache = COST.retained_bytes_per_token * target
    transient = COST.transient_bytes_per_token * chunk * TRANSIENT_SAFETY_FACTOR
    exact = Memory.from_bytes(int(cache + transient))
    assert preallocation_fits(exact, COST, target, chunk)
    assert not preallocation_fits(
        Memory.from_bytes(int(cache + transient) - 1), COST, target, chunk
    )


def test_a_long_prompt_that_does_not_fit_is_refused() -> None:
    # 4 GiB of room, 16 KiB/token of cache and a 2,048-token transient (2.5 GiB): 96K
    # tokens of cache just fit, 128K does not
    room = Memory.from_gb(4)
    assert preallocation_fits(room, COST, 4096, 2048)
    assert preallocation_fits(room, COST, 96 * 1024, 2048)
    assert not preallocation_fits(room, COST, 128 * 1024, 2048)


def test_admission_reserves_room_for_the_detached_prefix_copy() -> None:
    cost = ChunkCost(
        retained_bytes_per_token=3 * 1024**3 / 4096,
        transient_bytes_per_token=1024**3 / (1024 * 1.25),
    )
    assert not preallocation_fits(Memory.from_gb(4), cost, 4096, 1024)
    assert not preallocation_fits(Memory.from_bytes(6 * 1024**3 - 1), cost, 4096, 1024)
    assert preallocation_fits(Memory.from_gb(6), cost, 4096, 1024)
