"""MLX's memory limit sits just under the GPU's working set, unless the user sets one;
prefill gets that margin back when the runner's limit is above it."""

import mlx.core as mx
import pytest

from exo.shared.types.memory import Memory
from exo.worker.engines.mlx.utils_mlx import (
    MEMORY_LIMIT_ENV,
    MEMORY_LIMIT_MARGIN,
    PREFILL_HEADROOM_FLOOR,
    PrefillMemoryLimit,
    memory_limit_for_working_set,
    prefill_memory_limit,
    prefill_memory_target,
    set_wired_limit_for_model,
)

WORKING_SET = Memory.from_gb(83.5)


def test_default_limit_is_under_the_working_set() -> None:
    limit = memory_limit_for_working_set(WORKING_SET, None)
    assert limit is not None
    assert limit == WORKING_SET - MEMORY_LIMIT_MARGIN
    assert limit < WORKING_SET


@pytest.mark.parametrize(("override", "expected_gb"), [("", None), ("60", 60.0)])
def test_user_limit(override: str, expected_gb: float | None) -> None:
    limit = memory_limit_for_working_set(WORKING_SET, override)
    if expected_gb is None:
        assert limit == WORKING_SET - MEMORY_LIMIT_MARGIN
    else:
        assert limit == Memory.from_gb(expected_gb)


def test_zero_keeps_mlx_default() -> None:
    assert memory_limit_for_working_set(WORKING_SET, "0") is None


@pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")
def test_runner_sets_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(MEMORY_LIMIT_ENV, raising=False)
    previous = mx.set_memory_limit(int(mx.device_info()["memory_size"]))
    try:
        set_wired_limit_for_model(Memory.from_gb(1))
        working_set = Memory.from_bytes(
            int(mx.device_info()["max_recommended_working_set_size"])
        )
        expected = (working_set - MEMORY_LIMIT_MARGIN).in_bytes
        assert mx.set_memory_limit(previous) == expected
    finally:
        mx.set_memory_limit(previous)
        mx.set_wired_limit(0)


TARGET = Memory.from_gb(18)
RUNNER_LIMIT = Memory.from_gb(20)


def test_prefill_target_defaults_to_the_runner_default() -> None:
    assert prefill_memory_target(WORKING_SET, None) == WORKING_SET - MEMORY_LIMIT_MARGIN
    assert prefill_memory_target(WORKING_SET, " ") == WORKING_SET - MEMORY_LIMIT_MARGIN


@pytest.mark.parametrize(
    ("override", "expected_gb"), [("0", None), ("-1", None), ("17.5", 17.5)]
)
def test_prefill_target_override(override: str, expected_gb: float | None) -> None:
    expected = None if expected_gb is None else Memory.from_gb(expected_gb)
    assert prefill_memory_target(WORKING_SET, override) == expected


def test_prefill_limit_is_the_target_below_it() -> None:
    assert prefill_memory_limit(Memory.from_gb(14), TARGET, RUNNER_LIMIT) == TARGET


def test_prefill_limit_leaves_a_chunk_room_above_active_memory() -> None:
    active = Memory.from_gb(18.25)
    assert (
        prefill_memory_limit(active, TARGET, RUNNER_LIMIT)
        == active + PREFILL_HEADROOM_FLOOR
    )


def test_prefill_limit_never_exceeds_the_runner_limit() -> None:
    assert (
        prefill_memory_limit(Memory.from_gb(19.9), TARGET, RUNNER_LIMIT) == RUNNER_LIMIT
    )


@pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")
def test_prefill_lowers_the_limit_and_restores_it() -> None:
    runner_limit = mx.get_active_memory() + Memory.from_mb(2048).in_bytes
    target = Memory.from_bytes(runner_limit) - Memory.from_mb(1280)
    previous = mx.set_memory_limit(runner_limit)
    try:
        with PrefillMemoryLimit(target) as limit:
            assert mx.set_memory_limit(target.in_bytes) == target.in_bytes
            held = mx.zeros((512 * 1024**2 // 4,), dtype=mx.float32)
            mx.eval(held)
            active = mx.get_active_memory()
            limit.refresh()
            raised = mx.set_memory_limit(target.in_bytes)
            # Active memory moves by a few bytes of MLX's own bookkeeping
            expected = active + PREFILL_HEADROOM_FLOOR.in_bytes
            assert target.in_bytes < raised < runner_limit
            assert abs(raised - expected) < Memory.from_mb(1).in_bytes
            del held
        assert mx.set_memory_limit(runner_limit) == runner_limit
    finally:
        mx.set_memory_limit(previous)


@pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")
def test_prefill_keeps_a_runner_limit_already_under_the_target() -> None:
    runner_limit = Memory.from_gb(8).in_bytes
    previous = mx.set_memory_limit(runner_limit)
    try:
        with PrefillMemoryLimit(Memory.from_gb(16)):
            assert mx.set_memory_limit(runner_limit) == runner_limit
        assert mx.set_memory_limit(runner_limit) == runner_limit
    finally:
        mx.set_memory_limit(previous)


@pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")
def test_prefill_restores_the_limit_when_it_raises() -> None:
    runner_limit = Memory.from_gb(20).in_bytes
    previous = mx.set_memory_limit(runner_limit)
    try:
        with pytest.raises(KeyboardInterrupt), PrefillMemoryLimit(Memory.from_gb(16)):
            raise KeyboardInterrupt
        assert mx.set_memory_limit(runner_limit) == runner_limit
    finally:
        mx.set_memory_limit(previous)


def test_no_target_changes_nothing() -> None:
    with PrefillMemoryLimit(None) as limit:
        limit.refresh()
