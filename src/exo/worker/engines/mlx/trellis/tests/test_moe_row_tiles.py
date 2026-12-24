"""Which row tile the trellis MoE's prefill takes (no GPU needed; the output bits are
compared in test_trellis_kernels.py)."""

import pytest

from exo.worker.engines.mlx.trellis.moe import gemm_rows, wide_tiles_from_env


@pytest.mark.parametrize(
    ("rows", "tile"), [(65, 16), (1535, 16), (1536, 32), (2048, 32), (8192, 32)]
)
def test_qwen4_chunks_take_wide_tiles_from_1536_rows(rows: int, tile: int) -> None:
    assert gemm_rows(rows, top_k=8, n_experts=256, wide_tiles=True) == tile


def test_the_switch_keeps_tiles_of_16() -> None:
    assert gemm_rows(2048, top_k=8, n_experts=256, wide_tiles=False) == 16


@pytest.mark.parametrize(
    ("value", "wide"),
    [(None, True), ("", True), ("1", True), ("0", False), (" off ", False)],
)
def test_wide_tiles_from_env(value: str | None, wide: bool) -> None:
    assert wide_tiles_from_env(value) is wide
