"""Which GPUs get oMLX's M5 tuning (hc_kernels.is_m5_class), from the architecture name
MLX reports (``applegpu_g<generation><tier>``). Apple's GPU generation 16 is the M4 and
17 the M5; the tier letter (g base, s Pro, c Max, d Ultra) must not decide it, so an
M4 Pro keeps the M4 tuning. Pure string logic: runs without Metal."""

import pytest

from exo.worker.engines.mlx.models.qwen4.hc_kernels import is_m5_class


@pytest.mark.parametrize(
    ("architecture", "expected"),
    [
        ("applegpu_g16g", False),  # M4, the cluster's nodes
        ("applegpu_g16s", False),  # M4 Pro
        ("applegpu_g15s", False),  # M3 Pro
        ("applegpu_g13s", False),  # M1 Pro
        ("applegpu_g17g", True),  # M5
        ("applegpu_g17s", True),  # M5 Pro
        ("applegpu_g17d", True),  # M5 Ultra
        ("", False),
        ("cpu", False),
        ("applegpu_gXs", False),
    ],
)
def test_m5_class_is_the_generation_not_the_tier(
    architecture: str, expected: bool
) -> None:
    assert is_m5_class(architecture) is expected
