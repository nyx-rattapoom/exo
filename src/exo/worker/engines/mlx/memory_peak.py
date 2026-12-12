import mlx.core as mx

_preserved_peak = 0


def get_peak_memory() -> int:
    return max(_preserved_peak, mx.get_peak_memory())


def reset_peak_memory() -> None:
    global _preserved_peak
    _preserved_peak = 0
    mx.reset_peak_memory()


def reset_segment_peak_memory() -> None:
    global _preserved_peak
    _preserved_peak = get_peak_memory()
    mx.reset_peak_memory()
