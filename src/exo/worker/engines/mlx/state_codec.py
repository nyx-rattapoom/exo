"""Int8 recurrent-state snapshots (splash's state codec).

A prefix-cache snapshot of a GatedDeltaNet layer holds its recurrent state, a float32
(batch, value heads, value dim, key dim) array, and a small conv state. The recurrent state
is stored as int8 codes with one bfloat16 scale, max|x| / 127, for every 32 consecutive
values of a row: about 1.06 bytes per value instead of 4. A per-key-column scale had 2.4x
the error in splash's measurements, so the blocks run along the last axis. The conv state
and any other entry stay exact. Restoring decodes back to the original dtype; the result is
not bit-exact (see ``ERROR_BOUND``)."""

from dataclasses import dataclass
from typing import final

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache

from exo.worker.engines.mlx.cache_copy import detached_copy

BLOCK = 32
_CODE_MAX = 127
# A decoded value is within ERROR_BOUND * max|x| / 127 of the original x, max over its block:
# half a code step from rounding, where a step is the bfloat16 scale, at most 2^-8 above
# max|x| / 127 (and the codes never need clipping: a scale rounded down by at most 2^-8
# puts max|x| below 127.5 steps)
ERROR_BOUND = 0.5 + 2**-8


@final
@dataclass(frozen=True)
class Int8Array:
    """An array as int8 codes (its shape) and a bfloat16 scale per BLOCK values of its
    last axis (shape[:-1] + (shape[-1] // BLOCK, 1))."""

    codes: mx.array
    scales: mx.array
    dtype: mx.Dtype

    @property
    def nbytes(self) -> int:
        return int(self.codes.nbytes) + int(self.scales.nbytes)


def is_encodable(value: mx.array) -> bool:
    """Whether a state array is stored as int8: a non-empty floating 4-d array (a GDN
    recurrent state) whose rows split into whole blocks. Conv states (3-d), Qwen4's PLE
    token context (integers) and anything else stay exact."""
    return (
        value.ndim == 4
        and value.size > 0
        and mx.issubdtype(value.dtype, mx.floating)
        and value.shape[-1] % BLOCK == 0
    )


def _blocks(value: mx.array) -> mx.array:
    *rows, width = value.shape
    return value.astype(mx.float32).reshape(*rows, width // BLOCK, BLOCK)


def encode(value: mx.array) -> Int8Array:
    """``value`` (is_encodable) as int8 codes, evaluated."""
    blocks = _blocks(value)
    scales = (mx.max(mx.abs(blocks), axis=-1, keepdims=True) / _CODE_MAX).astype(
        mx.bfloat16
    )
    # Codes against the stored (rounded) scale, so that decoding inverts them
    step = scales.astype(mx.float32)
    codes = mx.clip(
        mx.round(blocks / mx.where(step > 0, step, 1.0)), -_CODE_MAX, _CODE_MAX
    ).astype(mx.int8)
    codes = codes.reshape(*value.shape)
    mx.eval(codes, scales)
    return Int8Array(codes=codes, scales=scales, dtype=value.dtype)


def decode(encoded: Int8Array) -> mx.array:
    """The array ``encoded`` holds, in its original dtype, evaluated."""
    value = (_blocks(encoded.codes) * encoded.scales.astype(mx.float32)).reshape(
        *encoded.codes.shape
    )
    value = value.astype(encoded.dtype)
    mx.eval(value)
    return value


@final
class EncodedArraysCache:
    """A snapshot of an ArraysCache with its recurrent-state entries as Int8Array and the
    others as exact copies."""

    def __init__(self, entries: list[mx.array | Int8Array | None]) -> None:
        self.entries = entries

    @property
    def nbytes(self) -> int:
        return sum(int(entry.nbytes) for entry in self.entries if entry is not None)

    def decode(self) -> ArraysCache:
        """A fresh ArraysCache with the entries decoded (or copied)."""
        restored = ArraysCache(len(self.entries))
        restored.cache = [
            None
            if entry is None
            else decode(entry)
            if isinstance(entry, Int8Array)
            else detached_copy(entry)
            for entry in self.entries
        ]
        return restored


def encode_arrays_cache(cache: ArraysCache) -> ArraysCache | EncodedArraysCache:
    """``cache`` (a snapshot copy) with its encodable entries as int8, or ``cache``
    itself when it has none."""
    if not any(entry is not None and is_encodable(entry) for entry in cache.cache):
        return cache
    return EncodedArraysCache(
        [
            encode(entry) if entry is not None and is_encodable(entry) else entry
            for entry in cache.cache
        ]
    )
