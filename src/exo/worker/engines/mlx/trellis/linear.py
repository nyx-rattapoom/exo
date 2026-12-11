"""Trellis-coded (oQh format version 2) tensors and dense linears.

A trellis linear ``<path>`` stores ``tq_words`` (trellis words in the kernels' order,
``[N, K * W / 256]``; the words per tile name the code type), ``tq_rscale`` (float32
row scales with the code unit folded in, ``[N]``) and the sign bits of its input and
output rotations, ``tq_isign`` ``[K / rot_in, rot_in / 32]`` and ``tq_osign``
``[N / 128, 4]``, whose last axes give the Hadamard blocks. Stacked experts add a
leading expert axis. After oMLX's ``omlx/oqh/trellis.py`` (``_format``, ``_Tensors``,
``TrellisLinear``; see this package's docstring for the commit and licence).
"""

from typing import cast

import mlx.core as mx
import mlx.nn as nn

from exo.worker.engines.mlx.trellis import codes, gemm, gemv

WORDS_SUFFIX = ".tq_words"
TENSOR_NAMES = ("tq_words", "tq_rscale", "tq_isign", "tq_osign")
# The output rotation (Hadamard block) every oQh v2 matrix uses
ROT_OUT = 128
# Up to this many rows run as decode launches of at most gemv.MAX_ROWS rows each: on a
# GPU without tensor units they beat the GEMM there (oMLX's _SIMD_CHUNKED_ROWS)
CHUNKED_DECODE_ROWS = 12


def trellis_format(
    path: str, words: mx.array, isign: mx.array, osign: mx.array
) -> tuple[str, int]:
    """The code type and input rotation block of the trellis tensors at ``path``,
    from their shapes."""
    k = int(isign.shape[-2]) * int(isign.shape[-1]) * 32
    code = codes.CODE_BY_WORDS.get(int(words.shape[-1]) * 256 // k)
    rot_out = int(osign.shape[-1]) * 32
    if code is None or rot_out != ROT_OUT:
        raise ValueError(
            f"oQh trellis tensor {path}: {words.shape[-1]} words per row of {k} inputs "
            f"with output rotation {rot_out} is not supported (codes "
            f"{sorted(codes.SPEC)}, rotation {ROT_OUT})"
        )
    return code, int(isign.shape[-1]) * 32


class TrellisTensors(nn.Module):
    """The four tensors of one trellis matrix (or stack of expert matrices)."""

    tq_words: mx.array
    tq_rscale: mx.array
    tq_isign: mx.array
    tq_osign: mx.array

    def __init__(self, path: str, weights: dict[str, mx.array]):
        super().__init__()
        missing = [name for name in TENSOR_NAMES if f"{path}.{name}" not in weights]
        if missing:
            raise ValueError(f"oQh trellis tensor {path} lacks {', '.join(missing)}")
        self.tq_words = weights[f"{path}.tq_words"]
        self.tq_rscale = weights[f"{path}.tq_rscale"]
        self.tq_isign = weights[f"{path}.tq_isign"]
        self.tq_osign = weights[f"{path}.tq_osign"]
        self.code, self.rot_in = trellis_format(
            path, self.tq_words, self.tq_isign, self.tq_osign
        )

    @property
    def inputs(self) -> int:
        """K, the input width of one matrix."""
        return int(self.tq_isign.shape[-2]) * int(self.tq_isign.shape[-1]) * 32

    @property
    def outputs(self) -> int:
        """N, the output width of one matrix."""
        return int(self.tq_words.shape[-2])


class TrellisLinear(TrellisTensors):
    """``x @ W.T`` for one trellis-coded matrix (no bias), on bfloat16 activations:
    up to ``gemv.MAX_ROWS`` rows in one decode launch, up to ``CHUNKED_DECODE_ROWS`` in
    decode launches of that many rows, more through the prefill GEMM. The launchers are
    built from the loaded tensors on first use (``kernels``)."""

    def __init__(self, path: str, weights: dict[str, mx.array]):
        super().__init__(path, weights)
        n, k = self.outputs, self.inputs
        if not gemv.decode_supports(n, k, self.rot_in):
            raise ValueError(
                f"oQh trellis tensor {path}: [{n}, {k}] with input rotation "
                f"{self.rot_in} is not supported by the decode kernels"
            )
        object.__setattr__(self, "_kernels", None)

    def kernels(self) -> tuple[gemv.DenseDecode, gemm.DensePrefill]:
        """The decode and prefill launchers, built from the loaded tensors once."""
        built = cast(
            tuple[gemv.DenseDecode, gemm.DensePrefill] | None,
            object.__getattribute__(self, "_kernels"),
        )
        if built is None:
            n, k = self.outputs, self.inputs
            # A flat view: the launchers read the words through it
            words = self.tq_words.reshape(-1)
            isign = self.tq_isign.reshape(-1)
            osign = self.tq_osign.reshape(-1)
            mx.eval(words, isign, osign)
            built = (
                gemv.DenseDecode(
                    self.code,
                    n,
                    k,
                    words,
                    gemv.row_scales(self.tq_rscale, self.rot_in, ROT_OUT),
                    isign,
                    osign,
                    self.rot_in,
                ),
                gemm.DensePrefill(
                    self.code,
                    n,
                    k,
                    words,
                    gemv.row_scales(self.tq_rscale, 1, ROT_OUT),
                    isign,
                    osign,
                    self.rot_in,
                ),
            )
            object.__setattr__(self, "_kernels", built)
        return built

    def __call__(self, x: mx.array) -> mx.array:
        n = self.outputs
        rows = x.size // int(x.shape[-1])
        if rows == 0:
            return mx.zeros((*x.shape[:-1], n), x.dtype)
        decode, prefill = self.kernels()
        flat = x.reshape(rows, -1).astype(mx.bfloat16)
        if rows <= gemv.MAX_ROWS:
            y = decode(flat)
        elif rows <= CHUNKED_DECODE_ROWS:
            step = gemv.MAX_ROWS
            y = mx.concatenate(
                [decode(flat[start : start + step]) for start in range(0, rows, step)]
            )
        else:
            y = prefill(flat)
        return y.reshape(*x.shape[:-1], n).astype(x.dtype)
