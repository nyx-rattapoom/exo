# SPDX-License-Identifier: Apache-2.0
# pyright: reportAny=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownVariableType=false
"""A NumPy reference for trellis-coded (oQh v2) matrices, independent of the Metal
kernels: random trellis words decoded into the dense matrix they stand for.

Ported from oMLX's own reference in ``tests/test_oqh.py`` (``_trellis_codes``,
``_fine``, ``_hadamard``, ``_signs_of``, ``_sign_bits``, ``_trellis_matrix``) and the
converter's ``codes.repack`` (``omlx/custom_kernels/trellis/codes.py``), jundot/omlx at
5872dbca35ec1f74e64229e7c0caa9c8f33b6c2f, Copyright 2025 oMLX contributors,
Apache-2.0. Local changes: the Hadamard products run as fast Walsh-Hadamard transforms
(the same Sylvester matrix) so the reference stays quick at the production checkpoint's
4096-wide rotations, and the code-type table and multiplier constants are written out
here from FITQ FORMAT.md section 6 (https://github.com/Morrowmake/fitq, CC BY 4.0)
rather than imported from the module under test, so a mistranscribed constant there
makes the kernels disagree with this reference.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

UInt32Array = npt.NDArray[np.uint32]
FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class _Code:
    """FITQ FORMAT.md 6.1-6.3: ``step_bits`` is kS (SyAv) or kS_c (split-trellis),
    ``window_bits`` L, ``fine_bits`` f, ``coarse_scale`` sc, ``fine_step`` delta,
    ``multiplies`` 2 for Q2 and 3 for Q3, ``words`` W per 16 x 16 tile, ``centre``
    c256 / 256."""

    kind: Literal["syav", "step"]
    step_bits: int
    words: int
    centre: float
    window_bits: int = 32
    fine_bits: int = 0
    multiplies: int = 0
    coarse_scale: int = 1
    fine_step: int = 0


_CODES: dict[str, _Code] = {
    "t2": _Code("syav", step_bits=8, words=16, centre=32347 / 256),
    "t2p5": _Code("syav", step_bits=10, words=20, centre=32347 / 256),
    "t3": _Code("syav", step_bits=12, words=24, centre=32347 / 256),
    "t3p5": _Code("step", 6, 28, 5376 / 256, 24, 2, 2, 1, 4),
    "t4": _Code("step", 8, 32, 7296 / 256, 32, 2, 3, 1, 4),
    "t5": _Code("step", 8, 40, 29312 / 256, 32, 3, 3, 4, 7),
    "t6": _Code("step", 8, 48, 28800 / 256, 32, 4, 3, 4, 3),
}
_SYAV_K = (0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED)
_FITQ_K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
_FITQ_K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)


def sign_bits(rng: np.random.Generator, n: int) -> UInt32Array:
    """``n`` random sign bits packed in uint32 words."""
    return rng.integers(0, 2**32, n // 32, dtype=np.uint64).astype(np.uint32)


def _fine(fw: npt.NDArray[np.uint64], bits: int, q: int) -> npt.NDArray[np.uint64]:
    u = np.uint64
    if bits == 2:
        return (fw[:, q >> 2] >> u(2 * (q & 3))) & u(0x03030303)
    if bits == 4:
        return (fw[:, q >> 1] >> u(4 * (q & 1))) & u(0x0F0F0F0F)
    b0, b1, b2 = (fw[:, 3 * (q >> 3) + i] for i in range(3))
    m3, m7 = u(0x03030303), u(0x07070707)
    lanes = [
        b0 & m7,
        (b0 >> u(3)) & m7,
        b1 & m7,
        (b1 >> u(3)) & m7,
        b2 & m7,
        (b2 >> u(3)) & m7,
        ((b0 >> u(6)) & m3) | ((b1 >> u(4)) & u(0x04040404)),
        ((b1 >> u(7)) & u(0x01010101)) | ((b2 >> u(5)) & u(0x06060606)),
    ]
    return lanes[q & 7]


def trellis_codes(words: UInt32Array, code: str) -> npt.NDArray[np.uint8]:
    """FITQ tile-major words -> the code bytes of each 16 x 16 tile."""
    s, m, u = _CODES[code], np.uint64(0xFFFFFFFF), np.uint64
    w = words.reshape(-1, s.words).astype(np.uint64)
    ring = w if s.kind == "syav" else w[:, : 2 * s.step_bits]
    out = np.zeros((len(w), 64), np.uint32)
    for q in range(64):
        b = ((q + 1) * s.step_bits - 32) % (32 * ring.shape[1])
        hi, lo = ring[:, b >> 5], ring[:, ((b >> 5) + 1) % ring.shape[1]]
        x = ((hi << u(b & 31)) | (lo >> u(32 - (b & 31)))) & m
        if s.kind == "syav":
            r = (x * u(_SYAV_K[q & 3])) & m
            out[:, q] = ((r & u(0x87878787)) * u(0x11) + r) & m
            continue
        x &= u((1 << s.window_bits) - 1)
        a, nib = (x * u(_FITQ_K0[q & 3])) & m, u(0x0F0F0F0F)
        c = (a & nib) + ((a >> u(4)) & nib)
        if s.multiplies == 3:
            c += ((x * u(_FITQ_K1[q & 3])) & m) & nib
        f = _fine(w[:, 2 * s.step_bits :], s.fine_bits, q)
        out[:, q] = (c * u(s.coarse_scale) + f * u(s.fine_step)) & m
    return out.view(np.uint8).reshape(-1, 16, 16)


def repack(words: UInt32Array, code: str, n: int, k: int) -> UInt32Array:
    """FITQ tile-major words of an [n, k] matrix -> the kernels' group order."""
    s = _CODES[code]
    nw = s.words
    w = np.asarray(words, np.uint32).reshape(n // 16, k // 16, nw)
    if s.kind == "step":
        nf, nc, wc = 2 * s.fine_bits, s.step_bits // 2, 2 * s.step_bits
        groups = [
            [wc + nf * g + i for i in range(nf)] + [nc * g + i for i in range(nc)]
            for g in range(4)
        ]
    else:
        wg = nw // 4
        groups = [[wg * g + i for i in range(wg)] for g in range(4)]
    order = [x for g in groups for x in g[:4]] + [x for g in groups for x in g[4:]]
    w = w[..., order]
    full = k // 512 * 32
    head = w[:, :full].reshape(n // 16, k // 512, 32, nw // 4, 4)
    tail = w[:, full:].reshape(n // 16, 1, -1, nw // 4, 4)
    parts = [head.transpose(0, 1, 3, 2, 4).reshape(n // 16, -1)]
    parts.append(tail.transpose(0, 1, 3, 2, 4).reshape(n // 16, -1))
    return np.ascontiguousarray(np.concatenate(parts, axis=1)).reshape(-1)


def fwht(x: FloatArray) -> FloatArray:
    """``x @ H`` along the last axis, H the normalized Sylvester Hadamard matrix of
    that axis's (power-of-two) length."""
    b = x.shape[-1]
    lead = x.shape[:-1]
    y = x.reshape(-1, b)
    h = 1
    while h < b:
        y = y.reshape(-1, b // (2 * h), 2, h)
        a, c = y[:, :, 0, :], y[:, :, 1, :]
        y = np.stack([a + c, a - c], axis=2)
        h *= 2
    return (y.reshape(*lead, b) / np.sqrt(b)).astype(np.float64)


def signs_of(bits: UInt32Array, n: int) -> FloatArray:
    return 1.0 - 2.0 * np.unpackbits(bits.view(np.uint8), bitorder="little")[:n].astype(
        np.float64
    )


def trellis_matrix(
    rng: np.random.Generator,
    code: str,
    n: int,
    k: int,
    isign: UInt32Array | None = None,
) -> tuple[dict[str, npt.NDArray[np.generic]], FloatArray]:
    """Random trellis tensors of an [n, k] matrix (as a checkpoint stores them) and the
    dense matrix they decode to, in float64."""
    words = rng.integers(
        0, 2**32, (n // 16) * (k // 16) * _CODES[code].words, dtype=np.uint64
    ).astype(np.uint32)
    q = trellis_codes(words, code).reshape(n // 16, k // 16, 16, 16)
    q = q.transpose(0, 2, 1, 3).reshape(n, k) - _CODES[code].centre
    rscale = (rng.uniform(0.5, 1.5, n) * 0.03 / q.std()).astype(np.float16)
    isign = sign_bits(rng, k) if isign is None else isign
    osign = sign_bits(rng, n)
    rot = min(k & -k, 4096)
    w = q * rscale.astype(np.float64)[:, None]
    w = fwht(w.reshape(-1, rot)).reshape(n, k) * signs_of(isign, k)
    w = fwht(w.reshape(n // 128, 128, k).transpose(0, 2, 1)).transpose(0, 2, 1)
    w = w.reshape(n, k)
    tensors: dict[str, npt.NDArray[np.generic]] = {
        "tq_words": repack(words, code, n, k).reshape(n, -1),
        "tq_rscale": rscale.astype(np.float32),
        "tq_isign": isign.reshape(k // rot, rot // 32),
        "tq_osign": osign.reshape(n // 128, 4),
    }
    return tensors, w * signs_of(osign, n)[:, None]


def trellis_experts(
    rng: np.random.Generator,
    code: str,
    experts: int,
    n: int,
    k: int,
    isign: UInt32Array | None = None,
) -> tuple[dict[str, npt.NDArray[np.generic]], FloatArray]:
    """A stack of ``experts`` random trellis matrices [n, k]; with ``isign`` all share
    that input sign vector (stored once, as the gate_up stacks are)."""
    mats = [trellis_matrix(rng, code, n, k, isign) for _ in range(experts)]
    tensors = {name: np.stack([m[0][name] for m in mats]) for name in mats[0][0]}
    if isign is not None:
        tensors["tq_isign"] = mats[0][0]["tq_isign"]
    return tensors, np.stack([m[1] for m in mats])
