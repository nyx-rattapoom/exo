# SPDX-License-Identifier: Apache-2.0
"""FITQ trellis code types and the Metal snippets that decode them.

A trellis tile is 16 x 16 weights stored in ``words`` 32-bit words. Each of its 64
quads (4 consecutive weights of one row) decodes to 4 bytes ``d`` from a window
of the tile's bit stream: ``t2``..``t3`` multiply one 32-bit window by a
constant (the SyAv family), ``t3p5``..``t6`` add a coarse value from one or two
multiplies to fine bits stored apart (the split family). The weight is
``unit * (byte - centre)`` in the rotated basis. Format and constants:
FITQ FORMAT.md section 6 (https://github.com/Morrowmake/fitq, CC BY 4.0).

Kernels read the words of a tile in groups of 4 quad rows: the checkpoint stores, for
each 32-tile column group, the 4 leading words of every group first so one ``uint4``
load per lane starts each group (oMLX's ``codes.repack`` order).

Vendored from oMLX ``omlx/custom_kernels/trellis/codes.py`` (see this package's
docstring for the commit and licence). Local changes: the code specs are a typed
dataclass with descriptive field names, and ``repack`` (the converter's step) is left
out.
"""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class CodeSpec:
    """One FITQ code type. ``kind`` "syav": one multiply of a ``step_bits``-bit stride
    window; "step": a coarse value from ``multiplies`` multiplies of a ``window_bits``
    window, scaled by ``coarse_scale``, plus ``fine_bits`` stored apart times
    ``fine_step``. ``words`` 32-bit words per 16 x 16 tile."""

    kind: Literal["syav", "step"]
    step_bits: int
    words: int
    window_bits: int = 32
    fine_bits: int = 0
    multiplies: int = 0
    coarse_scale: int = 1
    fine_step: int = 0


SPEC: dict[str, CodeSpec] = {
    "t2": CodeSpec("syav", step_bits=8, words=16),
    "t2p5": CodeSpec("syav", step_bits=10, words=20),
    "t3": CodeSpec("syav", step_bits=12, words=24),
    "t3p5": CodeSpec(
        "step",
        step_bits=6,
        words=28,
        window_bits=24,
        fine_bits=2,
        multiplies=2,
        coarse_scale=1,
        fine_step=4,
    ),
    "t4": CodeSpec(
        "step",
        step_bits=8,
        words=32,
        window_bits=32,
        fine_bits=2,
        multiplies=3,
        coarse_scale=1,
        fine_step=4,
    ),
    "t5": CodeSpec(
        "step",
        step_bits=8,
        words=40,
        window_bits=32,
        fine_bits=3,
        multiplies=3,
        coarse_scale=4,
        fine_step=7,
    ),
    "t6": CodeSpec(
        "step",
        step_bits=8,
        words=48,
        window_bits=32,
        fine_bits=4,
        multiplies=3,
        coarse_scale=4,
        fine_step=3,
    ),
}
CENTRE: dict[str, float] = {
    "t2": 32347 / 256,
    "t2p5": 32347 / 256,
    "t3": 32347 / 256,
    "t3p5": 21.0,
    "t4": 28.5,
    "t5": 114.5,
    "t6": 112.5,
}
SYAV_K = (0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED)
STEP_K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
STEP_K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
# The code type of a tile of ``words`` words
CODE_BY_WORDS: dict[int, str] = {spec.words: code for code, spec in SPEC.items()}


def centre_literal(code: str) -> str:
    """The code's centre as a Metal float literal."""
    return f"{float(CENTRE[code])!r}f"


def quad_d(code: str, ql: int) -> str:
    """C statements that set ``d`` (4 bytes) for quad ``ql`` of a 4-row group.

    The group's words are ``pv`` (last word of the previous group), ``c``
    (uint4, the group's leading words) and ``e[0..7]`` (the rest)."""
    s = SPEC[code]
    if s.kind == "syav":
        words = ["pv", "c.x", "c.y", "c.z", "c.w", "e[0]", "e[1]"][: 1 + s.words // 4]
        st = s.step_bits * (ql + 1)
        i0, r = st >> 5, st & 31
        win = (
            words[i0]
            if r == 0
            else f"(({words[i0]} << {r}u) | ({words[i0 + 1]} >> {32 - r}u))"
        )
        return (
            f"const uint r1 = {win} * 0x{SYAV_K[ql & 3]:08X}u; "
            "const uint d = (r1 & 0x87878787u) * 0x11u + r1;"
        )
    fine_bits, step = s.fine_bits, s.step_bits
    nf = 2 * fine_bits
    fine_words = ["c.x", "c.y", "c.z", "c.w"] + [f"e[{i}]" for i in range(nf - 4)]
    coarse = ["pv"] + [f"e[{nf - 4 + i}]" for i in range(step // 2)]
    st = step * (ql + 1)
    i0, r = st >> 5, st & 31
    win = (
        coarse[i0]
        if r == 0
        else f"(({coarse[i0]} << {r}u) | ({coarse[i0 + 1]} >> {32 - r}u))"
    )
    if s.window_bits < 32:
        win = f"({win} & 0x{(1 << s.window_bits) - 1:08X}u)"
    p = ql & 3
    body = f"const uint xw = {win}; const uint ak = xw * 0x{STEP_K0[p]:08X}u; "
    coarse_val = "ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu)"
    if s.multiplies == 3:
        body += f"const uint bk = xw * 0x{STEP_K1[p]:08X}u; "
        coarse_val += " + (bk & 0x0F0F0F0Fu)"
    if fine_bits == 2:
        fw, sh = fine_words[ql >> 2], 2 * (ql & 3)
        fine4 = {
            0: f"(({fw} << 2u) & 0x0C0C0C0Cu)",
            2: f"({fw} & 0x0C0C0C0Cu)",
            4: f"(({fw} >> 2u) & 0x0C0C0C0Cu)",
            6: f"(({fw} >> 4u) & 0x0C0C0C0Cu)",
        }[sh]
        return body + f"const uint d = {coarse_val} + {fine4};"
    if fine_bits == 4:
        fw = fine_words[ql >> 1]
        fine = f"(({fw} >> 4u) & 0x0F0F0F0Fu)" if ql & 1 else f"({fw} & 0x0F0F0F0Fu)"
    else:
        g8, sl = ql >> 3, ql & 7
        b0, b1, b2 = fine_words[3 * g8], fine_words[3 * g8 + 1], fine_words[3 * g8 + 2]
        fine = [
            f"({b0} & 0x07070707u)",
            f"(({b0} >> 3u) & 0x07070707u)",
            f"({b1} & 0x07070707u)",
            f"(({b1} >> 3u) & 0x07070707u)",
            f"({b2} & 0x07070707u)",
            f"(({b2} >> 3u) & 0x07070707u)",
            f"((({b0} >> 6u) & 0x03030303u) | (({b1} >> 4u) & 0x04040404u))",
            f"((({b1} >> 7u) & 0x01010101u) | (({b2} >> 5u) & 0x06060606u))",
        ][sl]
    return (
        body
        + f"const uint d = (({coarse_val}) * {s.coarse_scale}u) + {fine} * {s.fine_step}u;"
    )


def _quartet_words(code: str) -> tuple[list[str], list[str], int] | None:
    s = SPEC[code]
    if s.step_bits != 8:
        return None
    if s.kind == "syav":
        return ["pv", "c.x", "c.y", "c.z", "c.w"], [], 0
    nf = 2 * s.fine_bits
    if nf % 4:
        return None
    fine = ["c.x", "c.y", "c.z", "c.w"] + [f"e[{i}]" for i in range(nf - 4)]
    return ["pv"] + [f"e[{nf - 4 + i}]" for i in range(4)], fine, nf // 4


def _quad_fma(code: str, ql: int, rows: int, accumulator: list[str]) -> str:
    i = 4 * (ql & 3)
    cv = (
        "const half2 lo = as_type<half2>(d & 0x00FF00FFu); "
        "const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu);"
    )
    fm: list[str] = []
    for t in range(rows):
        a, xb = accumulator[t], t * 16 + i
        fm.append(
            f"{a} = fma(float(xv[{xb}]), float(lo.x), {a}); "
            f"{a} = fma(float(xv[{xb + 1}]), float(hi.x), {a}); "
            f"{a} = fma(float(xv[{xb + 2}]), float(lo.y), {a}); "
            f"{a} = fma(float(xv[{xb + 3}]), float(hi.y), {a});"
        )
    return f"{{ {quad_d(code, ql)} {cv} {' '.join(fm)} }}"


def group_fma(code: str, rows: int = 1) -> str:
    """``group_fma``: decode one 16-quad group and FMA it into ``rows`` inputs.

    Bytes become halves through their bit pattern (subnormal, x 2^-24); the
    caller scales the sum back and subtracts ``centre * sum(x)``."""
    sig = "thread const float* xv" if rows == 1 else "thread const half* xv"
    out = [
        "__attribute__((always_inline)) inline void group_fma(uint pv, uint4 c, "
        f"thread const uint* e, {sig}, thread float* a) {{"
    ]
    words = _quartet_words(code) if rows > 1 else None
    if words is None:
        for ql in range(16):
            out.append(
                "  "
                + _quad_fma(
                    code, ql, rows, [f"a[{t * 4 + (ql >> 2)}]" for t in range(rows)]
                )
            )
        out.append("}")
        return "\n".join(out)
    window, fine, step = words
    names = {w: f"w{i}" for i, w in enumerate(window)}
    names.update({w: f"f{i}" for i, w in enumerate(fine)})
    out += [f"  uint {n} = {w};" for w, n in names.items()]
    out += [
        f"  float q{t}_{k} = a[{t * 4 + k}];" for t in range(rows) for k in range(4)
    ]
    out.append("  #pragma clang loop unroll(disable)")
    out.append("  for (int j = 0; j < 4; ++j) {")
    for ql in range(4):
        body = _quad_fma(code, ql, rows, [f"q{t}_0" for t in range(rows)])
        for word, name in names.items():
            body = body.replace(word, name)
        out.append("    " + body)
    moves = [f"w{i} = w{i + 1};" for i in range(len(window) - 1)]
    moves += [f"f{i} = f{i + step};" for i in range(len(fine) - step)]
    for t in range(rows):
        moves.append(
            f"const float r{t} = q{t}_0; q{t}_0 = q{t}_1; q{t}_1 = q{t}_2; "
            f"q{t}_2 = q{t}_3; q{t}_3 = r{t};"
        )
    out.append("    " + " ".join(moves))
    out.append("  }")
    out += [f"  a[{t * 4 + k}] = q{t}_{k};" for t in range(rows) for k in range(4)]
    out.append("}")
    return "\n".join(out)


def threadgroup_centre(code: str) -> float:
    """The centre of the fp16 values ``group_store`` writes (its half groups store
    the bytes themselves)."""
    return CENTRE[code]


def group_to_threadgroup(code: str, row_stride: int) -> str:
    """``group_store``: decode half of one group, chosen by ``h``, into threadgroup
    fp16 values (its bytes), rows ``row_stride`` halves apart."""
    out = [
        "__attribute__((always_inline)) inline void group_store(int h, uint pv, "
        "uint4 c, thread const uint* e, threadgroup half* o) {",
        "  if (h == 0) {",
    ]
    for hh in range(2):
        if hh == 1:
            out.append("  } else {")
        for ql in range(8 * hh, 8 * hh + 8):
            f, i = (ql >> 2) - 2 * hh, 4 * (ql & 3)
            out.append(
                f"    {{ {quad_d(code, ql)} *(threadgroup half4*)(o + {f} * {row_stride} + {i}) "
                "= half4(as_type<uchar4>(d)); }"
            )
    out.append("  }")
    out.append("}")
    return "\n".join(out)


HELPERS = r"""
inline void fwht16(thread float* v) {
    #pragma unroll
    for (int h = 1; h < 16; h <<= 1) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if ((i & h) == 0) {
                const float a = v[i], b = v[i + h];
                v[i] = a + b;
                v[i + h] = a - b;
            }
        }
    }
}

inline uint f2bf(float f) {
    const uint u = as_type<uint>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (u >> 16) | 0x40u;
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}

inline void fwht128_simd(thread float* z, uint lane) {
    float a, b;
    a = z[0]; b = z[1]; z[0] = a + b; z[1] = a - b;
    a = z[2]; b = z[3]; z[2] = a + b; z[3] = a - b;
    a = z[0]; b = z[2]; z[0] = a + b; z[2] = a - b;
    a = z[1]; b = z[3]; z[1] = a + b; z[3] = a - b;
    #pragma unroll
    for (uint dl = 1; dl < 32u; dl <<= 1) {
        const bool up = (lane & dl) != 0u;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float y = simd_shuffle_xor(z[q], dl);
            z[q] = up ? y - z[q] : z[q] + y;
        }
    }
}
"""
