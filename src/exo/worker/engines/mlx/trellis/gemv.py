# SPDX-License-Identifier: Apache-2.0
"""Decode-time trellis matrix-vector kernels (1 to 4 input rows).

One launch computes ``y = osign * H128(s_row * unit * (q - centre) @ x~)``
with ``x~ = H_rot(isign * x)``: every threadgroup rotates its slice of the
input (Kronecker split of the Hadamard block), decodes 128 output rows x KR
inputs of trellis words, and the last threadgroup of a row block to finish
sums the K splits and applies the row scale, output Hadamard and signs.

Vendored from oMLX ``omlx/custom_kernels/trellis/gemv.py`` (see this package's
docstring for the commit and licence); the Metal sources are verbatim. Left out: the
stacked-siblings launch (``GroupDecode``, ``_PART_OUTPUT``) and ``DenseRows``.
"""

import functools
import math

import mlx.core as mx

from exo.worker.engines.mlx.trellis import codes

ROTATE = r"""
    for (int mt = 0; mt < MT; ++mt) {
        const device uint16_t* xm = (const device uint16_t*)x + size_t(mt) * K;
        {
            float u[PPT];
            const int jl = (int(tid) >> 5) * M8 + int(lane) * PPT;
            #pragma unroll
            for (int r = 0; r < PPT; ++r) u[r] = 0.0f;
            #pragma unroll
            for (int sb = 0; sb < NSB; ++sb) {
                const int j0 = rbase + sb * KR + jl;
                const uint sbits = signs[j0 >> 5] >> (j0 & 31);
                const uint nb = popcount(uint(kh & sb)) & 1u;
                const device uint* xp = (const device uint*)(xm + j0);
                #pragma unroll
                for (int r2 = 0; r2 < PPT / 2; ++r2) {
                    const uint p = xp[r2];
                    const float v0 = as_type<float>(p << 16), v1 = as_type<float>(p & 0xFFFF0000u);
                    u[2 * r2] += (((sbits >> (2 * r2)) & 1u) ^ nb) ? -v0 : v0;
                    u[2 * r2 + 1] += (((sbits >> (2 * r2 + 1)) & 1u) ^ nb) ? -v1 : v1;
                }
            }
            if (tid == 0) xsum_t[mt] = float(KR) * u[0];
            #pragma unroll
            for (int h = 1; h < PPT; h <<= 1) {
                #pragma unroll
                for (int r = 0; r < PPT; ++r) {
                    if ((r & h) == 0) {
                        const float a = u[r], b = u[r + h];
                        u[r] = a + b;
                        u[r + h] = a - b;
                    }
                }
            }
            #pragma unroll
            for (uint dl = 1; dl < 32u; dl <<= 1) {
                const bool up = (lane & dl) != 0u;
                #pragma unroll
                for (int r = 0; r < PPT; ++r) {
                    const float yv = simd_shuffle_xor(u[r], dl);
                    u[r] = up ? yv - u[r] : u[r] + yv;
                }
            }
            #pragma unroll
            for (int r = 0; r < PPT; ++r) xs[jl + r] = u[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int mi = 0; mi < MPT; ++mi) {
            const int m = int(tid) + mi * T;
            if (m < M8) {
                float o[8];
                #pragma unroll
                for (int g = 0; g < 8; ++g) o[g] = xs[g * M8 + m];
                #pragma unroll
                for (int h = 1; h < 8; h <<= 1) {
                    #pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        if ((g & h) == 0) {
                            const float a = o[g], b = o[g + h];
                            o[g] = a + b;
                            o[g + h] = a - b;
                        }
                    }
                }
                #pragma unroll
                for (int g = 0; g < 8; ++g) xh[mt * KR + g * M8 + m] = half(o[g] * (1.0f / 64.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

ROTATE_SMALL = r"""
    for (int mt = 0; mt < MT; ++mt) {
        const device uint16_t* xm = (const device uint16_t*)x + size_t(mt) * K;
        constexpr int VPL = ROT / 32;
        float part = 0.0f;
        for (int b = int(sg); b < KR / ROT; b += T / 32) {
            const int j0 = b * ROT + int(lane) * VPL;
            const uint sbits = signs[j0 >> 5] >> (j0 & 31);
            float u[VPL];
            #pragma unroll
            for (int r = 0; r < VPL; ++r) {
                const float v = as_type<float>(uint(xm[j0 + r]) << 16);
                u[r] = ((sbits >> r) & 1u) ? -v : v;
            }
            part += float(ROT) * u[0];
            #pragma unroll
            for (int h = 1; h < VPL; h <<= 1) {
                #pragma unroll
                for (int r = 0; r < VPL; ++r) {
                    if ((r & h) == 0) {
                        const float a = u[r], b2 = u[r + h];
                        u[r] = a + b2;
                        u[r + h] = a - b2;
                    }
                }
            }
            #pragma unroll
            for (uint dl = 1; dl < 32u; dl <<= 1) {
                const bool up = (lane & dl) != 0u;
                #pragma unroll
                for (int r = 0; r < VPL; ++r) {
                    const float yv = simd_shuffle_xor(u[r], dl);
                    u[r] = up ? yv - u[r] : u[r] + yv;
                }
            }
            #pragma unroll
            for (int r = 0; r < VPL; ++r) xh[mt * KR + j0 + r] = half(u[r] * (1.0f / 64.0f));
        }
        if (lane == 0u) xs[sg] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float t = 0.0f;
            for (int q = 0; q < T / 32; ++q) t += xs[q];
            xsum_t[mt] = t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

PREFETCH = r"""
    const int gw0 = (REM > 0 && MI == 1) ? REM : 32;
    const bool live0 = gw0 == 32 || int(lane) < REM;
    uint4 cn = live0 ? tbase[0] : uint4(0u);
    uint pn = live0 ? BWORDG(tbase, 4 * NB - 1, gw0) : 0u;
    uint en[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) en[i] = (live0 && i < NB) ? BWORDG(tbase, i, gw0) : 0u;
"""

NEXT_GROUP = r"""
        const uint4 c = cn;
        const uint pv = pn;
        uint e[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) e[i] = en[i];
        if (it + 1 < 4 * MI) {
            const int g1 = (it + 1) / MI, m1 = (it + 1) % MI;
            const int gw = (REM > 0 && m1 == MI - 1) ? REM : 32;
            const bool live1 = gw == 32 || int(lane) < REM;
            const device uint4* tp = tbase + m1 * (W4 * 32);
            cn = live1 ? tp[g1 * gw] : uint4(0u);
            pn = !live1 ? 0u : NB > 0 ? BWORDG(tp, g1 == 0 ? 4 * NB - 1 : NB * g1 - 1, gw) : tp[((g1 + 3) & 3) * gw].w;
            #pragma unroll
            for (int i = 0; i < 8; ++i) en[i] = (live1 && i < NB) ? BWORDG(tp, NB * g1 + i, gw) : 0u;
        }
"""

REDUCE_QUADS = r"""
                float r2[2];
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const float sd = g4 ? a4[ACC + i] : a4[ACC + i + 2];
                    const float kp = g4 ? a4[ACC + i + 2] : a4[ACC + i];
                    r2[i] = kp + simd_shuffle_xor(sd, 16);
                }
                float r1 = (g3 ? r2[1] : r2[0]) + simd_shuffle_xor(g3 ? r2[0] : r2[1], 8);
                r1 += simd_shuffle_xor(r1, 4);
                r1 += simd_shuffle_xor(r1, 2);
                r1 += simd_shuffle_xor(r1, 1);
                if ((lane & 7u) == 0u) zp[ZROW * ROWS + tr * 16 + 4 * g + int((lane >> 3) & 3u)] = r1;
                a4[ACC] = 0.0f; a4[ACC + 1] = 0.0f; a4[ACC + 2] = 0.0f; a4[ACC + 3] = 0.0f;
"""

MAIN_1 = (
    r"""
    float a4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool g4 = (lane & 16u) != 0u, g3 = (lane & 8u) != 0u;
    for (int it = 0; it < 4 * MI; ++it) {
        const int g = it / MI, m = it % MI;
"""
    + NEXT_GROUP
    + r"""
        if (REM == 0 || m != MI - 1 || int(lane) < REM) {
            const threadgroup uint4* xq = (const threadgroup uint4*)(xh + 16 * (32 * m + int(lane)));
            const uint4 h0 = xq[0], h1 = xq[1];
            const uint hw[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
            float xv[16];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const half2 hv = as_type<half2>(hw[j]);
                xv[2 * j] = float(hv.x);
                xv[2 * j + 1] = float(hv.y);
            }
            group_fma(pv, c, e, xv, a4);
        }
        if (m == MI - 1) {
"""
    + REDUCE_QUADS.replace("ACC", "0").replace("ZROW", "0")
    + r"""
        }
    }
"""
)

MAIN_M = (
    r"""
    float a4[MT * 4];
    #pragma unroll
    for (int i = 0; i < MT * 4; ++i) a4[i] = 0.0f;
    const bool g4 = (lane & 16u) != 0u, g3 = (lane & 8u) != 0u;
    for (int it = 0; it < 4 * MI; ++it) {
        const int g = it / MI, m = it % MI;
"""
    + NEXT_GROUP
    + r"""
        if (REM == 0 || m != MI - 1 || int(lane) < REM) {
            const int cc = 32 * m + int(lane);
            half xv[MT * 16];
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const threadgroup uint4* xq = (const threadgroup uint4*)(xh + mt * KR + 16 * cc);
                const uint4 h0 = xq[0], h1 = xq[1];
                const uint hw[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const half2 hv = as_type<half2>(hw[j]);
                    xv[mt * 16 + 2 * j] = hv.x;
                    xv[mt * 16 + 2 * j + 1] = hv.y;
                }
            }
            group_fma(pv, c, e, xv, a4);
        }
        if (m == MI - 1) {
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
"""
    + REDUCE_QUADS.replace("ACC", "mt * 4").replace("ZROW", "mt")
    + r"""
            }
        }
    }
"""
)

SOURCE = r"""
    constexpr int T = 256;
    constexpr int TR = 8;
    constexpr int ROWS = 128;
    constexpr int NSPLIT = K / KR;
    constexpr int NBLK4 = (N / ROWS + 3) / 4 * 4;
    constexpr int MI = (KR + 511) / 512;
    constexpr int W4 = W / 4;
    constexpr int NB = W4 - 4;
    constexpr int PPT = KR / 256;
    constexpr int NSB = ROT / KR;
    constexpr int M8 = KR / 8;
    constexpr int MPT = (M8 + T - 1) / T;
    #define BWORDG(tp, i, gw) (((const device uint*)((tp) + (4 + ((i) >> 2)) * (gw)))[(i) & 3])
    device float* scratch = (device float*)(y + MT * N);
    threadgroup float xs[KR];
    threadgroup half xh[MT * KR];
    threadgroup float zp[MT * ROWS];
    threadgroup float xsum_t[MT];

    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int tg = int(threadgroup_position_in_grid.x);
    const int blk = tg / NSPLIT, split = tg % NSPLIT;
    const int k0 = split * KR;
    const int rbase = (k0 / ROT) * ROT;
    const int kh = (k0 - rbase) / KR;
    const int tr = int(sg);
    const int R = blk * TR + tr;
    const device uint4* tbase = (const device uint4*)w + size_t(R) * (K / 16) * W4 + (k0 >> 9) * (W4 * 32) + lane;
PREFETCH
ROTATE
MAIN
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) return;
    const int rb = 4 * int(lane);
    float z[MT * 4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) z[mt * 4 + q] = 64.0f * zp[mt * ROWS + rb + q] * 16777216.0f - CENTRE * xsum_t[mt];
    }
    if (NSPLIT > 1) {
        device coherent(device) float4* slc =
            (device coherent(device) float4*)(scratch + NBLK4 + (size_t(blk) * NSPLIT) * (MT * ROWS) + rb);
        device atomic_uint* ct = (device atomic_uint*)scratch;
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt)
            slc[(size_t(split) * MT + mt) * 32] = float4(z[mt * 4], z[mt * 4 + 1], z[mt * 4 + 2], z[mt * 4 + 3]);
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        simdgroup_barrier(mem_flags::mem_device);
        uint old = 0u;
        if (lane == 0u) old = atomic_fetch_add_explicit(ct + blk, 1u, memory_order_relaxed);
        old = simd_broadcast(old, 0);
        if (old != uint(NSPLIT - 1)) return;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            float4 acc = float4(0.0f);
            for (int s2 = 0; s2 < NSPLIT; ++s2) acc += slc[(size_t(s2) * MT + mt) * 32];
            z[mt * 4] = acc.x; z[mt * 4 + 1] = acc.y; z[mt * 4 + 2] = acc.z; z[mt * 4 + 3] = acc.w;
        }
    }
    const int row0 = blk * ROWS + rb;
    const uint sbo = (signs[K / 32 + (row0 >> 5)] >> (row0 & 31)) & 15u;
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        float zz[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) zz[q] = z[mt * 4 + q] * rs[row0 + q];
        fwht128_simd(zz, lane);
        #pragma unroll
        for (int q = 0; q < 4; ++q) zz[q] = ((sbo >> q) & 1u) ? -zz[q] : zz[q];
        device uint* o = (device uint*)(y + size_t(mt) * N + row0);
        o[0] = f2bf(zz[0]) | (f2bf(zz[1]) << 16);
        o[1] = f2bf(zz[2]) | (f2bf(zz[3]) << 16);
    }
"""

MAX_ROWS = 4
_KERNELS: dict[tuple[str, int, bool], "mx.fast.MetalKernel"] = {}


def _kernel(code: str, rows: int, small: bool) -> "mx.fast.MetalKernel":
    key = (code, rows, small)
    kernel = _KERNELS.get(key)
    if kernel is None:
        main = MAIN_1 if rows == 1 else MAIN_M
        source = (
            SOURCE.replace("PREFETCH", PREFETCH)
            .replace("ROTATE", ROTATE_SMALL if small else ROTATE)
            .replace("MAIN", main)
            .replace("CENTRE", codes.centre_literal(code))
        )
        kernel = _KERNELS[key] = mx.fast.metal_kernel(
            name=f"exo_trellis_gemv_{code}_m{rows}{'_s' if small else ''}",
            input_names=["w", "x", "signs", "rs"],
            output_names=["y"],
            header=codes.HELPERS + codes.group_fma(code, rows),
            source=source,
        )
    return kernel


def row_scales(rscale: mx.array, rot_in: int, rot_out: int) -> mx.array:
    """The row scales as the kernels take them: float32, with the normalisation of the
    input and output Hadamard blocks folded in."""
    rs = rscale.astype(mx.float32) * (1 / math.sqrt(rot_in) / math.sqrt(rot_out))
    mx.eval(rs)
    return rs


@functools.lru_cache(maxsize=4096)
def int_input(*values: int) -> mx.array:
    """A small int32 kernel input holding ``values``, made once per value tuple."""
    a = mx.array(values, dtype=mx.int32)
    mx.eval(a)
    return a


def decode_supports(n: int, k: int, rot_in: int) -> bool:
    """Whether DenseDecode takes an [n, k] matrix with input rotation ``rot_in``."""
    return not (
        n % 128
        or k % 128
        or k % rot_in
        or rot_in & (rot_in - 1)
        or not 128 <= rot_in <= 4096
        or (k % 512 == 0 and rot_in < 512)
        or (k % 512 and k > 2560)
    )


class DenseDecode:
    """``x [..., K] bf16 -> y [..., N] bf16`` for at most 4 rows through one trellis
    matrix: ``words`` (flat, uint32), ``rs`` (row_scales), ``isign`` and ``osign``
    (flat sign bits)."""

    def __init__(
        self,
        code: str,
        n: int,
        k: int,
        words: mx.array,
        rs: mx.array,
        isign: mx.array,
        osign: mx.array,
        rot_in: int,
    ):
        if not decode_supports(n, k, rot_in):
            raise ValueError(
                f"trellis decode needs N % 128 == 0, K % 128 == 0 (below 2560 when "
                f"K % 512 != 0) and a power-of-two input rotation of 128..4096 "
                f"dividing K (512 and up when it can), got [{n}, {k}] rot {rot_in}"
            )
        self.code, self.n, self.k, self.rot_in = code, n, k, rot_in
        self.kr = k if k % 512 else min(2048 if k >= 8192 else 1024, rot_in)
        self.words, self.rs = words, rs
        self.signs = mx.concatenate([isign, osign])
        mx.eval(self.signs)
        self._plans: dict[
            int,
            tuple[
                "mx.fast.MetalKernel",
                list[tuple[str, int | bool | mx.Dtype]],
                tuple[int, int, int],
                int,
            ],
        ] = {}

    def _plan(
        self, rows: int
    ) -> tuple[
        "mx.fast.MetalKernel",
        list[tuple[str, int | bool | mx.Dtype]],
        tuple[int, int, int],
        int,
    ]:
        plan = self._plans.get(rows)
        if plan is None:
            nblk, nsplit = self.n // 128, self.k // self.kr
            plan = self._plans[rows] = (
                _kernel(self.code, rows, self.rot_in < 512),
                [
                    ("N", self.n),
                    ("K", self.k),
                    ("KR", self.kr),
                    ("ROT", self.rot_in),
                    ("REM", self.k // 16 % 32),
                    ("W", codes.SPEC[self.code].words),
                    ("MT", rows),
                    ("N0", self.n),
                    ("N1", 0),
                    ("N2", 0),
                ],
                (nblk * nsplit * 256, 1, 1),
                (nblk + 3) // 4 * 4 + nblk * nsplit * rows * 128 if nsplit > 1 else 0,
            )
        return plan

    def __call__(self, x: mx.array) -> mx.array:
        """``x`` bfloat16, 1 to MAX_ROWS rows of K."""
        rows = x.size // self.k
        kernel, template, grid, floats = self._plan(rows)
        (out,) = kernel(
            inputs=[self.words, x, self.signs, self.rs],
            template=template,
            grid=grid,
            threadgroup=(256, 1, 1),
            output_shapes=[(rows * self.n + 2 * floats,)],
            output_dtypes=[mx.bfloat16],
            init_value=0 if floats else None,
        )
        return mx.as_strided(out, (*x.shape[:-1], self.n), offset=0)
