# SPDX-License-Identifier: Apache-2.0
"""Prefill-time trellis matrix multiply (many input rows).

The input rows are rotated once (``ROTATE``: signs, then a normalized
Hadamard of block ``ROT``) into fp16 with per-512-column sums, then a GEMM
decodes each 128 x 32 weight tile into threadgroup fp16 and multiplies it with
simdgroup 8x8 matrices (``GEMM_SIMD``). The epilogue subtracts
``centre * sum(x~)``, applies the row scale, the output Hadamard and the output
signs. Small batches split K and the last threadgroup of a tile sums the splits.

Vendored from oMLX ``omlx/custom_kernels/trellis/gemm.py`` (see this package's
docstring for the commit and licence); the Metal sources are verbatim. Left out: the
M5 tensor-unit paths (``GEMM_NAX``, and ``EXPAND`` / ``UNROTATE``, which decode the
whole matrix for one MLX matmul from 4096 rows on M5 only): the M4 has no tensor unit
and takes the simdgroup kernel, as oMLX does on every non-M5 GPU.
"""

import functools

import mlx.core as mx

from exo.worker.engines.mlx.trellis import codes
from exo.worker.engines.mlx.trellis.gemv import int_input

ROTATE = r"""
    constexpr int T = ROT / 16;
    constexpr int G = ROT / 512;
    threadgroup float xs[ROT];
    threadgroup float csum[T / 32][G];
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int m = int(threadgroup_position_in_grid.x);
    const int b = int(threadgroup_position_in_grid.y);
    const int rb = b * ROT;
    const device uint16_t* xm = (const device uint16_t*)x + size_t(m) * K + rb;
    device half* om = (device half*)y + size_t(m) * K + rb;
    float v[16];
    const device uint4* xp = (const device uint4*)(xm + tid * 16);
    const uint4 p0 = xp[0], p1 = xp[1];
    const uint pw[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
    const uint sbits = (isign[(rb + int(tid) * 16) >> 5] >> ((tid & 1u) * 16u)) & 0xFFFFu;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[2 * j] = as_type<float>((pw[j] & 0xFFFFu) << 16);
        v[2 * j + 1] = as_type<float>(pw[j] & 0xFFFF0000u);
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) v[j] = ((sbits >> j) & 1u) ? -v[j] : v[j];
    fwht16(v);
    #pragma unroll
    for (uint dl = 1; dl < 32u; dl <<= 1) {
        const bool up = (lane & dl) != 0u;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float t = simd_shuffle_xor(v[j], dl);
            v[j] = up ? t - v[j] : v[j] + t;
        }
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) xs[tid * 16 + j] = v[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc = rsqrt(float(ROT));
    float gs[G];
    #pragma unroll
    for (int g = 0; g < G; ++g) gs[g] = 0.0f;
    for (int p = int(tid); p < 512; p += T) {
        float o[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) o[g] = xs[g * 512 + p];
        #pragma unroll
        for (int h = 1; h < G; h <<= 1) {
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                if ((g & h) == 0) {
                    const float a = o[g], c = o[g + h];
                    o[g] = a + c;
                    o[g + h] = a - c;
                }
            }
        }
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            const half hv = half(o[g] * sc);
            om[g * 512 + p] = hv;
            gs[g] += float(hv);
        }
    }
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const float t = simd_sum(gs[g]);
        if (lane == 0) csum[sg][g] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < G) {
        float t = 0.0f;
        for (int q = 0; q < T / 32; ++q) t += csum[q][tid];
        xsumo[m * (K / 512) + b * G + int(tid)] = t;
    }
"""

ROTATE_SMALL = r"""
    constexpr int T = ROT / 16;
    const uint tid = thread_position_in_threadgroup.x;
    const int m = int(threadgroup_position_in_grid.x);
    const int b = int(threadgroup_position_in_grid.y);
    const int rb = b * ROT;
    const device uint16_t* xm = (const device uint16_t*)x + size_t(m) * K + rb;
    device half* om = (device half*)y + size_t(m) * K + rb;
    float v[16];
    const device uint4* xp = (const device uint4*)(xm + tid * 16);
    const uint4 p0 = xp[0], p1 = xp[1];
    const uint pw[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
    const uint sbits = (isign[(rb + int(tid) * 16) >> 5] >> ((tid & 1u) * 16u)) & 0xFFFFu;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[2 * j] = as_type<float>((pw[j] & 0xFFFFu) << 16);
        v[2 * j + 1] = as_type<float>(pw[j] & 0xFFFF0000u);
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) v[j] = ((sbits >> j) & 1u) ? -v[j] : v[j];
    fwht16(v);
    #pragma unroll
    for (uint dl = 1; dl < uint(T); dl <<= 1) {
        const bool up = (tid & dl) != 0u;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float t = simd_shuffle_xor(v[j], dl);
            v[j] = up ? t - v[j] : v[j] + t;
        }
    }
    const float sc = rsqrt(float(ROT));
    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const half hv = half(v[j] * sc);
        om[tid * 16 + j] = hv;
        s += float(hv);
    }
    #pragma unroll
    for (uint dl = 1; dl < uint(T); dl <<= 1) s += simd_shuffle_xor(s, dl);
    if (tid == 0) xsumo[m * (K / ROT) + b] = s;
"""

SPLIT_SUM = r"""
    if (S > 1) {
        threadgroup int* lastf = (threadgroup int*)(smem);
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (thread_position_in_threadgroup.x == 0) {
            const uint old = atomic_fetch_add_explicit((device atomic_uint*)scratch + tile, 1u, memory_order_relaxed);
            lastf[0] = old == uint(S - 1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!lastf[0]) return;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        for (int rr = 0; rr < BM / 4; ++rr) {
            const int row = int(sgid) * (BM / 4) + rr;
            if (row >= MV) break;
            float4 a = float4(0.0f);
            for (int s2 = 0; s2 < S; ++s2)
                a += *(device coherent(device) float4*)(slp + size_t(s2) * (BM * BN) + row * BN + 4 * slid);
            device uint* o = (device uint*)(y + size_t(y_row + row) * N + y_col + 4 * slid);
            o[0] = f2bf(a.x) | (f2bf(a.y) << 16);
            o[1] = f2bf(a.z) | (f2bf(a.w) << 16);
        }
    }
"""

GEMM_SIMD = (
    r"""
    constexpr int BM = 32, BN = 128, BK = 32;
    constexpr int BKP = BK + 8;
    constexpr int W4 = W / 4, NB = W4 - 4;
    #define BWORDG(tp, i, gw) (((const device uint*)((tp) + (4 + ((i) >> 2)) * (gw)))[(i) & 3])
    threadgroup float smem[32 * BN];
    threadgroup half* Ws = (threadgroup half*)smem;
    threadgroup half* As = Ws + BN * BKP;
    threadgroup float* Cs = smem;
    threadgroup float xsr_t[BM];

    const uint lid = thread_position_in_threadgroup.x;
    const uint sgid = simdgroup_index_in_threadgroup;
    const uint slid = thread_index_in_simdgroup;
    const int y_row = int(threadgroup_position_in_grid.y) * BM;
    const int y_col = int(threadgroup_position_in_grid.x) * BN;
    const int split = int(threadgroup_position_in_grid.z);
    const int kbeg = split * (K / S), kend = kbeg + K / S;
    const int MV = int(rows[0]) - y_row;
    const int dh = int(sgid) >> 1;
    const int item = (int(sgid) & 1) * 32 + int(slid);
    const int dtr = item >> 3, dtc = (item >> 2) & 1, dg = item & 3;
    const int R = y_col / 16 + dtr;
    const int tn = 32 * int(sgid);
    const int ar = int(lid) >> 2, ac = (int(lid) & 3) * 8;
    const device half* xg = (const device half*)x + size_t(y_row + ar) * K + ac;

    simdgroup_float8x8 Cf[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) Cf[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int k = kbeg; k < kend; k += BK) {
        const int C = k / 16 + dtc;
        const int gw = (REM > 0 && (C >> 5) == K / 512) ? REM : 32;
        const device uint4* tp = (const device uint4*)w + size_t(R) * (K / 16) * W4 + (C >> 5) * (W4 * 32) + (C & 31);
        const uint4 c = tp[dg * gw];
        const uint pv = NB > 0 ? BWORDG(tp, dg == 0 ? 4 * NB - 1 : NB * dg - 1, gw) : tp[((dg + 3) & 3) * gw].w;
        uint e[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) e[i] = i < NB ? BWORDG(tp, NB * dg + i, gw) : 0u;
        const uint4 av = *(const device uint4*)(xg + k);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        group_store(dh, pv, c, e, Ws + (16 * dtr + 4 * dg + 2 * dh) * BKP + 16 * dtc);
        *(threadgroup uint4*)(As + ar * BKP + ac) = av;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 8) {
            simdgroup_half8x8 Af[4];
            simdgroup_half8x8 Bf[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) simdgroup_load(Af[i], As + (i * 8) * BKP + kk, BKP);
            #pragma unroll
            for (int j = 0; j < 4; ++j) simdgroup_load(Bf[j], Ws + (tn + j * 8) * BKP + kk, BKP, ulong2(0, 0), true);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(Cf[i][j], Af[i], Bf[j], Cf[i][j]);
        }
    }

    const float cen = cf[0];
    const int tile = int(threadgroup_position_in_grid.y) * (N / BN) + int(threadgroup_position_in_grid.x);
    if (int(lid) < BM) {
        float t = 0.0f;
        const device float* xp = xsum + size_t(y_row + int(lid)) * (K / XG);
        for (int bb = kbeg / XG; bb < kend / XG; ++bb) t += xp[bb];
        xsr_t[lid] = t * cen;
    }
    device float* scratch = (device float*)(y + size_t(threadgroups_per_grid.y) * BM * N);
    device float* slp = scratch + ((N / BN) * int(threadgroups_per_grid.y) + 3) / 4 * 4 + (size_t(tile) * S) * (BM * BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) simdgroup_store(Cf[i][j], Cs + (i * 8) * BN + tn + j * 8, BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint sb = (osign[(y_col >> 5) + (slid >> 3)] >> ((4 * slid) & 31)) & 15u;
    for (int rr = 0; rr < 8; ++rr) {
        const int row = int(sgid) * 8 + rr;
        if (row >= MV) break;
        const float4 v = *(threadgroup float4*)(Cs + row * BN + 4 * slid);
        const float xr = xsr_t[row];
        float z[4] = {(v.x - xr) * rs[y_col + 4 * slid], (v.y - xr) * rs[y_col + 4 * slid + 1],
                      (v.z - xr) * rs[y_col + 4 * slid + 2], (v.w - xr) * rs[y_col + 4 * slid + 3]};
        fwht128_simd(z, slid);
        #pragma unroll
        for (int q = 0; q < 4; ++q) z[q] = ((sb >> q) & 1u) ? -z[q] : z[q];
        if (S > 1) {
            device coherent(device) float4* sc4 = (device coherent(device) float4*)(slp + size_t(split) * (BM * BN) + row * BN + 4 * slid);
            *sc4 = float4(z[0], z[1], z[2], z[3]);
        } else {
            device uint* o = (device uint*)(y + size_t(y_row + row) * N + y_col + 4 * slid);
            o[0] = f2bf(z[0]) | (f2bf(z[1]) << 16);
            o[1] = f2bf(z[2]) | (f2bf(z[3]) << 16);
        }
    }
"""
    + SPLIT_SUM
)

_KERNELS: dict[str, "mx.fast.MetalKernel"] = {}
# The simdgroup GEMM's row tile
GEMM_ROWS = 32


def rotate_kernel(small: bool) -> "mx.fast.MetalKernel":
    """``x [M, K]`` (bfloat16 bits) -> its rotation ``x~`` in fp16 and the sums of its
    512-column blocks (of its ROT blocks when ROT is below 512)."""
    key = "rotate_small" if small else "rotate"
    kernel = _KERNELS.get(key)
    if kernel is None:
        kernel = _KERNELS[key] = mx.fast.metal_kernel(
            name=f"exo_trellis_{key}",
            input_names=["x", "isign"],
            output_names=["y", "xsumo"],
            header=codes.HELPERS,
            source=ROTATE_SMALL if small else ROTATE,
        )
    return kernel


def _gemm_kernel(code: str) -> "mx.fast.MetalKernel":
    key = f"gemm_{code}"
    kernel = _KERNELS.get(key)
    if kernel is None:
        kernel = _KERNELS[key] = mx.fast.metal_kernel(
            name=f"exo_trellis_gemm_{code}_simd",
            input_names=["w", "x", "xsum", "rs", "osign", "cf", "rows"],
            output_names=["y"],
            header=codes.HELPERS + codes.group_to_threadgroup(code, 40),
            source=GEMM_SIMD,
        )
    return kernel


@functools.cache
def _splits(k: int, tiles: int) -> int:
    if k % 512:
        return 1
    chunks = k // 512
    best = 1
    for sp in range(1, chunks + 1):
        if chunks % sp:
            continue
        if k // sp < 1024 and tiles * best >= 256:
            break
        best = sp
        if tiles * sp >= 1024:
            break
    return best


class DensePrefill:
    """``x [M, K] bf16 -> y [M, N] bf16`` for any M through one trellis matrix:
    ``words`` (flat, uint32), ``rs`` (row scales with the output Hadamard's
    normalisation), ``isign`` and ``osign`` (flat sign bits)."""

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
        self.code, self.n, self.k, self.rot_in = code, n, k, rot_in
        self.words, self.rs, self.isign, self.osign = words, rs, isign, osign
        self.cf = mx.array([codes.threadgroup_centre(code)], dtype=mx.float32)
        mx.eval(self.cf)

    def rotate(self, x: mx.array) -> tuple[mx.array, mx.array]:
        """``x~`` and its per-512-column sums, padded to whole row tiles."""
        m, ro = x.shape[0], self.rot_in
        mp = (m + GEMM_ROWS - 1) // GEMM_ROWS * GEMM_ROWS
        rotated, sums = rotate_kernel(ro < 512)(
            inputs=[x.view(mx.uint16), self.isign],
            template=[("K", self.k), ("ROT", ro)],
            grid=(m * (ro // 16), self.k // ro, 1),
            threadgroup=(ro // 16, 1, 1),
            output_shapes=[(mp, self.k), (mp * (self.k // min(ro, 512)),)],
            output_dtypes=[mx.float16, mx.float32],
        )
        return rotated, sums

    def __call__(self, x: mx.array) -> mx.array:
        """``x`` bfloat16 [M, K]."""
        m = x.shape[0]
        xr, xs = self.rotate(x)
        mp = xr.shape[0]
        tiles = (mp // GEMM_ROWS) * (self.n // 128)
        s = _splits(self.k, tiles)
        floats = (tiles + 3) // 4 * 4 + tiles * s * GEMM_ROWS * 128 if s > 1 else 0
        (y,) = _gemm_kernel(self.code)(
            inputs=[
                self.words,
                xr,
                xs,
                self.rs,
                self.osign,
                self.cf,
                int_input(m),
            ],
            template=[
                ("N", self.n),
                ("K", self.k),
                ("W", codes.SPEC[self.code].words),
                ("S", s),
                ("BMT", GEMM_ROWS),
                ("REM", self.k // 16 % 32),
                ("XG", min(self.rot_in, 512)),
            ],
            grid=(self.n // 128 * 128, mp // GEMM_ROWS, s),
            threadgroup=(128, 1, 1),
            output_shapes=[(mp + (2 * floats + self.n - 1) // self.n, self.n)],
            output_dtypes=[mx.bfloat16],
            init_value=0 if floats else None,
        )
        return y[:m]
