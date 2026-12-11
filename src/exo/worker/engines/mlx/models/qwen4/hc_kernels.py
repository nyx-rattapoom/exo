# SPDX-License-Identifier: Apache-2.0
"""Metal kernels for Qwen4's hyper-connections (HC) at decode: each HC's stream norm,
down/inject projections with their activations, and up projection with the stream mix in
two or three launches instead of the plain path's many small ops.

Every token runs about 120 HC modules (two per layer and the final mixer; the MTP head
adds three), each a chain of five to seven dependent launches on rows of a few thousand
elements: launch and graph-building cost, not arithmetic. For short inputs (decode and
the MTP verify steps; at most ``fast_rows()`` rows, 4 on the M4; prefill chunks keep the
plain path):

- ``fused_mix``: the stream norm (with the previous block's pending residual write
  ``hyper + block_out * inject`` folded in, ``write``), the per-slice down and inject sums,
  then the slice combine, activations, up projection and stream mix. Two launches
  (``_NDN_SOURCE`` / ``_U2_SOURCE``) or three (``_N_SOURCE`` or ``_WN_SOURCE``,
  ``_D_SOURCE``, ``_U_SOURCE``), whichever is faster for the rows on this GPU; both give
  the same bits. It needs four streams, a bfloat16 or float16 input, an ``hc_norm`` gain
  and projection scales in that dtype, and affine group-size-32/64 4/5/6/8-bit
  projections (the production oQ4e checkpoint's are 8-bit, group 64).
- ``hybrid_projection``: one launch for a one-row HC's down and inject projections (raw
  outputs, MLX's ``qmv_fast`` traversal), for the compiled one-token path below.
- The plain one-token path compiled with ``mx.compile`` (``qwen4_exp.GatedResidual``), for
  a one-row HC the fused kernels don't take.

Numerics. The norm statistic, the projection sums and the epilogues (silu, sigmoid, the
mean over streams) are float32 in one pass, where the plain path rounds each op's output to
the 16-bit dtype; the outputs differ from it by a few 16-bit ulps (see the tests). The
pending residual write rounds exactly as the plain multiply and add do, so the residual
streams themselves are the same bits.

Failures. Each kernel specialization is compiled and run once on zeros, apart from the
model's graph, the first time it is needed; one that fails is not used again in this
process and its HC takes the plain path (logged once). A layout the kernels don't take is
logged once too. ``EXO_QWEN4_HC_KERNELS=0`` turns all of this off: every HC runs the plain
ops exactly as before.

Provenance: the Metal sources and their launch geometry are oMLX's
``omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/hc_fused.py``
(decode kernels) and ``hc_projection.py`` (one-dispatch projection) at jundot/omlx
``020e17c5b327fd263f30bf9251e6922b940ae366`` (Apache-2.0, Copyright 2025 oMLX
contributors), as vendored by unslothai/unsloth#21846; the per-HC ``mx.compile`` follows
that tree's ``language.py`` (``compile_hyper_connections``). Left out: the prefill kernels
(``prefill_forward``, ``_TI_SOURCE``), the tensor-unit (NAX, M5-only) paths and the dense
(unquantized) path. Local changes: typed Python around the kernels, launches on the
current GPU stream, and one validation run on zeros per specialization instead of
evaluating the model's own outputs.

``_QMV_HEADER`` and ``_PROJECTION_SOURCE`` follow MLX 0.32.4
(``mlx/backend/metal/kernels/quantized.h``). MLX is Copyright © 2023 Apple Inc. and
licensed under the MIT License:

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import functools
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import cast

import mlx.core as mx
import mlx.nn as nn

HC_KERNELS_ENV = "EXO_QWEN4_HC_KERNELS"


def hc_kernels_from_env(value: str | None) -> bool:
    """EXO_QWEN4_HC_KERNELS: on unless "0", "false", "no" or "off"."""
    return (value or "1").strip().lower() not in ("0", "false", "no", "off")


ENABLED = hc_kernels_from_env(os.environ.get(HC_KERNELS_ENV))

# The kernels take up to 16 rows. On the M4 (measured, a chain of the production model's
# 81 HCs) they pay up to 4 rows: -27 % at 1 row, -15 % at 2, -13 % at 3, -5 % at 4, even
# at 6 and slower from 8 (16 rows: +58 %), as each row's threadgroups read the weights
# again. So rows above _FAST_ROWS (4; oMLX's 16 on the M5 class, which it tuned for) run
# the plain ops: decode (1 row) and the MTP verify steps (2 or 3) take the kernels.
MAX_ROWS = 16
_FAST_ROWS_OTHER = 4
_GROUP_SIZES = (32, 64)
_SUPPORTED_BITS = (4, 5, 6, 8)
_DTYPES = (mx.bfloat16, mx.float16)
# The one-dispatch projection's traversal: whole 512-element blocks per lane pass.
_WIDEST_QMV_BLOCK = 512


# ----------------------------------------------------------------------- Metal sources
# Verbatim from oMLX (see the module docstring); only the kernel names are exo's.

# hc_projection.py's _HEADER: MLX's qmv_fast vector load and quantized dot.
_QMV_HEADER = r"""
using namespace metal;

template <int bits>
inline constexpr short hc_pack_factor() {
    return bits == 5 ? 8 : (bits == 6 ? 4 : 32 / bits);
}

template <int bits>
inline constexpr short hc_bytes_per_pack() {
    constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;
    return power_of_2_bits ? 4 : (bits == 5 ? 5 : 3);
}

template <typename T, int N, int bits>
inline float hc_load_vector(const device T* x, thread float* xt) {
    float sum = 0.0f;
    if (bits == 4) {
        for (int i = 0; i < N; i += 4) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
            xt[i] = x[i];
            xt[i + 1] = x[i + 1] / 16.0f;
            xt[i + 2] = x[i + 2] / 256.0f;
            xt[i + 3] = x[i + 3] / 4096.0f;
        }
    } else if (bits == 5) {
        for (int i = 0; i < N; i += 8) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3])
                + float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
            xt[i] = x[i];
            xt[i + 1] = x[i + 1] / 32.0f;
            xt[i + 2] = x[i + 2] / 4.0f;
            xt[i + 3] = x[i + 3] / 128.0f;
            xt[i + 4] = x[i + 4] / 16.0f;
            xt[i + 5] = x[i + 5] / 2.0f;
            xt[i + 6] = x[i + 6] / 64.0f;
            xt[i + 7] = x[i + 7] / 8.0f;
        }
    } else if (bits == 6) {
        for (int i = 0; i < N; i += 4) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
            xt[i] = x[i];
            xt[i + 1] = x[i + 1] / 64.0f;
            xt[i + 2] = x[i + 2] / 16.0f;
            xt[i + 3] = x[i + 3] / 4.0f;
        }
    } else if (bits == 8) {
        for (int i = 0; i < N; ++i) {
            sum += x[i];
            xt[i] = x[i];
        }
    }
    return sum;
}

template <int N, int bits>
inline float hc_qdot(
    const device uint8_t* w,
    const thread float* xt,
    float scale,
    float bias,
    float sum) {
    float accum = 0.0f;
    if (bits == 4) {
        const device uint16_t* ws = (const device uint16_t*)w;
        for (int i = 0; i < N / 4; ++i) {
            accum +=
                (xt[4 * i] * (ws[i] & 0x000f)
                 + xt[4 * i + 1] * (ws[i] & 0x00f0)
                 + xt[4 * i + 2] * (ws[i] & 0x0f00)
                 + xt[4 * i + 3] * (ws[i] & 0xf000));
        }
    } else if (bits == 5) {
        for (int i = 0; i < N / 8; ++i) {
            xt += 8 * i;
            w += 5 * i;
            accum += (w[0] & 0x1f) * xt[0];
            accum += (w[0] & 0xe0) * xt[1];
            accum += (w[1] & 0x3) * (xt[1] * 256.0f);
            accum += (w[1] & 0x7c) * xt[2];
            accum += (w[1] & 0x80) * xt[3];
            accum += (w[2] & 0xf) * (xt[3] * 256.0f);
            accum += (w[2] & 0xf0) * xt[4];
            accum += (w[3] & 0x1) * (xt[4] * 256.0f);
            accum += (w[3] & 0x3e) * xt[5];
            accum += (w[3] & 0xc0) * xt[6];
            accum += (w[4] & 0x7) * (xt[6] * 256.0f);
            accum += (w[4] & 0xf8) * xt[7];
        }
    } else if (bits == 6) {
        for (int i = 0; i < N / 4; ++i) {
            xt += 4 * i;
            w += 3 * i;
            accum += (w[0] & 0x3f) * xt[0];
            accum += (w[0] & 0xc0) * xt[1];
            accum += (w[1] & 0x0f) * (xt[1] * 256.0f);
            accum += (w[1] & 0xf0) * xt[2];
            accum += (w[2] & 0x03) * (xt[2] * 256.0f);
            accum += (w[2] & 0xfc) * xt[3];
        }
    } else if (bits == 8) {
        for (int i = 0; i < N; ++i) accum += xt[i] * w[i];
    }
    return scale * accum + sum * bias;
}

"""

# hc_projection.py's _SOURCE: down rows (threadgroups below ROWS / 8) and the four inject
# rows (the last threadgroup), each MLX's qmv_fast traversal.
_PROJECTION_SOURCE = r"""
    const uint tg = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    constexpr int PF = hc_pack_factor<BITS>();
    constexpr int BP = hc_bytes_per_pack<BITS>();
    constexpr int GROUPS = K / GS;
    constexpr int ROW_BYTES = K * BP / PF;

    if (tg < ROWS / 8) {
        constexpr int PPT = 2;
        constexpr int VPT = PF * PPT;
        constexpr int BLOCK = VPT * 32;
        constexpr int SCALE_STEP = GS / VPT;
        const int out_row = int(tg) * 8 + int(sg) * 4;
        const device uint8_t* wp = (const device uint8_t*)down_w
            + out_row * ROW_BYTES + int(lane) * PPT * BP;
        const device T* sp = down_s + out_row * GROUPS
            + int(lane) / SCALE_STEP;
        const device T* bp = down_b + out_row * GROUPS
            + int(lane) / SCALE_STEP;
        const device T* xp = x + int(lane) * VPT;
        float result[4] = {0.0f};
        float xv[VPT];
        for (int k = 0; k < K; k += BLOCK) {
            float sum = hc_load_vector<T, VPT, BITS>(xp, xv);
            for (int row = 0; row < 4; ++row) {
                result[row] += hc_qdot<VPT, BITS>(
                    wp + row * ROW_BYTES,
                    xv,
                    float(sp[row * GROUPS]),
                    float(bp[row * GROUPS]),
                    sum);
            }
            wp += BLOCK * BP / PF;
            sp += BLOCK / GS;
            bp += BLOCK / GS;
            xp += BLOCK;
        }
        for (int row = 0; row < 4; ++row) {
            result[row] = simd_sum(result[row]);
            if (lane == 0) combined[out_row + row] = T(result[row]);
        }
        return;
    }

    if (sg != 0) return;
    constexpr int PPT = 2;
    constexpr int VPT = PF * PPT;
    constexpr int BLOCK = VPT * 32;
    constexpr int SCALE_STEP = GS / VPT;
    const device uint8_t* wp = (const device uint8_t*)inject_w
        + int(lane) * PPT * BP;
    const device T* sp = inject_s + int(lane) / SCALE_STEP;
    const device T* bp = inject_b + int(lane) / SCALE_STEP;
    const device T* xp = x + int(lane) * VPT;
    float result[4] = {0.0f};
    float xv[VPT];
    for (int k = 0; k < K; k += BLOCK) {
        float sum = hc_load_vector<T, VPT, BITS>(xp, xv);
        for (int row = 0; row < 4; ++row) {
            result[row] += hc_qdot<VPT, BITS>(
                wp + row * ROW_BYTES,
                xv,
                float(sp[row * GROUPS]),
                float(bp[row * GROUPS]),
                sum);
        }
        wp += BLOCK * BP / PF;
        sp += BLOCK / GS;
        bp += BLOCK / GS;
        xp += BLOCK;
    }
    for (int row = 0; row < 4; ++row) {
        result[row] = simd_sum(result[row]);
        if (lane == 0) combined[ROWS + row] = T(result[row]);
    }
"""

# hc_load_vector for a threadgroup-staged vector; same arithmetic as the device form.
_TG_HEADER = r"""
template <typename T, int N, int bits>
inline float hc_load_vector_tg(const threadgroup T* x, thread float* xt) {
    float sum = 0.0f;
    if (bits == 4) {
        for (int i = 0; i < N; i += 4) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
            xt[i] = x[i];
            xt[i + 1] = x[i + 1] / 16.0f;
            xt[i + 2] = x[i + 2] / 256.0f;
            xt[i + 3] = x[i + 3] / 4096.0f;
        }
    } else if (bits == 5) {
        for (int i = 0; i < N; i += 8) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3])
                + float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
            xt[i] = x[i];
            xt[i + 1] = x[i + 1] / 32.0f;
            xt[i + 2] = x[i + 2] / 4.0f;
            xt[i + 3] = x[i + 3] / 128.0f;
            xt[i + 4] = x[i + 4] / 16.0f;
            xt[i + 5] = x[i + 5] / 2.0f;
            xt[i + 6] = x[i + 6] / 64.0f;
            xt[i + 7] = x[i + 7] / 8.0f;
        }
    } else if (bits == 6) {
        for (int i = 0; i < N; i += 4) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
            xt[i] = x[i];
            xt[i + 1] = x[i + 1] / 64.0f;
            xt[i + 2] = x[i + 2] / 16.0f;
            xt[i + 3] = x[i + 3] / 4.0f;
        }
    } else if (bits == 8) {
        for (int i = 0; i < N; ++i) {
            sum += x[i];
            xt[i] = x[i];
        }
    }
    return sum;
}
"""

# Three-launch decode: the stream norm (fast rsqrt, as the decode norm rounds)...
_N_SOURCE = r"""
    const uint row = threadgroup_position_in_grid.z;
    const uint s = threadgroup_position_in_grid.y;
    const uint t = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    threadgroup float part[8];
    constexpr int PER = (H + 255) / 256;
    const device T* xp = x + (size_t)row * K + (size_t)s * H;
    const device T* wp = w + (size_t)s * H;
    device T* op = xn + (size_t)row * K + (size_t)s * H;
    float v[PER];
    float ss = 0.0f;
    for (int i = 0; i < PER; ++i) {
        const int k = t + i * 256;
        v[i] = (k < H) ? float(xp[k]) : 0.0f;
        ss += v[i] * v[i];
    }
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float inv = metal::rsqrt(tot / float(H) + eps[0]);
    for (int i = 0; i < PER; ++i) {
        const int k = t + i * 256;
        if (k < H) op[k] = T(v[i] * inv * (1.0f + float(wp[k])));
    }
"""

# ... the down rows (silu(sum / HC)) and the inject rows (2 * sigmoid(sum / HC)) ...
_D_SOURCE = r"""
    const uint tg = threadgroup_position_in_grid.y;
    const uint row = threadgroup_position_in_grid.z;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    constexpr int KS = 4;
    constexpr int SLICE = K / KS;
    constexpr int GROUPS = K / GS_D;
    threadgroup float part[KS][8];
    const device T* x = xn + (size_t)row * K;
    const int rg = int(sg & 1);
    const int ks = int(sg >> 1);
    if (tg < R / 8) {
        constexpr int PF = hc_pack_factor<BITS_D>();
        constexpr int BP = hc_bytes_per_pack<BITS_D>();
        constexpr int ROW_BYTES = K * BP / PF;
        constexpr int PPT = 2;
        constexpr int VPT = PF * PPT;
        constexpr int BLOCK = VPT * 32;
        constexpr int SCALE_STEP = GS_D / VPT;
        const int out_row = int(tg) * 8 + rg * 4;
        const device uint8_t* wp = (const device uint8_t*)down_w
            + out_row * ROW_BYTES + ks * (SLICE * BP / PF) + int(lane) * PPT * BP;
        const device T* sp = down_s + out_row * GROUPS + ks * (SLICE / GS_D)
            + int(lane) / SCALE_STEP;
        const device T* bp = down_b + out_row * GROUPS + ks * (SLICE / GS_D)
            + int(lane) / SCALE_STEP;
        const device T* xp = x + ks * SLICE + int(lane) * VPT;
        float result[4] = {0.0f};
        float xv[VPT];
        constexpr int TAIL = SLICE % BLOCK;
        for (int k = 0; k < SLICE - TAIL; k += BLOCK) {
            float sum = hc_load_vector<T, VPT, BITS_D>(xp, xv);
            for (int r = 0; r < 4; ++r) {
                result[r] += hc_qdot<VPT, BITS_D>(
                    wp + r * ROW_BYTES, xv,
                    float(sp[r * GROUPS]), float(bp[r * GROUPS]), sum);
            }
            wp += BLOCK * BP / PF;
            sp += BLOCK / GS_D;
            bp += BLOCK / GS_D;
            xp += BLOCK;
        }
        // Load only lanes inside the tail; all lanes must join simd_sum.
        if (TAIL > 0 && int(lane) * VPT < TAIL) {
            float sum = hc_load_vector<T, VPT, BITS_D>(xp, xv);
            for (int r = 0; r < 4; ++r) {
                result[r] += hc_qdot<VPT, BITS_D>(
                    wp + r * ROW_BYTES, xv,
                    float(sp[r * GROUPS]), float(bp[r * GROUPS]), sum);
            }
        }
        for (int r = 0; r < 4; ++r) {
            float v = simd_sum(result[r]);
            if (lane == 0) part[ks][rg * 4 + r] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 2 && lane < 4) {
            const int r = int(lane);
            float v = part[0][sg * 4 + r] + part[1][sg * 4 + r]
                + part[2][sg * 4 + r] + part[3][sg * 4 + r];
            v = v / float(HC);
            act[(size_t)row * R + int(tg) * 8 + int(sg) * 4 + r]
                = T(v / (1.0f + metal::exp(-v)));
        }
        return;
    }
    if (INJ == 0 || rg != 0) return;
    {
        constexpr int PF = hc_pack_factor<BITS_I>();
        constexpr int BP = hc_bytes_per_pack<BITS_I>();
        constexpr int ROW_BYTES = K * BP / PF;
        constexpr int PPT = 1;
        constexpr int VPT = PF;
        constexpr int BLOCK = VPT * 32;
        constexpr int GROUPS_I = K / GS_I;
        constexpr int SCALE_STEP = GS_I / VPT;
        const device uint8_t* wp = (const device uint8_t*)inject_w
            + ks * (SLICE * BP / PF) + int(lane) * BP;
        const device T* sp = inject_s + ks * (SLICE / GS_I) + int(lane) / SCALE_STEP;
        const device T* bp = inject_b + ks * (SLICE / GS_I) + int(lane) / SCALE_STEP;
        const device T* xp = x + ks * SLICE + int(lane) * VPT;
        float result[HC] = {0.0f};
        float xv[VPT];
        constexpr int TAIL = SLICE % BLOCK;
        for (int k = 0; k < SLICE - TAIL; k += BLOCK) {
            float sum = hc_load_vector<T, VPT, BITS_I>(xp, xv);
            for (int r = 0; r < HC; ++r) {
                result[r] += hc_qdot<VPT, BITS_I>(
                    wp + r * ROW_BYTES, xv,
                    float(sp[r * GROUPS_I]), float(bp[r * GROUPS_I]), sum);
            }
            wp += BLOCK * BP / PF;
            sp += BLOCK / GS_I;
            bp += BLOCK / GS_I;
            xp += BLOCK;
        }
        if (TAIL > 0 && int(lane) * VPT < TAIL) {
            float sum = hc_load_vector<T, VPT, BITS_I>(xp, xv);
            for (int r = 0; r < HC; ++r) {
                result[r] += hc_qdot<VPT, BITS_I>(
                    wp + r * ROW_BYTES, xv,
                    float(sp[r * GROUPS_I]), float(bp[r * GROUPS_I]), sum);
            }
        }
        for (int r = 0; r < HC; ++r) {
            float v = simd_sum(result[r]);
            if (lane == 0) part[ks][r] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && lane < HC) {
            const int r = int(lane);
            float v = part[0][r] + part[1][r] + part[2][r] + part[3][r];
            v = v / float(HC);
            inj[(size_t)row * HC + r] = T(2.0f / (1.0f + metal::exp(-v)));
        }
    }
"""

# ... and the up rows (sigmoid gate) times the normed streams, averaged over the streams.
_U_SOURCE = r"""
    const uint g = threadgroup_position_in_grid.y;
    const uint t = thread_index_in_threadgroup;
    const int h = int(g) * 64 + int(t >> 2);
    const int s = int(t & 3);
    const int n = s * H + h;
    constexpr int PF = hc_pack_factor<BITS_U>();
    constexpr int BP = hc_bytes_per_pack<BITS_U>();
    constexpr int ROW_BYTES = R * BP / PF;
    constexpr int GROUPS_R = R / GS_U;
    constexpr int CH = 2 * PF;
    constexpr int CPG = GS_U / CH;
    const device uint8_t* w = (const device uint8_t*)up_w + (size_t)n * ROW_BYTES;
    const device T* sp = up_s + (size_t)n * GROUPS_R;
    const device T* bp = up_b + (size_t)n * GROUPS_R;
    float xv[CH];
    const int r = threadgroup_position_in_grid.z;
    const device T* a = act + (size_t)r * R;
    float acc = 0.0f;
    for (int gq = 0; gq < GROUPS_R; ++gq) {
        const float sc = float(sp[gq]);
        const float bi = float(bp[gq]);
        for (int c = 0; c < CPG; ++c) {
            const int e = gq * GS_U + c * CH;
            float sum = hc_load_vector<T, CH, BITS_U>(a + e, xv);
            acc += hc_qdot<CH, BITS_U>(w + e * BP / PF, xv, sc, bi, sum);
        }
    }
    float gate = 1.0f / (1.0f + metal::exp(-acc));
    float v = gate * float(xn[(size_t)r * K + n]);
    v += simd_shuffle_down(v, 1);
    v += simd_shuffle_down(v, 2);
    if (s == 0) mixed[(size_t)r * H + h] = T(v / float(HC));
"""

# Two-launch decode, bit-identical to the three launches. With four streams the down
# projection's K slice ks is stream ks, so the stream norm folds into the down launch: one
# 256-thread threadgroup per (row group g, slice ks) normalizes only its own stream (and
# applies the pending write), then its simdgroups run the down rows of slice ks; the extra
# row group g = R / (8 * RPS) runs the inject rows. Each simd_sum goes to
# parts[row][ks][out], and threadgroup (g, ks) stores strip g of stream ks.
_NDN_SOURCE_TEMPLATE = r"""
    const uint gy = threadgroup_position_in_grid.y;
    const uint row = threadgroup_position_in_grid.z;
    const uint t = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint s = gy & 3;
    const uint g = gy >> 2;
    constexpr int PER = (H + 255) / 256;
    constexpr int KS = 4;
    constexpr int SLICE = K / KS;
    constexpr int GROUPS = K / GS_D;
    constexpr int GROUPS_I = K / GS_I;
    constexpr int PR = R + HC;
    constexpr int ROWS_TG = 8 * RPS;
    constexpr int NDG = R / ROWS_TG;
    static_assert(HC == 4 && K == 4 * H && R % ROWS_TG == 0, "down K slice ks is stream ks");
    static_assert(PER <= NDG + INJ, "one stored strip per threadgroup");
    threadgroup T xs[H];
    threadgroup float npart[8];
    float v[PER];
    T y_mine = T(0.0f);
    T n_mine = T(0.0f);
    const size_t base = (size_t)row * K + (size_t)s * H;
    // The norm weights do not depend on the sum of squares: load them with x.
    const device T* wp = w + (size_t)s * H;
    float wv[PER];
    for (int i = 0; i < PER; ++i) {
        const int k = t + i * 256;
        wv[i] = (k < H) ? float(wp[k]) : 0.0f;
    }
    const float e = eps[0];
    float ss = 0.0f;
    // LOAD
    ss = simd_sum(ss);
    if (lane == 0) npart[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += npart[i];
    const float inv = metal::rsqrt(tot / float(H) + e);
    for (int i = 0; i < PER; ++i) {
        const int k = t + i * 256;
        if (k < H) {
            const T y = T(v[i] * inv * (1.0f + wv[i]));
            xs[k] = y;
            if (i == int(g)) n_mine = y;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool down_tg = g < NDG;
    const int ks = int(s);
    device float* pp = parts + ((size_t)row * KS + ks) * PR;
    if (down_tg) {
        constexpr int PF = hc_pack_factor<BITS_D>();
        constexpr int BP = hc_bytes_per_pack<BITS_D>();
        constexpr int ROW_BYTES = K * BP / PF;
        constexpr int PPT = 2;
        constexpr int VPT = PF * PPT;
        constexpr int BLOCK = VPT * 32;
        constexpr int SCALE_STEP = GS_D / VPT;
        const int out_row = int(g) * ROWS_TG + int(sg) * RPS;
        const device uint8_t* wq = (const device uint8_t*)down_w
            + out_row * ROW_BYTES + ks * (SLICE * BP / PF) + int(lane) * PPT * BP;
        const device T* sp = down_s + out_row * GROUPS + ks * (SLICE / GS_D)
            + int(lane) / SCALE_STEP;
        const device T* bp = down_b + out_row * GROUPS + ks * (SLICE / GS_D)
            + int(lane) / SCALE_STEP;
        const threadgroup T* xp = xs + int(lane) * VPT;
        float result[RPS] = {0.0f};
        float xv[VPT];
        constexpr int TAIL = SLICE % BLOCK;
        for (int k = 0; k < SLICE - TAIL; k += BLOCK) {
            float sum = hc_load_vector_tg<T, VPT, BITS_D>(xp, xv);
            for (int r = 0; r < RPS; ++r) {
                result[r] += hc_qdot<VPT, BITS_D>(
                    wq + r * ROW_BYTES, xv,
                    float(sp[r * GROUPS]), float(bp[r * GROUPS]), sum);
            }
            wq += BLOCK * BP / PF;
            sp += BLOCK / GS_D;
            bp += BLOCK / GS_D;
            xp += BLOCK;
        }
        // Load only lanes inside the tail; all lanes must join simd_sum.
        if (TAIL > 0 && int(lane) * VPT < TAIL) {
            float sum = hc_load_vector_tg<T, VPT, BITS_D>(xp, xv);
            for (int r = 0; r < RPS; ++r) {
                result[r] += hc_qdot<VPT, BITS_D>(
                    wq + r * ROW_BYTES, xv,
                    float(sp[r * GROUPS]), float(bp[r * GROUPS]), sum);
            }
        }
        for (int r = 0; r < RPS; ++r) {
            float v = simd_sum(result[r]);
            if (lane == 0) pp[out_row + r] = v;
        }
    } else if (INJ != 0 && int(sg) < HC) {
        constexpr int PF = hc_pack_factor<BITS_I>();
        constexpr int BP = hc_bytes_per_pack<BITS_I>();
        constexpr int ROW_BYTES = K * BP / PF;
        constexpr int VPT = PF;
        constexpr int BLOCK = VPT * 32;
        constexpr int SCALE_STEP = GS_I / VPT;
        const int r = int(sg);
        const device uint8_t* wq = (const device uint8_t*)inject_w
            + r * ROW_BYTES + ks * (SLICE * BP / PF) + int(lane) * BP;
        const device T* sp = inject_s + r * GROUPS_I + ks * (SLICE / GS_I)
            + int(lane) / SCALE_STEP;
        const device T* bp = inject_b + r * GROUPS_I + ks * (SLICE / GS_I)
            + int(lane) / SCALE_STEP;
        const threadgroup T* xp = xs + int(lane) * VPT;
        float result = 0.0f;
        float xv[VPT];
        constexpr int TAIL = SLICE % BLOCK;
        for (int k = 0; k < SLICE - TAIL; k += BLOCK) {
            float sum = hc_load_vector_tg<T, VPT, BITS_I>(xp, xv);
            result += hc_qdot<VPT, BITS_I>(wq, xv, float(sp[0]), float(bp[0]), sum);
            wq += BLOCK * BP / PF;
            sp += BLOCK / GS_I;
            bp += BLOCK / GS_I;
            xp += BLOCK;
        }
        if (TAIL > 0 && int(lane) * VPT < TAIL) {
            float sum = hc_load_vector_tg<T, VPT, BITS_I>(xp, xv);
            result += hc_qdot<VPT, BITS_I>(wq, xv, float(sp[0]), float(bp[0]), sum);
        }
        float v = simd_sum(result);
        if (lane == 0) pp[R + r] = v;
    }
    if (int(g) < PER && int(t) + int(g) * 256 < H) {
        const size_t at = base + int(t) + int(g) * 256;
        xn[at] = n_mine;
        // WRITE
    }
"""

_NDN_LOAD = r"""
    const device T* xp = x + base;
    for (int i = 0; i < PER; ++i) {
        const int k = t + i * 256;
        v[i] = (k < H) ? float(xp[k]) : 0.0f;
        ss += v[i] * v[i];
    }
"""

_NDN_WRITE_LOAD = r"""
    const device T* bq = branch + (size_t)row * H;
    const float g_s = float(gate[(size_t)row * HC + s]);
    for (int i = 0; i < PER; ++i) {
        const int k = t + i * 256;
        v[i] = 0.0f;
        if (k < H) {
            const T y = T(float(x[base + k]) + float(T(float(bq[k]) * g_s)));
            if (i == int(g)) y_mine = y;
            v[i] = float(y);
        }
        ss += v[i] * v[i];
    }
"""

# Second launch: every threadgroup combines the slice sums (part[0] + ... + part[3], / HC,
# the 16-bit-rounded silu; 2 * sigmoid for the inject rows in threadgroup 0) into
# threadgroup memory, then the up rows' chunks, the sigmoid gate and the stream mix.
_U2_SOURCE = r"""
    constexpr int PF = hc_pack_factor<BITS_U>();
    constexpr int BP = hc_bytes_per_pack<BITS_U>();
    constexpr int ROW_BYTES = R * BP / PF;
    constexpr int GROUPS_R = R / GS_U;
    constexpr int CH = 2 * PF;
    constexpr int CPG = GS_U / CH;
    constexpr int NC = R / CH;
    constexpr int NCP = NC + 1;
    constexpr int HB = NO / HC;
    constexpr int JS = TGS / NC;
    constexpr int KS = 4;
    constexpr int PR = R + HC;
    static_assert(HC == 4 && NO % 32 == 0 && TGS % NC == 0 && JS > 0,
                  "up tiles: four streams, whole simdgroups, whole chunk rows");
    threadgroup T acts[R];
    threadgroup float q[NO * NCP];
    const uint t = thread_index_in_threadgroup;
    const int r = threadgroup_position_in_grid.z;
    const int h0 = int(threadgroup_position_in_grid.y) * HB;
    const int s = int(t & 3);
    const int h = h0 + int(t >> 2);
    const int n = s * H + h;
    // Epilogue threads fetch their normed element before the weights.
    const float xnv = int(t) < NO ? float(xn[(size_t)r * K + n]) : 0.0f;
    const device float* pp = parts + (size_t)r * KS * PR;
    for (int i = int(t); i < R; i += TGS) {
        float v = pp[i] + pp[PR + i] + pp[2 * PR + i] + pp[3 * PR + i];
        v = v / float(HC);
        acts[i] = T(v / (1.0f + metal::exp(-v)));
    }
    const bool inj_thread = INJ != 0 && threadgroup_position_in_grid.y == 0 && int(t) < HC;
    T injv = T(0.0f);
    if (inj_thread) {
        const int i = R + int(t);
        float v = pp[i] + pp[PR + i] + pp[2 * PR + i] + pp[3 * PR + i];
        v = v / float(HC);
        injv = T(2.0f / (1.0f + metal::exp(-v)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const int c = int(t) % NC;
        const int gq = c / CPG;
        const int e = c * CH;
        float xv[CH];
        float sum = hc_load_vector_tg<T, CH, BITS_U>(acts + e, xv);
        for (int j = int(t) / NC; j < NO; j += JS) {
            const int nj = (j / HB) * H + h0 + j % HB;
            const device uint8_t* w = (const device uint8_t*)up_w + (size_t)nj * ROW_BYTES;
            const float sc = float(up_s[(size_t)nj * GROUPS_R + gq]);
            const float bi = float(up_b[(size_t)nj * GROUPS_R + gq]);
            q[j * NCP + c] = hc_qdot<CH, BITS_U>(w + e * BP / PF, xv, sc, bi, sum);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(t) >= NO) return;
    const threadgroup float* qp = q + (s * HB + int(t >> 2)) * NCP;
    float acc = 0.0f;
    for (int c = 0; c < NC; ++c) {
        acc += qp[c];
    }
    float gate = 1.0f / (1.0f + metal::exp(-acc));
    float v = gate * xnv;
    v += simd_shuffle_down(v, 1);
    v += simd_shuffle_down(v, 2);
    if (s == 0) mixed[(size_t)r * H + h] = T(v / float(HC));
    if (inj_thread) inj[(size_t)r * HC + int(t)] = injv;
"""

# The pending residual write fused into the stream norm (three-launch form): y = T(x +
# T(branch * gate[s])) rounds like the plain multiply and add, is stored as the new
# residual stream, and normalized. Decode uses it with the fast rsqrt (_WND_SOURCE).
_WN_SOURCE = r"""
    const uint row = threadgroup_position_in_grid.z;
    const uint s = threadgroup_position_in_grid.y;
    const uint t = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    threadgroup float part[8];
    constexpr int PER = (H + 255) / 256;
    const size_t base = (size_t)row * K + (size_t)s * H;
    const device T* bp = branch + (size_t)row * H;
    const float g = float(gate[(size_t)row * HC + s]);
    const device T* wp = w + (size_t)s * H;
    float v[PER];
    float ss = 0.0f;
    for (int i = 0; i < PER; ++i) {
        const int k = t + i * 256;
        v[i] = 0.0f;
        if (k < H) {
            const T y = T(float(x[base + k]) + float(T(float(bp[k]) * g)));
            y_out[base + k] = y;
            v[i] = float(y);
        }
        ss += v[i] * v[i];
    }
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float inv = metal::precise::rsqrt(tot / float(H) + eps[0]);
    for (int i = 0; i < PER; ++i) {
        const int k = t + i * 256;
        if (k < H) xn[base + k] = T(v[i] * inv * (1.0f + float(wp[k])));
    }
"""


def _ndn_source(load: str, write: bool) -> str:
    return _NDN_SOURCE_TEMPLATE.replace("    // LOAD\n", load).replace(
        "        // WRITE\n", "        y_out[at] = y_mine;\n" if write else ""
    )


_NDN_SOURCE = _ndn_source(_NDN_LOAD, write=False)
_NDNW_SOURCE = _ndn_source(_NDN_WRITE_LOAD, write=True)
# Decode keeps _N_SOURCE's fast rsqrt
_WND_SOURCE = _WN_SOURCE.replace("metal::precise::rsqrt", "metal::rsqrt")
_V2_HEADER = _QMV_HEADER + _TG_HEADER

# Two-launch decode geometry, tuned by oMLX on an 80-core M5 Ultra and a 40-core M5 Max
# (the M5 class); none of it changes an output bit. Down rows per simdgroup: 1 for one
# or two rows, 2 above (on the M5 Max 2 from two rows and 4 from four). Up rows per
# threadgroup: 32 (on the M5 Max 128 from two rows). From 7 rows on, the per-row
# threadgroups re-read the weights more often than the three-launch kernels, which are
# then as fast or faster.
_V2_MAX_ROWS = 6
# On the M4 the three launches are faster from 2 rows (chain of 81 HCs: 7.10 against
# 7.79 ms at 2 rows, 8.34 against 9.67 at 3), the two launches at 1 (5.57 against 6.05).
_V2_MAX_ROWS_OTHER = 1
_V2_UP_THREADS = 320
_TG_MEMORY_BYTES = 32768

_KERNELS: "dict[str, mx.fast.MetalKernel]" = {}


def _kernel(
    name: str,
    input_names: list[str],
    output_names: list[str],
    source: str,
    header: str,
) -> "mx.fast.MetalKernel":
    kernel = _KERNELS.get(name)
    if kernel is None:
        kernel = mx.fast.metal_kernel(
            name=name,
            input_names=input_names,
            output_names=output_names,
            header=header,
            source=source,
            ensure_row_contiguous=True,
        )
        _KERNELS[name] = kernel
    return kernel


# ---------------------------------------------------------------------------- layouts


@dataclass(frozen=True)
class QuantizedBank:
    """An affine-quantized projection's packed weight, scales and biases."""

    weight: mx.array
    scales: mx.array
    biases: mx.array
    bits: int
    group_size: int

    @classmethod
    def of(
        cls, projection: nn.Module | None, dtype: mx.Dtype
    ) -> "QuantizedBank | None":
        """The bank of ``projection`` when the kernels take it: an unbiased affine
        QuantizedLinear, group size 32 or 64, 4/5/6/8 bits, scales and biases in
        ``dtype``."""
        if type(projection) is not nn.QuantizedLinear or "bias" in projection:
            return None
        bits = cast(int, projection.bits)
        group_size = cast(int, projection.group_size)
        mode = cast(str, getattr(projection, "mode", "affine"))  # noqa: B009
        weight = cast(mx.array, projection.weight)
        scales = cast(mx.array | None, projection.get("scales"))
        biases = cast(mx.array | None, projection.get("biases"))
        if (
            mode != "affine"
            or bits not in _SUPPORTED_BITS
            or group_size not in _GROUP_SIZES
            or weight.dtype != mx.uint32
            or scales is None
            or biases is None
            or scales.dtype != dtype
            or biases.dtype != dtype
        ):
            return None
        return cls(weight, scales, biases, bits, group_size)


@dataclass(frozen=True, eq=False)
class HCLayout:
    """One hyper-connection's tensors, checked against the kernels' contract, and the
    launch each (rows, with a pending write) takes: ``_launch_v2``, ``_launch_v1``, or
    None when its kernels failed."""

    dtype: mx.Dtype
    hc_count: int
    hidden: int
    lowrank: int
    norm_weight: mx.array
    eps: mx.array
    down: QuantizedBank
    up: QuantizedBank
    inject: QuantizedBank | None
    plans: "dict[tuple[int, bool], Launch | None]" = field(default_factory=dict)

    @property
    def width(self) -> int:
        return self.hc_count * self.hidden


def hc_layout(
    norm_weight: mx.array,
    eps: float,
    hc_count: int,
    hidden: int,
    lowrank: int,
    down: nn.Module,
    up: nn.Module,
    inject: nn.Module | None,
) -> HCLayout | str:
    """The layout of one hyper-connection, or why the kernels don't take it."""
    if hc_count != 4 or hidden % 64 or lowrank % 64:
        return f"geometry hidden_size={hidden} hc_lowrank={lowrank} hc_count={hc_count}"
    dtype = norm_weight.dtype
    if dtype not in _DTYPES or norm_weight.shape != (hc_count * hidden,):
        return f"hc_norm gain {dtype} {norm_weight.shape}"
    down_bank = QuantizedBank.of(down, dtype)
    up_bank = QuantizedBank.of(up, dtype)
    inject_bank = None if inject is None else QuantizedBank.of(inject, dtype)
    if (
        down_bank is None
        or up_bank is None
        or (inject is not None and inject_bank is None)
    ):
        return (
            "projection quantisation (they need affine group-size-32/64 4/5/6/8-bit "
            f"weights with {dtype} scales)"
        )
    eps_array = mx.array([eps], dtype=mx.float32)
    mx.eval(eps_array)
    return HCLayout(
        dtype,
        hc_count,
        hidden,
        lowrank,
        norm_weight,
        eps_array,
        down_bank,
        up_bank,
        inject_bank,
    )


# --------------------------------------------------------------------------- geometry


def _pack_factor(bits: int) -> int:
    return 8 if bits == 5 else (4 if bits == 6 else 32 // bits)


_ARCHITECTURE = re.compile(r"applegpu_g(\d+)[a-z]")
# M5 GPUs are generation 17 (the M4's are 16); the letter after it is the tier
# (g base, s Pro, c Max, d Ultra), not the generation.
_M5_GENERATION = 17


def is_m5_class(architecture: str) -> bool:
    """Whether ``mx.device_info()["architecture"]`` (e.g. ``applegpu_g16g``) names an M5
    or later GPU, the class oMLX tuned on; an unrecognised name is not."""
    match = _ARCHITECTURE.fullmatch(architecture)
    return match is not None and int(match.group(1)) >= _M5_GENERATION


@functools.cache
def _m5_class() -> bool:
    return is_m5_class(str(mx.device_info().get("architecture", "")))


def fast_rows() -> int:
    """The most rows ``fused_mix`` takes on this GPU (see MAX_ROWS)."""
    return MAX_ROWS if _m5_class() else _FAST_ROWS_OTHER


def _up_chunks(bits: int, lowrank: int) -> int:
    return lowrank // (2 * _pack_factor(bits))


def _down_rps(rows: int) -> int:
    if _m5_class():
        return 1 if rows == 1 else (2 if rows < 4 else 4)
    return 1 if rows <= 2 else 2


def _up_outputs(rows: int) -> int:
    return 128 if rows > 1 and _m5_class() else 32


def _down_row_groups(lowrank: int, inject: bool, rps: int) -> int:
    return lowrank // (8 * rps) + int(inject)


def _decode_v2(layout: HCLayout, rows: int) -> bool:
    """Whether the two-launch kernels apply: one stored 256-element strip per norm/down
    threadgroup, and each kernel's threadgroup arrays within threadgroup memory."""
    rps = _down_rps(rows)
    chunks = _up_chunks(layout.up.bits, layout.lowrank)
    inject = layout.inject is not None
    v2_rows = _V2_MAX_ROWS if _m5_class() else _V2_MAX_ROWS_OTHER
    return (
        rows <= v2_rows
        and layout.lowrank % (8 * rps) == 0
        and -(-layout.hidden // 256) <= _down_row_groups(layout.lowrank, inject, rps)
        and layout.hidden * 2 + 32 <= _TG_MEMORY_BYTES
        and layout.lowrank * 2 + _up_outputs(rows) * (chunks + 1) * 4
        <= _TG_MEMORY_BYTES
        and chunks <= _V2_UP_THREADS
    )


def _metal_stream() -> mx.Stream | None:
    """The current stream when it is a Metal GPU stream, else None."""
    device = mx.default_device()
    if device.type != mx.DeviceType.gpu or not mx.metal.is_available():
        return None
    return mx.default_stream(device)


def on_metal() -> bool:
    """Whether ops run on a Metal GPU stream now."""
    return _metal_stream() is not None


# ---------------------------------------------------------------------------- launches

Write = tuple[mx.array, mx.array]
Launch = Callable[
    ["HCLayout", mx.array, Write | None, int, mx.Stream],
    tuple[mx.array | None, mx.array, mx.array | None],
]


def _launch_v2(
    layout: HCLayout, flat: mx.array, write: Write | None, rows: int, stream: mx.Stream
) -> tuple[mx.array | None, mx.array, mx.array | None]:
    """Two launches: (written streams or None, mixed [rows, H], inject [rows, HC] or None)."""
    hc, hidden, lowrank, dtype = (
        layout.hc_count,
        layout.hidden,
        layout.lowrank,
        layout.dtype,
    )
    width = layout.width
    down, up = layout.down, layout.up
    # The mixer has no inject rows: the kernel takes the down bank in their place, unused
    tensors = layout.inject if layout.inject is not None else down
    has_inject = layout.inject is not None
    rps = _down_rps(rows)
    bank_inputs = [
        layout.norm_weight,
        layout.eps,
        down.weight,
        down.scales,
        down.biases,
        tensors.weight,
        tensors.scales,
        tensors.biases,
    ]
    names = [
        "w",
        "eps",
        "down_w",
        "down_s",
        "down_b",
        "inject_w",
        "inject_s",
        "inject_b",
    ]
    template: list[tuple[str, int | bool | mx.Dtype]] = [
        ("T", dtype),
        ("BITS_D", down.bits),
        ("BITS_I", tensors.bits),
        ("GS_D", down.group_size),
        ("GS_I", tensors.group_size),
        ("K", width),
        ("H", hidden),
        ("R", lowrank),
        ("HC", hc),
        ("INJ", 1 if has_inject else 0),
        ("RPS", rps),
    ]
    grid = (256, hc * _down_row_groups(lowrank, has_inject, rps), rows)
    shapes = [(rows, width), (rows, hc, lowrank + hc)]
    written: mx.array | None = None
    if write is None:
        normed, parts = _kernel(
            "exo_qwen4_hc_decode_norm_down",
            ["x", *names],
            ["xn", "parts"],
            _NDN_SOURCE,
            _V2_HEADER,
        )(
            inputs=[flat, *bank_inputs],
            template=template,
            grid=grid,
            threadgroup=(256, 1, 1),
            output_shapes=shapes,
            output_dtypes=[dtype, mx.float32],
            stream=stream,
        )
    else:
        written, normed, parts = _kernel(
            "exo_qwen4_hc_decode_write_norm_down",
            ["x", "branch", "gate", *names],
            ["y_out", "xn", "parts"],
            _NDNW_SOURCE,
            _V2_HEADER,
        )(
            inputs=[flat, *write, *bank_inputs],
            template=template,
            grid=grid,
            threadgroup=(256, 1, 1),
            output_shapes=[(rows, width), *shapes],
            output_dtypes=[dtype, dtype, mx.float32],
            stream=stream,
        )
    chunks = _up_chunks(up.bits, lowrank)
    threads = chunks * (_V2_UP_THREADS // chunks)
    outputs = _up_outputs(rows)
    mixed, inject = _kernel(
        "exo_qwen4_hc_decode_up",
        ["xn", "parts", "up_w", "up_s", "up_b"],
        ["mixed", "inj"],
        _U2_SOURCE,
        _V2_HEADER,
    )(
        inputs=[normed, parts, up.weight, up.scales, up.biases],
        template=[
            ("T", dtype),
            ("BITS_U", up.bits),
            ("GS_U", up.group_size),
            ("K", width),
            ("R", lowrank),
            ("HC", hc),
            ("H", hidden),
            ("INJ", int(has_inject)),
            ("NO", outputs),
            ("TGS", threads),
        ],
        grid=(threads, width // outputs, rows),
        threadgroup=(threads, 1, 1),
        output_shapes=[(rows, hidden), (rows, hc)],
        output_dtypes=[dtype, dtype],
        stream=stream,
    )
    return written, mixed, inject if has_inject else None


def _launch_v1(
    layout: HCLayout, flat: mx.array, write: Write | None, rows: int, stream: mx.Stream
) -> tuple[mx.array | None, mx.array, mx.array | None]:
    """Three launches (norm, down/inject, up/mix), for up to MAX_ROWS rows."""
    hc, hidden, lowrank, dtype = (
        layout.hc_count,
        layout.hidden,
        layout.lowrank,
        layout.dtype,
    )
    width = layout.width
    down, up = layout.down, layout.up
    tensors = layout.inject if layout.inject is not None else down
    has_inject = layout.inject is not None
    norm_template: list[tuple[str, int | bool | mx.Dtype]] = [
        ("T", dtype),
        ("K", width),
        ("H", hidden),
    ]
    written: mx.array | None = None
    if write is None:
        (normed,) = _kernel(
            "exo_qwen4_hc_decode_norm", ["x", "w", "eps"], ["xn"], _N_SOURCE, ""
        )(
            inputs=[flat, layout.norm_weight, layout.eps],
            template=norm_template,
            grid=(256, hc, rows),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows, width)],
            output_dtypes=[dtype],
            stream=stream,
        )
    else:
        written, normed = _kernel(
            "exo_qwen4_hc_decode_write_norm",
            ["x", "branch", "gate", "w", "eps"],
            ["y_out", "xn"],
            _WND_SOURCE,
            "",
        )(
            inputs=[flat, *write, layout.norm_weight, layout.eps],
            template=[*norm_template, ("HC", hc)],
            grid=(256, hc, rows),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows, width), (rows, width)],
            output_dtypes=[dtype, dtype],
            stream=stream,
        )
    act, inject = _kernel(
        "exo_qwen4_hc_decode_down",
        ["xn", "down_w", "down_s", "down_b", "inject_w", "inject_s", "inject_b"],
        ["act", "inj"],
        _D_SOURCE,
        _QMV_HEADER,
    )(
        inputs=[
            normed,
            down.weight,
            down.scales,
            down.biases,
            tensors.weight,
            tensors.scales,
            tensors.biases,
        ],
        template=[
            ("T", dtype),
            ("BITS_D", down.bits),
            ("BITS_I", tensors.bits),
            ("GS_D", down.group_size),
            ("GS_I", tensors.group_size),
            ("K", width),
            ("R", lowrank),
            ("HC", hc),
            ("INJ", 1 if has_inject else 0),
        ],
        grid=(32, 8 * (lowrank // 8 + 1), rows),
        threadgroup=(32, 8, 1),
        output_shapes=[(rows, lowrank), (rows, hc)],
        output_dtypes=[dtype, dtype],
        stream=stream,
    )
    (mixed,) = _kernel(
        "exo_qwen4_hc_decode_up_v1",
        ["xn", "act", "up_w", "up_s", "up_b"],
        ["mixed"],
        _U_SOURCE,
        _QMV_HEADER,
    )(
        inputs=[normed, act, up.weight, up.scales, up.biases],
        template=[
            ("T", dtype),
            ("BITS_U", up.bits),
            ("GS_U", up.group_size),
            ("K", width),
            ("R", lowrank),
            ("HC", hc),
            ("H", hidden),
        ],
        grid=(256, hidden // 64, rows),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, hidden)],
        output_dtypes=[dtype],
        stream=stream,
    )
    return written, mixed, inject if has_inject else None


# ------------------------------------------------------------------------- validation

_VALIDATED: set[tuple[object, ...]] = set()
_BROKEN: set[tuple[object, ...]] = set()


def _log(message: str, warning: bool = False) -> None:
    from exo.worker.runner.bootstrap import logger

    if warning:
        logger.warning(message)
    else:
        logger.info(message)


@functools.cache
def log_once(message: str, warning: bool = False) -> None:
    _log(message, warning)


def _usable(
    signature: tuple[object, ...], trial: Callable[[], Sequence[mx.array | None]]
) -> bool:
    """Whether the kernel specialization ``signature`` works: compiled and run once, on
    zeros apart from the model's graph, the first time it is needed (Metal compiles
    lazily, at evaluation). A failure keeps it off for the process."""
    if signature in _VALIDATED:
        return True
    if signature in _BROKEN:
        return False
    try:
        mx.eval([output for output in trial() if output is not None])
    except Exception as error:  # noqa: BLE001 - any kernel failure falls back to MLX ops
        _BROKEN.add(signature)
        log_once(
            f"qwen4_exp: hyper-connection kernel {signature} failed, the plain ops "
            f"run instead: {error}",
            warning=True,
        )
        return False
    _VALIDATED.add(signature)
    return True


# ---------------------------------------------------------------------------- entries


def _write_operands(
    hyper: mx.array, write: Write, rows: int, layout: HCLayout
) -> Write | None:
    """The pending write's (branch, gate) flattened, when they match ``hyper``'s dtype and
    rows (mixed dtypes would promote the plain multiply and add)."""
    branch, gate = write
    lead = hyper.shape[:-1]
    if (
        branch.shape != (*lead, layout.hidden)
        or gate.shape != (*lead, layout.hc_count)
        or branch.dtype != layout.dtype
        or gate.dtype != layout.dtype
    ):
        return None
    return branch.reshape(rows, layout.hidden), gate.reshape(rows, layout.hc_count)


def _plan(layout: HCLayout, rows: int, write: bool, stream: mx.Stream) -> Launch | None:
    """The launch for ``rows`` rows (with a pending write or not), checked once on zeros
    (``_usable``); None when it fails."""
    launch: Launch = _launch_v2 if _decode_v2(layout, rows) else _launch_v1
    signature = (
        launch.__name__,
        layout.dtype,
        layout.hidden,
        layout.lowrank,
        rows,
        layout.down.bits,
        layout.down.group_size,
        layout.up.bits,
        layout.up.group_size,
        None
        if layout.inject is None
        else (layout.inject.bits, layout.inject.group_size),
        write,
    )
    zeros = mx.zeros((rows, layout.width), dtype=layout.dtype)
    zero_write = (
        (
            mx.zeros((rows, layout.hidden), dtype=layout.dtype),
            mx.zeros((rows, layout.hc_count), dtype=layout.dtype),
        )
        if write
        else None
    )
    if not _usable(signature, lambda: launch(layout, zeros, zero_write, rows, stream)):
        return None
    return launch


def fused_mix(
    layout: HCLayout,
    hyper: mx.array,
    write: Write | None = None,
    max_rows: int | None = None,
) -> tuple[mx.array, mx.array, mx.array | None] | None:
    """(block input [..., H], the streams, injection weights [..., HC] or None) for the
    streams ``hyper`` [..., HC * H]; with ``write`` = (block output, its injection
    weights) the streams are first ``hyper + block output * weights`` (what
    qwen4_exp.add_to_streams gives, the same bits). None when the kernels don't take the
    input (``max_rows``, at most MAX_ROWS, defaults to ``fast_rows()``): then run the
    plain ops."""
    if (
        hyper.ndim != 3
        or hyper.dtype != layout.dtype
        or hyper.shape[-1] != layout.width
    ):
        return None
    rows = hyper.shape[0] * hyper.shape[1]
    if not 1 <= rows <= min(max_rows or fast_rows(), MAX_ROWS):
        return None
    stream = _metal_stream()
    if stream is None:
        return None
    operands = None
    if write is not None:
        operands = _write_operands(hyper, write, rows, layout)
        if operands is None:
            return None
    has_write = operands is not None
    key = (rows, has_write)
    if key in layout.plans:
        launch = layout.plans[key]
    else:
        launch = _plan(layout, rows, has_write, stream)
        layout.plans[key] = launch
    if launch is None:
        return None
    written, mixed, inject = launch(
        layout, hyper.reshape(rows, layout.width), operands, rows, stream
    )
    lead = hyper.shape[:-1]
    streams = hyper if written is None else written.reshape(*hyper.shape)
    return (
        mixed.reshape(*lead, layout.hidden),
        streams,
        None if inject is None else inject.reshape(*lead, layout.hc_count),
    )


def projection_ok(layout: HCLayout) -> bool:
    """Whether ``hybrid_projection`` takes this HC's down and inject banks: the same bits
    and group size, down rows in groups of 8, and whole 512-element blocks."""
    inject = layout.inject
    return (
        inject is not None
        and inject.bits == layout.down.bits
        and inject.group_size == layout.down.group_size
        and layout.lowrank % 8 == 0
        and layout.width % _WIDEST_QMV_BLOCK == 0
    )


def _launch_projection(
    layout: HCLayout, normed: mx.array, stream: mx.Stream
) -> mx.array:
    down = layout.down
    inject = layout.inject
    assert inject is not None
    (combined,) = _kernel(
        "exo_qwen4_hc_hybrid_qmv",
        ["x", "down_w", "down_s", "down_b", "inject_w", "inject_s", "inject_b"],
        ["combined"],
        _PROJECTION_SOURCE,
        _QMV_HEADER,
    )(
        inputs=[
            normed,
            down.weight,
            down.scales,
            down.biases,
            inject.weight,
            inject.scales,
            inject.biases,
        ],
        template=[
            ("T", layout.dtype),
            ("BITS", down.bits),
            ("K", layout.width),
            ("GS", down.group_size),
            ("ROWS", layout.lowrank),
        ],
        grid=(32, 2 * (layout.lowrank // 8 + 1), 1),
        threadgroup=(32, 2, 1),
        output_shapes=[(1, 1, layout.lowrank + layout.hc_count)],
        output_dtypes=[layout.dtype],
        stream=stream,
    )
    return combined


def projection_usable(layout: HCLayout) -> bool:
    """Whether ``hybrid_projection`` takes this HC (projection_ok) and its kernel works
    (run once on zeros). Call outside ``mx.compile``: the check evaluates."""
    if not projection_ok(layout):
        return False
    stream = _metal_stream()
    if stream is None:
        return False
    signature = (
        "projection",
        layout.dtype,
        layout.width,
        layout.lowrank,
        layout.down.bits,
        layout.down.group_size,
    )
    zeros = mx.zeros((1, 1, layout.width), dtype=layout.dtype)
    return _usable(signature, lambda: [_launch_projection(layout, zeros, stream)])


def hybrid_projection(layout: HCLayout, normed: mx.array) -> tuple[mx.array, mx.array]:
    """The down and inject projections of one normed row [1, 1, HC * H] in one launch,
    each the same bits as its QuantizedLinear's own (MLX's ``qmv_fast`` traversal). Only
    for an HC that ``projection_usable`` accepted, on a Metal GPU stream."""
    stream = _metal_stream()
    assert stream is not None
    combined = _launch_projection(layout, normed, stream)
    return combined[..., : layout.lowrank], combined[..., layout.lowrank :]
