# SPDX-License-Identifier: Apache-2.0
"""A fused MoE router: the top-k of the routing probabilities and their renormalisation
in one Metal launch per row, with the same bits as the composed MLX ops it replaces.

After the gate linear and the softmax, a Qwen MoE layer routes a token with five or more
small ops: ``argpartition`` (a full sort on the GPU), a slice, ``take_along_axis``, a sum and
a divide (Qwen4 adds a negation and a cast). At decode they cost far more in launches and
graph building than in arithmetic. ``fused_top_k`` does all of them in one
``mx.fast.metal_kernel`` launch, one simdgroup per row.

The kernel reproduces the composed ops bit for bit, not only the selected set:
- MLX's GPU ``argpartition`` (0.32 and 0.33.0) is its stable merge sort
  (``ArgPartition::eval_gpu``), so ``mx.argpartition(p, kth=-k)[..., -k:]`` (mlx-lm's
  Qwen3-Next / Qwen3.5 / Qwen3.6 block) is the k largest in ascending order, equal values
  in ascending index order, and
  ``mx.argpartition(-p, kth=k - 1)[..., :k]`` (Qwen4) the k largest in descending order,
  equal values in ascending index order. Where equal values straddle the k-th place the
  first takes the higher indices and the second the lower ones. The kernel selects and
  orders the same way; ``order`` names which.
- The renormalisation sums the selected probabilities one after another, in the output
  order, in the probabilities' own dtype, then divides, as MLX's small row reduction
  (``row_reduce_small``) and ``divide`` do; the scores are then cast like ``astype``.
So the experts, their order and the scores match, and the expert outputs and their
weighted sum downstream are the same bits.

Only short rows (decode, and the MTP verify steps) on a Metal GPU stream take the kernel,
launched on that stream: prefill keeps the composed ops, whose cost amortises over the
chunk, and so does a forward on a CPU stream, where MLX partitions with ``nth_element``
and may order the same experts differently. A rank-one ``[experts]`` input keeps them too:
MLX sums a rank-one selection with its all-reduce, in another order than the kernel's.
``EXO_MOE_FUSED_ROUTER=0`` turns it off.

After oMLX's ``patches/qwen35_moe_router.py`` (jundot/omlx at 4fb81c92, Apache-2.0),
which selects over the composed softmax in one launch per row, ties to the higher index
and renormalises in float32 (its scores can differ from the composed chain by an ulp).
This version follows the composed order and renormalisation exactly, and takes Qwen4's
float32 probabilities as well as bfloat16 ones.
"""

import os
from typing import Literal

import mlx.core as mx

FUSED_ROUTER_ENV = "EXO_MOE_FUSED_ROUTER"

# The rows a launch takes: decode (1) and the MTP verify steps (at most 4 for Ornith's
# draft depth, 3 for Qwen4); longer inputs are prefill chunks.
MAX_ROWS = 8
# Each of the simdgroup's 32 lanes holds NE / 32 probabilities in registers.
MAX_EXPERTS = 1024
MAX_TOP_K = 32

# "ascending": the order of mx.argpartition(p, kth=-k)[..., -k:] (mlx-lm's Qwen3-Next
# family). "descending": the order of mx.argpartition(-p, kth=k - 1)[..., :k] (Qwen4).
TopKOrder = Literal["ascending", "descending"]

_DTYPES = (mx.bfloat16, mx.float16, mx.float32)


def fused_router_from_env(value: str | None) -> bool:
    """EXO_MOE_FUSED_ROUTER: on unless "0", "false", "no" or "off"."""
    return (value or "1").strip().lower() not in ("0", "false", "no", "off")


ENABLED = fused_router_from_env(os.environ.get(FUSED_ROUTER_ENV))

# The kernel body. Template constants: T the probabilities' dtype, OUT_T the scores',
# NE experts, K selected, ASCENDING (the "ascending" order), NORM (renormalise).
# Lane l holds experts l * PER .. l * PER + PER - 1. Each of the K steps takes, over every
# expert not yet taken, the largest value, and among equal values the highest index
# (ASCENDING) or the lowest. NaN sorts above every number in MLX's sort, so it ranks first
# for ASCENDING and last otherwise (probabilities are never infinite).
_SOURCE = """
    constexpr uint PER = uint(NE) / 32;
    constexpr uint NONE = 0xffffffffu;
    const uint lane = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.y;
    const device T* p = probs + size_t(row) * uint(NE);

    float key[PER];
    bool taken[PER];
    for (uint i = 0; i < PER; ++i) {
        const float v = float(p[lane * PER + i]);
        key[i] = metal::isnan(v) ? (ASCENDING ? INFINITY : -INFINITY) : v;
        taken[i] = false;
    }

    uint picked[K];
    for (uint j = 0; j < uint(K); ++j) {
        float best = -INFINITY;
        uint best_i = NONE;
        for (uint i = 0; i < PER; ++i) {
            const uint e = lane * PER + i;
            const bool better = best_i == NONE || key[i] > best ||
                (key[i] == best && (ASCENDING ? e > best_i : e < best_i));
            if (!taken[i] && better) {
                best = key[i];
                best_i = e;
            }
        }
        const bool has = best_i != NONE;
        const float top = simd_max(has ? best : -INFINITY);
        const bool tied = has && best == top;
        const uint winner = ASCENDING
            ? simd_max(tied ? best_i : 0u)
            : simd_min(tied ? best_i : NONE);
        if (tied && best_i == winner) {
            taken[winner - lane * PER] = true;
        }
        picked[j] = winner;
    }

    if (lane == 0) {
        // Output slot s holds selection step K - 1 - s for ASCENDING, step s otherwise.
        T total = T(0);
        for (uint s = 0; s < uint(K); ++s) {
            const T v = p[picked[ASCENDING ? uint(K) - 1 - s : s]];
            total = v + total;
        }
        for (uint s = 0; s < uint(K); ++s) {
            const uint e = picked[ASCENDING ? uint(K) - 1 - s : s];
            const T v = p[e];
            indices[row * uint(K) + s] = e;
            scores[row * uint(K) + s] = static_cast<OUT_T>(NORM ? T(v / total) : v);
        }
    }
"""

_kernel: "mx.fast.MetalKernel | None" = None


def _router_kernel() -> "mx.fast.MetalKernel":
    global _kernel
    if _kernel is None:
        _kernel = mx.fast.metal_kernel(
            name="exo_moe_router_top_k",
            input_names=["probs"],
            output_names=["indices", "scores"],
            source=_SOURCE,
        )
    return _kernel


def rows_of(x: mx.array) -> int:
    """The rows of ``x`` (every axis but the last)."""
    rows = 1
    for size in x.shape[:-1]:
        rows *= size
    return rows


def _metal_stream() -> mx.Stream | None:
    """The stream ops run on now (``mx.stream`` contexts included), when it is a Metal GPU
    stream; None on a CPU stream or without Metal."""
    device = mx.default_device()
    if device.type != mx.DeviceType.gpu or not mx.metal.is_available():
        return None
    return mx.default_stream(device)


def fused_top_k_eligible(num_experts: int, top_k: int, rows: int) -> bool:
    """Whether ``fused_top_k`` takes ``rows`` rows of ``num_experts`` probabilities (any of
    its dtypes, at least two axes) and ``top_k``: short rows only, on a Metal GPU
    stream."""
    return (
        1 <= rows <= MAX_ROWS
        and num_experts % 32 == 0
        and 0 < num_experts <= MAX_EXPERTS
        and 1 <= top_k <= min(num_experts, MAX_TOP_K)
        and _metal_stream() is not None
    )


def fused_top_k(
    probs: mx.array,
    top_k: int,
    *,
    order: TopKOrder,
    normalize: bool,
    scores_dtype: mx.Dtype,
) -> tuple[mx.array, mx.array] | None:
    """The routed experts ([..., top_k] uint32) and their scores ([..., top_k] in
    ``scores_dtype``) of the routing probabilities ``probs`` [..., NE], in ``order``; the
    scores renormalised to sum to one when ``normalize``. Bit for bit what the composed ops
    give (module docstring), or None for inputs the kernel doesn't take (then run those)."""
    num_experts = probs.shape[-1]
    rows = rows_of(probs)
    stream = _metal_stream()
    if (
        probs.ndim < 2
        or probs.dtype not in _DTYPES
        or stream is None
        or not fused_top_k_eligible(num_experts, top_k, rows)
    ):
        return None
    lead = probs.shape[:-1]
    indices, scores = _router_kernel()(
        inputs=[probs],
        template=[
            ("T", probs.dtype),
            ("OUT_T", scores_dtype),
            ("NE", num_experts),
            ("K", top_k),
            ("ASCENDING", order == "ascending"),
            ("NORM", normalize),
        ],
        grid=(32, rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(*lead, top_k), (*lead, top_k)],
        output_dtypes=[mx.uint32, scores_dtype],
        stream=stream,
    )
    return indices, scores


def composed_top_k(
    probs: mx.array,
    top_k: int,
    *,
    order: TopKOrder,
    normalize: bool,
    scores_dtype: mx.Dtype,
) -> tuple[mx.array, mx.array]:
    """The composed ops ``fused_top_k`` replaces, as mlx-lm's Qwen3-Next block
    ("ascending") and Qwen4's router ("descending") write them."""
    if order == "ascending":
        indices = mx.argpartition(probs, kth=-top_k, axis=-1)[..., -top_k:]
    else:
        indices = mx.argpartition(-probs, kth=top_k - 1, axis=-1)[..., :top_k]
    indices = mx.stop_gradient(indices)
    scores = mx.take_along_axis(probs, indices, axis=-1)
    if normalize:
        scores = scores / scores.sum(axis=-1, keepdims=True)
    return indices, scores.astype(scores_dtype)


def route_top_k(
    probs: mx.array,
    top_k: int,
    *,
    order: TopKOrder,
    normalize: bool,
    scores_dtype: mx.Dtype,
) -> tuple[mx.array, mx.array]:
    """``fused_top_k`` when it is on (EXO_MOE_FUSED_ROUTER) and takes the input, else the
    composed ops: the same experts, order and scores either way."""
    if ENABLED:
        fused = fused_top_k(
            probs,
            top_k,
            order=order,
            normalize=normalize,
            scores_dtype=scores_dtype,
        )
        if fused is not None:
            return fused
    return composed_top_k(
        probs, top_k, order=order, normalize=normalize, scores_dtype=scores_dtype
    )
