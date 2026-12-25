"""Qwen4's sparse attention over the picked keys where they lie in the cache, with the bits of
gathering them first.

Prefill from EXO_QSA_SPARSE_PREFILL_FROM keys on, and decode, copy each row's picked keys and
values (at most 2,051) next to each other and call ``mx.fast.scaled_dot_product_attention``
with at most 8 rows. On an M4 that is MLX's one-pass ``sdpa_vector`` kernel. ``attend_picked``
is that kernel, except that it looks each key up in the row's list instead of a copy:

- SIMD group g of 32 takes slots g, g + 32, ... of the list, as MLX's takes those keys of the
  copy. The order of the slots decides the rounding, so the list must have the copy's order.
- An empty slot (-1) is skipped, as MLX skips a masked key: neither changes a running sum. So
  a list padded at its end gives the bits of the shorter one.
- Up to 8 query heads share a key head. A thread group serves ``shared`` of them and reads
  each key once for all; each head still has its own sums, in MLX's order.

The statements are those of ``sdpa_vector`` in MLX 0.32.5 and 0.33.0, whose source is the same
for bfloat16 (Copyright Apple Inc., MIT), kept as they are: MLX's build and ``metal_kernel`` both compile in Metal's "safe" math mode, which
fuses a product and a sum only within a statement. The match is proven for that MLX version on
an M4 only, so ``serves_in_place`` says no to any other. After an MLX update, run
``test_qwen4_exp_in_place.py`` on an M4 before changing ``PROVEN_MLX``.
"""

import functools
from importlib.metadata import version

import mlx.core as mx

from exo.worker.engines.mlx.models.qwen4.qsa_exact import HEAD_DIM, HEADS, KEY_HEADS

PROVEN_MLX = "0.33.0"
PROVEN_GPU = "applegpu_g16g"
SHARING = HEADS // KEY_HEADS

_HEADER = """
#define UNROLL _Pragma("clang loop unroll(full)")
"""

_SOURCE = """
  const uint group = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint row = threadgroup_position_in_grid.y;
  const uint key_head = threadgroup_position_in_grid.z;
  const uint first_head = key_head * SHARING + threadgroup_position_in_grid.x * SHARED;

  const int64_t ks = keys_strides[2], vs = values_strides[2];
  const device T* query = queries + first_head * int64_t(queries_strides[1]) +
      row * int64_t(queries_strides[2]) + lane * 8;
  const device T* head_keys = keys + key_head * int64_t(keys_strides[1]) + lane * 8;
  const device T* head_values = values + key_head * int64_t(values_strides[1]) + lane * 8;
  const int slots = positions_shape[1];
  const int64_t slot_stride = positions_strides[1];
  const device int* picked = positions + row * int64_t(positions_strides[0]);

  T q[SHARED][8];
  float o[SHARED][8];
  float max_score[SHARED], sum_exp_score[SHARED];
  UNROLL for (int h = 0; h < SHARED; h++) {
    UNROLL for (int j = 0; j < 8; j++) {
      q[h][j] = query[h * int64_t(queries_strides[1]) + j];
      o[h][j] = 0;
    }
    max_score[h] = -FLT_MAX;
    sum_exp_score[h] = 0;
  }

  for (int slot = group; slot < slots; slot += 32) {
    const int position = picked[slot * slot_stride];
    if (position < 0) continue;
    T k[8], v[8];
    UNROLL for (int j = 0; j < 8; j++) k[j] = head_keys[position * ks + j];
    UNROLL for (int j = 0; j < 8; j++) v[j] = head_values[position * vs + j];

    UNROLL for (int h = 0; h < SHARED; h++) {
      float score = 0;
      UNROLL for (int j = 0; j < 8; j++) {
        const float scaled = scale * q[h][j];
        score += scaled * k[j];
      }
      score = simd_sum(score);

      const float new_max = max(max_score[h], score);
      const float factor = fast::exp(max_score[h] - new_max);
      const float exp_score = fast::exp(score - new_max);
      max_score[h] = new_max;
      sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
      UNROLL for (int j = 0; j < 8; j++) {
        o[h][j] = o[h][j] * factor + exp_score * v[j];
      }
    }
  }

  threadgroup float outputs[32 * 32];
  threadgroup float max_scores[32];
  threadgroup float sum_exp_scores[32];
  UNROLL for (int h = 0; h < SHARED; h++) {
    if (lane == 0) {
      max_scores[group] = max_score[h];
      sum_exp_scores[group] = sum_exp_score[h];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float group_max = max_scores[lane];
    const float new_max = simd_max(group_max);
    const float factor = fast::exp(group_max - new_max);
    const float total = simd_sum(sum_exp_scores[lane] * factor);

    device T* written =
        out + ((first_head + h) * int64_t(queries_shape[2]) + row) * 256 + group * 8;
    UNROLL for (int j = 0; j < 8; j++) {
      outputs[lane * 32 + group] = o[h][j];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float z = simd_sum(outputs[group * 32 + lane] * factor);
      z = total == 0 ? z : (z / total);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (lane == 0) written[j] = static_cast<T>(z);
    }
  }
"""


@functools.cache
def _kernel():
    return mx.fast.metal_kernel(
        name="exo_qsa_in_place",
        input_names=["queries", "keys", "values", "positions", "scale"],
        output_names=["out"],
        header=_HEADER,
        source=_SOURCE,
        ensure_row_contiguous=False,  # the cache's keys and values are not copied
    )


@functools.cache
def _device_serves() -> bool:
    """Asked only while the GPU is the default device, the one device_info describes."""
    return (
        version("mlx") == PROVEN_MLX
        and mx.metal.is_available()
        and str(mx.device_info()["architecture"]) == PROVEN_GPU
    )


def serves_in_place(heads: int, key_heads: int, head_dim: int, dtype: mx.Dtype) -> bool:
    """Whether ``attend_picked`` gives the bits of gathering for such a layer, here and on
    the stream ops run on now."""
    return (
        (heads, key_heads, head_dim) == (HEADS, KEY_HEADS, HEAD_DIM)
        and dtype == mx.bfloat16
        and mx.default_device().type == mx.DeviceType.gpu
        and _device_serves()
    )


def attend_picked(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    positions: mx.array,
    scale: float,
    shared: int,
) -> mx.array:
    """The attention of ``queries`` (1, HEADS, rows, HEAD_DIM) over ``keys`` and ``values``
    (1, KEY_HEADS, keys, HEAD_DIM). Row r attends to the keys at ``positions[r]`` (rows,
    slots; int32), summed in that order; negative slots are empty. ``shared`` query heads
    (1, 2, 4 or 8) go into one thread group: the same bits, another speed."""
    return _kernel()(
        inputs=[queries, keys, values, positions, mx.array(scale, mx.float32)],
        template=[("T", keys.dtype), ("SHARING", SHARING), ("SHARED", shared)],
        grid=(1024 * (SHARING // shared), int(queries.shape[2]), KEY_HEADS),
        threadgroup=(1024, 1, 1),
        output_shapes=[queries.shape],
        output_dtypes=[keys.dtype],
    )[0]
