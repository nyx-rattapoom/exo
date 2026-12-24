"""Qwen4's sparse prefill attention over the picked keys only, with the bits of the dense path.

Below EXO_QSA_SPARSE_PREFILL_FROM keys, prefill hands every key and a mask of the indexer's
picks to ``mx.fast.scaled_dot_product_attention``. On an M4 that is MLX's ``steel_attention``
kernel (bq 32, bk 16, wm 4, wn 2 at a head size of 256), which computes every score and then
drops most of them. ``attend_exact`` reads only the picked keys, where they lie in the cache,
and gives the same output bit for bit:

- The dense kernel walks the keys in tiles of 16, first to last. After each tile it rescales
  its running sum and output by ``exp2(old maximum - new maximum)`` and adds the tile's part.
  A tile without a picked key leaves the maximum as it is, so it multiplies by 1 and adds 0:
  leaving it out changes no bit. The same holds for each half tile of 8 keys.
- Every other tile gets the dense kernel's operations in its order: the same 8x8 matrix
  products over the 256 dimensions in two halves, the same row reductions, ``fast::exp2``,
  32-bit sums, and one rounding to 16 bits at the end.
- There, the 8 rows of a matrix are 8 neighbouring positions. Here they are the 8 query heads
  of one key head, because every position picks its own keys. A row of the product does not
  depend on the rows beside it.

The operations are those of MLX 0.32.5 and 0.33.0, whose kernel source is the same (Copyright
Apple Inc., MIT), and the bits are those of that kernel only. ``serves`` therefore says no
wherever MLX would attend with another one: a GPU with the neural accelerators (M5 and later),
an Ultra (tiles of 32 keys), or mlx-lm without ``force_fused``. MLX also attends slices of up
to 8 rows with other kernels; the caller leaves those to it. ``test_qwen4_exp_exact_prefill.py``
compares the bits on a Metal GPU: run it after every MLX update.
"""

import functools
import re

import mlx.core as mx
from mlx_lm.models.base import sdpa_config

HEADS = 16
KEY_HEADS = 2
HEAD_DIM = 256
# Keys per indexer block, and blocks per tile of the dense kernel
BLOCK_KEYS = 4
TILE_BLOCKS = 4

_HEADER = """
#define UNROLL _Pragma("clang loop unroll(full)")

// As steel's MMAFrag multiply-accumulate: D += A * B, 2 of the 64 elements a lane
template <typename A, typename B>
METAL_FUNC void multiply_accumulate(
    thread float2& D, thread const vec<A, 2>& a, thread const vec<B, 2>& b) {
  simdgroup_matrix<A, 8, 8> A_;
  simdgroup_matrix<B, 8, 8> B_;
  simdgroup_matrix<float, 8, 8> C_, D_;
  reinterpret_cast<thread vec<A, 2>&>(A_.thread_elements()) = a;
  reinterpret_cast<thread vec<B, 2>&>(B_.thread_elements()) = b;
  reinterpret_cast<thread float2&>(C_.thread_elements()) = D;
  simdgroup_multiply_accumulate(D_, A_, B_, C_);
  D = reinterpret_cast<thread float2&>(D_.thread_elements());
}

// The reductions of a matrix row, which 4 lanes hold, in the dense kernel's order
METAL_FUNC float row_max(float2 v, float running) {
  float t = max(v.x, v.y);
  t = max(t, simd_shuffle_xor(t, ushort(1)));
  t = max(t, simd_shuffle_xor(t, ushort(8)));
  return max(running, t);
}
METAL_FUNC float row_sum(float2 v, float running) {
  const float t = v.x + v.y;
  const float u = t + simd_shuffle_xor(t, ushort(1));
  const float w = u + simd_shuffle_xor(u, ushort(8));
  return running + w;
}
"""

# One SIMD group per (query row, key head). Its 32 lanes hold 8x8 matrices as steel's
# fragments do: 2 elements a lane, at row sm and columns sn, sn + 1.
_SOURCE = """
  typedef vec<T, 2> T2;
  const uint row = threadgroup_position_in_grid.y;
  const uint key_head = threadgroup_position_in_grid.z;
  const uint lane = thread_index_in_simdgroup;
  const short quad = lane / 4;
  const short sm = (quad & 4) + ((lane / 2) % 4);
  const short sn = (quad & 2) * 2 + (lane % 2) * 2;

  const int64_t ks = keys_strides[2], vs = values_strides[2];
  const device T* query = queries + (key_head * 8 + sm) * int64_t(queries_strides[1]) +
      row * int64_t(queries_strides[2]) + sn;
  const device T* head_keys = keys + key_head * int64_t(keys_strides[1]);
  const device T* head_values = values + key_head * int64_t(values_strides[1]);
  const uint n_tiles = tiles_shape[1], n_rows = queries_shape[2];
  const device uint8_t* picked = tiles + row * n_tiles;
  const int last_key = int(keys_shape[2]) - 1, last_value = int(values_shape[2]) - 1;

  // The row's own incomplete block: keys own ... position, none when it completes one
  const int position = start + int(row);
  const int own = (position + 1) / 4 * 4;
  const float scale2 = scale * M_LOG2E_F;

  // 16 bit until used: widened into 32-bit arrays first, such a kernel was 5 times slower
  T2 q[32];
  float2 o[32];
  UNROLL for (short d = 0; d < 32; d++) {
    q[d] = T2(query[d * 8], query[d * 8 + 1]);
    o[d] = 0;
  }
  float top = -FLT_MAX, sum = 0;

  for (uint tile = 0; tile < n_tiles; tile++) {
    const uint blocks = picked[tile];
    const int base = int(tile) * 16;
    const bool has_own = own <= position && own >= base && own < base + 16;
    if (blocks == 0 && !has_own) continue;

    float2 s[2];
    bool on[2];
    UNROLL for (short half_ = 0; half_ < 2; half_++) {
      on[half_] = ((blocks >> (2 * half_)) & 3) != 0 ||
          (has_own && (own - base) / 8 == half_);
      s[half_] = float2(-FLT_MAX);
      if (!on[half_]) continue;
      // wn 2: the first and last 128 dimensions summed apart, then together
      float2 first = float2(0), last = float2(0);
      const int key_row = base + half_ * 8 + sn;
      const device T* k = head_keys + min(key_row, last_key) * ks + sm;
      const device T* k_next = head_keys + min(key_row + 1, last_key) * ks + sm;
      UNROLL for (short d = 0; d < 16; d++) {
        T2 pair = T2(k[d * 8], k_next[d * 8]);
        multiply_accumulate<T, T>(first, q[d], pair);
      }
      UNROLL for (short d = 0; d < 16; d++) {
        T2 pair = T2(k[128 + d * 8], k_next[128 + d * 8]);
        multiply_accumulate<T, T>(last, q[16 + d], pair);
      }
      first += last;
      first *= scale2;
      UNROLL for (short i = 0; i < 2; i++) {
        const int column = half_ * 8 + sn + i, key = base + column;
        const bool attended = ((blocks >> (column / 4)) & 1) ||
            (has_own && key >= own && key <= position);
        s[half_][i] = attended ? first[i] : -FLT_MAX;
      }
    }

    float best = top;
    UNROLL for (short half_ = 0; half_ < 2; half_++)
      if (on[half_]) best = row_max(s[half_], best);
    const float factor = fast::exp2(top - best);
    top = best;
    float part = 0;
    UNROLL for (short half_ = 0; half_ < 2; half_++)
      if (on[half_]) {
        s[half_] = float2(fast::exp2(s[half_].x - best), fast::exp2(s[half_].y - best));
        part = row_sum(s[half_], part);
      }
    sum = sum * factor + part;

    UNROLL for (short d = 0; d < 32; d++) o[d] *= factor;
    UNROLL for (short half_ = 0; half_ < 2; half_++)
      if (on[half_]) {
        const device T* v = head_values + min(base + half_ * 8 + sm, last_value) * vs + sn;
        UNROLL for (short d = 0; d < 32; d++) {
          T2 pair = T2(v[d * 8], v[d * 8 + 1]);
          multiply_accumulate<float, T>(o[d], s[half_], pair);
        }
      }
  }

  device T* written = out + ((key_head * 8 + sm) * n_rows + row) * 256 + sn;
  UNROLL for (short d = 0; d < 32; d++) {
    const float2 z = o[d] / sum;
    written[d * 8] = T(z.x);
    written[d * 8 + 1] = T(z.y);
  }
"""


@functools.cache
def _kernel():
    return mx.fast.metal_kernel(
        name="exo_qsa_exact",
        input_names=["queries", "keys", "values", "tiles", "start", "scale"],
        output_names=["out"],
        header=_HEADER,
        source=_SOURCE,
        ensure_row_contiguous=False,  # the cache's keys and values are not copied
    )


def same_dense_kernel(architecture: str) -> bool:
    """Whether MLX attends ``architecture`` ("applegpu_g16g": generation 16, base chip)
    with the dense kernel copied here: before the neural accelerators, and not an Ultra."""
    match = re.fullmatch(r"applegpu_g(\d+)([a-z])", architecture)
    return match is not None and int(match[1]) <= 16 and match[2] != "d"


@functools.cache
def _device_serves() -> bool:
    """Asked only while the GPU is the default device, the one device_info describes."""
    return (
        mx.metal.is_available()
        and same_dense_kernel(str(mx.device_info()["architecture"]))
        and bool(sdpa_config()["force_fused_enabled"])
    )


def serves(
    heads: int, key_heads: int, head_dim: int, block_keys: int, dtype: mx.Dtype
) -> bool:
    """Whether ``attend_exact`` gives the dense path's bits for such a layer, here and on
    the stream ops run on now."""
    return (
        (heads, key_heads, head_dim, block_keys)
        == (HEADS, KEY_HEADS, HEAD_DIM, BLOCK_KEYS)
        and dtype == mx.bfloat16
        and mx.default_device().type == mx.DeviceType.gpu
        and _device_serves()
    )


def attend_exact(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    tiles: mx.array,
    start: int,
    scale: float,
) -> mx.array:
    """The attention of ``queries`` (1, HEADS, rows, HEAD_DIM), at positions ``start ...``,
    over ``keys`` and ``values`` (1, KEY_HEADS, at least start + rows, HEAD_DIM). Row r
    attends to the blocks marked in ``tiles`` (rows, tiles of 16 keys; uint8, bit b for the
    tile's block b; QSAIndexer.select_tiles) and to its own incomplete block."""
    return _kernel()(
        inputs=[
            queries,
            keys,
            values,
            tiles,
            mx.array(start, mx.int32),
            mx.array(scale, mx.float32),
        ],
        template=[("T", keys.dtype)],
        grid=(32, int(queries.shape[2]), KEY_HEADS),
        threadgroup=(32, 1, 1),
        output_shapes=[queries.shape],
        output_dtypes=[keys.dtype],
    )[0]
