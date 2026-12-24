# pyright: reportPrivateUsage=false
"""Exact sparse prefill (qwen4_exp._QSA_EXACT, qsa_exact.py): from 4,096 keys
until prefill gathers, a Metal kernel attends to the selected keys only, with the bits of
the dense path. On the CPU: which keys it is told to read, and which slices take it, with a
stand-in for the kernel. On a Metal GPU: the bits, against the dense path itself."""

from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.base import scaled_dot_product_attention

from exo.worker.engines.mlx.models.qwen4 import qsa_exact, qwen4_exp
from exo.worker.engines.mlx.models.qwen4.tests.test_qwen4_exp import (
    EOS,
    TINY,
    _attached_tiny_model,
)

on_the_kernels_gpu = pytest.mark.skipif(
    not qsa_exact.serves(16, 2, 256, 4, mx.bfloat16),
    reason="needs a GPU whose dense attention kernel qsa_exact copies",
)


def _tiles_mask(tiles: mx.array, start: int, visible: int) -> mx.array:
    """The mask (rows, visible) that ``tiles`` and the rows' own blocks stand for."""
    rows = tiles.shape[0]
    bits = np.array(tiles)[:, :, None] >> np.arange(4)[None, None] & 1
    keep = bits.reshape(rows, -1).repeat(4, axis=1)[:, :visible].astype(bool)
    keys = np.arange(visible)[None]
    positions = start + np.arange(rows)[:, None]
    return mx.array(keep | (keys >= (positions + 1) // 4 * 4) & (keys <= positions))


def _use_a_stand_in(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int]]:
    """Attend with a mask instead of the kernel, for any shape and device. The rows
    [start, stop) of each call, by position."""
    calls: list[tuple[int, int]] = []

    def stand_in(
        queries: mx.array,
        keys: mx.array,
        values: mx.array,
        tiles: mx.array,
        start: int,
        scale: float,
    ) -> mx.array:
        stop = start + int(queries.shape[2])
        calls.append((start, stop))
        assert tiles.dtype == mx.uint8
        assert tiles.shape == (stop - start, -(-stop // 16))
        return mx.fast.scaled_dot_product_attention(
            queries,
            keys[:, :, :stop],
            values[:, :, :stop],
            scale=scale,
            mask=_tiles_mask(tiles, start, stop)[None, None],
        )

    def always(*_: object) -> bool:
        return True

    monkeypatch.setattr(qwen4_exp, "attend_exact", stand_in)
    monkeypatch.setattr(qwen4_exp, "serves", always)
    return calls


def _prefill(model: qwen4_exp.Model, chunks: list[int]) -> mx.array:
    tokens = np.random.default_rng(1).integers(0, 240, size=(1, sum(chunks)))
    tokens[0, 23] = EOS
    cache = model.make_cache()
    parts: list[mx.array] = []
    start = 0
    for length in chunks:
        parts.append(model(mx.array(tokens[:, start : start + length]), cache))
        start += length
    return mx.concatenate(parts, axis=1)


@pytest.mark.parametrize("rows", [1, 5, 16])
def test_the_tiles_are_the_keys_the_mask_marks(rows: int) -> None:
    indexer = qwen4_exp.QSAIndexer(qwen4_exp.TextArgs.from_dict(TINY), rotary_dims=8)
    queries, raw_keys, _ = indexer._queries_and_keys(
        mx.random.normal((1, 70, 64)), None
    )
    pooled = indexer.pooled_keys(raw_keys, None, 0)
    # slices that start before, at and after the selection starts, and across block edges
    for start in (14, 17, 19, 20, 31, 39, 40, 41, 50, 54):
        stop = min(70, start + rows)
        if stop // indexer.ratio <= indexer.block_topk:
            continue  # dense: no selection yet
        part = queries[:, start:stop]
        mask = indexer.select_rows(part, pooled, start, stop)
        assert mask is not None
        tiles = indexer.select_tiles(part, pooled, start, stop)
        assert bool(mx.array_equal(_tiles_mask(tiles, start, stop), mask[0, 0])), start


@pytest.mark.parametrize("chunks", [[70], [9, 30, 1, 30], [41, 29], [22, 7, 41]])
def test_exact_prefill_matches_the_dense_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, chunks: list[int]
) -> None:
    model = _attached_tiny_model(tmp_path)
    calls = _use_a_stand_in(monkeypatch)
    monkeypatch.setattr(qwen4_exp, "_QSA_EXACT_FROM", 0)
    monkeypatch.setattr(qwen4_exp, "_QSA_EXACT", False)
    dense = _prefill(model, chunks)
    assert calls == []
    monkeypatch.setattr(qwen4_exp, "_QSA_EXACT", True)
    exact = _prefill(model, chunks)
    assert calls
    assert float(mx.abs(exact - dense).max().item()) < 1e-5


def test_exact_prefill_runs_between_its_threshold_and_gathering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _attached_tiny_model(tmp_path)
    calls = _use_a_stand_in(monkeypatch)
    monkeypatch.setattr(qwen4_exp, "_QSA_EXACT_FROM", 41)
    monkeypatch.setattr(qwen4_exp, "_QSA_SPARSE_PREFILL_FROM", 80)
    # keys after each chunk: 30, 40, 50, 58 (8 rows: MLX's vector kernel), 59 and 60
    # (decode), 79, 90 (gathered)
    _prefill(model, [30, 10, 10, 8, 1, 1, 19, 11])
    assert calls == [(40, 50), (60, 79)]


def test_the_vector_kernels_rows_stay_with_mlx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A chunk's leftover slice of up to 8 rows keeps today's path, one of 9 does not."""
    model = _attached_tiny_model(tmp_path)
    calls = _use_a_stand_in(monkeypatch)
    monkeypatch.setattr(qwen4_exp, "_QSA_EXACT_FROM", 0)
    monkeypatch.setattr(qwen4_exp, "_ATTN_SLICE_BYTES", 1)  # slices of 16 rows
    monkeypatch.setattr(qwen4_exp, "_REFERENCE_SLICE_BYTES", 1)
    _prefill(model, [30, 40, 41])
    assert calls[-4:] == [(46, 62), (70, 86), (86, 102), (102, 111)]


def test_other_shapes_and_gpus_keep_the_dense_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def serving() -> bool:
        return True

    monkeypatch.setattr(qsa_exact, "_device_serves", serving)
    gpu = mx.default_device().type == mx.DeviceType.gpu
    assert qsa_exact.serves(16, 2, 256, 4, mx.bfloat16) is gpu
    for other in ((24, 2, 256, 4), (16, 4, 256, 4), (16, 2, 128, 4), (16, 2, 256, 8)):
        assert not qsa_exact.serves(*other, mx.bfloat16)
    assert not qsa_exact.serves(16, 2, 256, 4, mx.float32)
    assert qsa_exact.same_dense_kernel("applegpu_g16g")  # M4
    assert qsa_exact.same_dense_kernel("applegpu_g16s")  # M4 Max
    for other in ("applegpu_g17g", "applegpu_g15d", "applegpu_g18p", "", "cpu"):
        assert not qsa_exact.same_dense_kernel(other), other


# Qwen4-35B-A3B's attention
SERVED: dict[str, object] = {
    **TINY,
    "hidden_size": 2048,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "indexer_n_heads": 4,
    "indexer_head_dim": 128,
    "indexer_budget": 2048,
}


def _same_bits(a: mx.array, b: mx.array) -> float:
    same = mx.equal(a.view(mx.uint16), b.view(mx.uint16))
    return float(mx.mean(same).item())


@on_the_kernels_gpu
@pytest.mark.parametrize("peak", [1, 8])
@pytest.mark.parametrize(
    ("cached", "rows"),
    [
        (2048, 2048),  # 4,096 keys, where it starts
        (14_336, 2048),  # 3 leftover rows go to MLX's vector kernel
        (14_333, 2047),  # chunk and rows off every block and tile edge
        (30_720, 1264),  # the last chunk of a 32k prompt
        (30_720, 2048),  # 8 leftover rows
        (34_800, 2048),  # just below where prefill gathers
    ],
)
def test_the_kernel_gives_the_dense_paths_bits(
    monkeypatch: pytest.MonkeyPatch, cached: int, rows: int, peak: int
) -> None:
    """The served shape with random weights; ``peak`` scales queries and keys, so that
    attention is flat or sharp. The control reads one wrong block per row."""
    mx.random.seed(cached + rows + peak)
    args = qwen4_exp.TextArgs.from_dict(SERVED)
    attention = qwen4_exp.Attention(args)
    attention.set_dtype(mx.bfloat16)  # pyright: ignore[reportUnknownMemberType]

    def noise(*shape: int) -> mx.array:
        return mx.random.normal(shape).astype(mx.bfloat16)

    x = noise(1, rows, args.hidden_size) * 0.5 * peak
    cache = qwen4_exp.QSAKVCache()
    cache.update_index(noise(1, cached, args.indexer_head_dim))
    cache.update_and_fetch(noise(1, 2, cached, 256) * peak, noise(1, 2, cached, 256))
    mx.eval(attention.parameters(), x, cache.keys, cache.values, cache.index_keys)

    calls: list[int] = []
    kernel = qsa_exact.attend_exact
    shift = 0

    def spy(
        queries: mx.array,
        keys: mx.array,
        values: mx.array,
        tiles: mx.array,
        start: int,
        scale: float,
    ) -> mx.array:
        calls.append(int(queries.shape[2]))
        read = tiles ^ shift if shift else tiles
        return kernel(queries, keys, values, read, start, scale)

    monkeypatch.setattr(qwen4_exp, "attend_exact", spy)

    def attend(exact: bool) -> mx.array:
        monkeypatch.setattr(qwen4_exp, "_QSA_EXACT", exact)
        out = attention(x, "causal", cache)
        mx.eval(out)
        cache.trim(rows)
        return out

    dense = attend(False)
    assert calls == []
    assert _same_bits(attend(True), dense) == 1.0
    vector_rows = [
        stop - start
        for start, stop in qwen4_exp.attention_slices(rows, cached + rows)
        if stop - start <= 8
    ]
    assert sum(calls) == rows - sum(vector_rows)
    shift = 1
    assert _same_bits(attend(True), dense) < 0.99


@on_the_kernels_gpu
@pytest.mark.parametrize(("start", "rows"), [(4033, 64), (30_001, 2048)])
def test_the_kernel_reads_no_key_past_the_last(start: int, rows: int) -> None:
    """The keys end inside the last tile's half (as a cache grown by a follow-up turn does),
    and NaN lies right behind them: the output has the dense path's bits all the same."""
    kv_len = start + rows
    assert kv_len % 8 > 0
    mx.random.seed(kv_len)
    rng = np.random.default_rng(kv_len)

    def noise(*shape: int) -> mx.array:
        return mx.random.normal(shape).astype(mx.bfloat16)

    poison = mx.full((1, 2, 16, 256), float("nan"), dtype=mx.bfloat16)
    keys = mx.concatenate([noise(1, 2, kv_len, 256), poison], axis=2)[:, :, :kv_len]
    values = mx.concatenate([noise(1, 2, kv_len, 256), poison], axis=2)[:, :, :kv_len]
    queries = noise(1, 16, rows, 256)

    n_tiles = -(-kv_len // 16)
    positions = start + np.arange(rows)[:, None]
    complete = np.arange(n_tiles * 4)[None] < (positions + 1) // 4
    picked = (rng.random((rows, n_tiles * 4)) < 0.1) & complete
    blocks = mx.array(picked.reshape(rows, n_tiles, 4)).astype(mx.uint8)
    bits = mx.array([1, 2, 4, 8], dtype=mx.uint8)
    tiles = (blocks * bits).sum(axis=-1).astype(mx.uint8)

    scale = 1 / 16
    exact = qsa_exact.attend_exact(queries, keys, values, tiles, start, scale)
    # mlx-lm's wrapper, as the dense path calls it: it forces the fused kernel, whose bits
    # the exact kernel copies (MLX itself takes the unfused path at head_dim 256).
    dense = scaled_dot_product_attention(
        queries,
        keys,
        values,
        cache=None,
        scale=scale,
        mask=_tiles_mask(tiles, start, kv_len)[None, None],
    )
    mx.eval(exact, dense)
    assert not bool(mx.any(mx.isnan(exact)).item())
    assert _same_bits(exact, dense) == 1.0
