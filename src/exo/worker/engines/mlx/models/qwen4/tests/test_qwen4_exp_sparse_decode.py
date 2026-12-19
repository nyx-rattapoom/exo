# pyright: reportAny=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportPrivateUsage=false, reportUnusedFunction=false
"""Sparse decode attention in qwen4_exp (EXO_QSA_SPARSE): decode and verify steps attend to
the indexer's selected keys gathered, and the indexer reuses the pooled keys of complete
blocks. Checked against the dense path (a mask over every key) on the tiny model of
test_qwen4_exp.py, on the CPU so that only rounding separates the two."""

from collections.abc import Generator
from copy import deepcopy
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from exo.worker.engines.mlx.models.qwen4 import qwen4_exp
from exo.worker.engines.mlx.models.qwen4.qwen4_exp import (
    QSAIndexer,
    QSAKVCache,
    TextArgs,
)
from exo.worker.engines.mlx.models.qwen4.tests.test_qwen4_exp import (
    TINY,
    _attached_tiny_model,
)


@pytest.fixture(autouse=True)
def _on_the_cpu() -> Generator[None]:
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(device)


def _close(a: mx.array, b: mx.array, rel: float = 1e-4) -> bool:
    scale = max(float(mx.abs(b).max().item()), 1e-6)
    return float(mx.abs(a - b).max().item()) <= rel * scale


@pytest.mark.parametrize("rows", [1, 2, 3])
def test_selected_keys_are_the_ones_the_mask_marks(rows: int) -> None:
    indexer = QSAIndexer(TextArgs.from_dict(TINY), rotary_dims=8)
    x = mx.random.normal((1, 47, 64))
    mask = indexer.select(x, None)
    assert mask is not None
    keep = np.array(mask[0, 0])
    # rows before, at and after the selection starts (16 keys), and across block edges
    for start in (14, 17, 39, 40, 41, 44):
        cache = QSAKVCache()
        indexer.select(x[:, :start], cache)
        cache.offset = start  # the attention layer advances it after the indexer
        selected = indexer.select_keys(x[:, start : start + rows], cache)
        assert len(selected) == rows
        for i, positions in enumerate(selected):
            want = np.nonzero(keep[start + i, : start + i + 1])[0]
            if positions is None:  # dense: every key up to the row
                assert len(want) == start + i + 1, (start, i)
            else:
                np.testing.assert_array_equal(np.array(positions), want)


def _pooled(cache: QSAKVCache) -> mx.array:
    """The set blocks of the cache's pooled buffer."""
    assert cache.pooled is not None
    return cache.pooled[:, : cache.pooled_blocks]


def _pooled_from_scratch(indexer: QSAIndexer, cache: QSAKVCache, stop: int) -> mx.array:
    assert cache.index_keys is not None
    blocks = indexer._pool(cache.index_keys[:, :stop], 0, stop // indexer.ratio)
    return blocks.astype(mx.float32)


def test_pooled_blocks_are_reused_and_rebuilt_when_the_keys_change() -> None:
    indexer = QSAIndexer(TextArgs.from_dict(TINY), rotary_dims=8)
    x = mx.random.normal((1, 300, 64))
    cache = QSAKVCache()
    for start, stop in ((0, 37), (37, 38), (38, 100), (100, 261)):  # 261 grows past 256
        indexer.select(x[:, start:stop], cache)
        cache.offset = stop
        assert cache.pooled_blocks == stop // indexer.ratio
        assert _close(_pooled(cache), _pooled_from_scratch(indexer, cache, stop), 1e-6)
    # a trim (a rejected draft, a prefix-cache restore) re-pools the blocks after it
    cache.trim(30)
    indexer.select(x[:, 231:232], cache)
    cache.offset = 232
    assert cache.pooled_blocks == 58
    assert _close(_pooled(cache), _pooled_from_scratch(indexer, cache, 232), 1e-6)
    # a copy (the prefix cache's) keeps them in step with its own keys
    copy = deepcopy(cache)
    assert copy.pooled_from is copy.index_keys
    indexer.select(x[:, 232:233], copy)


def test_pooled_keys_are_float32_in_a_buffer_grown_in_steps() -> None:
    """The cache keeps the pooled keys as float32 (exactly the bfloat16 blocks the indexer
    pools, converted), in a buffer that decode steps write their completed blocks into
    and that grows only when they run past it."""
    indexer = QSAIndexer(TextArgs.from_dict(TINY), rotary_dims=8)
    indexer.set_dtype(mx.bfloat16)
    x = mx.random.normal((1, 1100, 64)).astype(mx.bfloat16)
    cache = QSAKVCache()
    indexer.select(x[:, :40], cache)
    cache.offset = 40
    assert cache.pooled is not None and cache.pooled.dtype == mx.float32
    assert cache.pooled.shape[1] == cache.step  # 10 blocks, one step's room
    buffers: list[int] = []
    start = 40
    for rows in [1, 2, 3, 2, 1, 3] * 85:  # past 256 blocks (1024 keys)
        indexer.select_keys(x[:, start : start + rows], cache)
        start += rows
        cache.offset = start
        assert cache.pooled.dtype == mx.float32
        if not buffers or cache.pooled.shape[1] != buffers[-1]:
            buffers.append(cache.pooled.shape[1])
    assert start > indexer.ratio * cache.step
    assert cache.index_keys is not None and cache.index_keys.dtype == mx.bfloat16
    assert buffers == [cache.step, 2 * cache.step], buffers
    assert cache.pooled_blocks == start // indexer.ratio
    assert mx.array_equal(_pooled(cache), _pooled_from_scratch(indexer, cache, start))


def test_a_prefix_cache_copy_carries_the_pooled_buffer() -> None:
    """The prefix cache stores and restores deep copies: a copy keeps its own pooled
    buffer, in step with its own keys, so a restored cache picks the same keys without
    pooling its blocks again."""
    indexer = QSAIndexer(TextArgs.from_dict(TINY), rotary_dims=8)
    x = mx.random.normal((1, 120, 64))
    cache = QSAKVCache()
    indexer.select(x[:, :100], cache)
    cache.offset = 100
    copy = deepcopy(cache)
    assert copy.pooled is not None and copy.pooled is not cache.pooled
    assert copy.pooled_blocks == cache.pooled_blocks == 25
    assert mx.array_equal(_pooled(copy), _pooled(cache))
    pooled = copy.pooled
    want = indexer.select_keys(x[:, 100:103], cache)
    got = indexer.select_keys(x[:, 100:103], copy)
    assert copy.pooled is pooled  # written in place, not pooled again from scratch
    for a, b in zip(got, want, strict=True):
        assert a is not None and b is not None and mx.array_equal(a, b)


@pytest.mark.parametrize("rows", [2, 3])
def test_select_keys_picks_every_rows_blocks_in_one_selection(
    monkeypatch: pytest.MonkeyPatch, rows: int
) -> None:
    """A verify step's rows get their top blocks from one _top_blocks call, as select's
    rows do, not one call each."""
    indexer = QSAIndexer(TextArgs.from_dict(TINY), rotary_dims=8)
    x = mx.random.normal((1, 64, 64))
    cache = QSAKVCache()
    indexer.select(x[:, :50], cache)
    cache.offset = 50
    calls: list[int] = []
    top_blocks = indexer._top_blocks

    def counted(
        queries: mx.array, pooled: mx.array, offset: int
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        calls.append(int(queries.shape[1]))
        return top_blocks(queries, pooled, offset)

    monkeypatch.setattr(indexer, "_top_blocks", counted)
    selected = indexer.select_keys(x[:, 50 : 50 + rows], cache)
    assert all(positions is not None for positions in selected)
    assert calls == [rows]


def test_top_blocks_are_the_same_for_bfloat16_and_float32_pooled_keys() -> None:
    """Scoring the float32 copy of the pooled keys picks exactly what scoring the
    bfloat16 blocks did: the conversion is exact, and _top_blocks still takes bfloat16."""
    indexer = QSAIndexer(TextArgs.from_dict(TINY), rotary_dims=8)
    indexer.set_dtype(mx.bfloat16)
    raw_keys = mx.random.normal((1, 200, indexer.head_dim)).astype(mx.bfloat16)
    queries = mx.random.normal((1, 3, indexer.n_heads, indexer.head_dim))
    blocks = indexer._pool(raw_keys, 0, 50)
    assert blocks.dtype == mx.bfloat16
    want = indexer._top_blocks(queries.astype(mx.bfloat16), blocks, 197)
    got = indexer._top_blocks(
        queries.astype(mx.bfloat16), blocks.astype(mx.float32), 197
    )
    for a, b in zip(got, want, strict=True):
        assert mx.array_equal(a, b)


@pytest.mark.parametrize("prefilled", [10, 40], ids=["dense", "sparse selection"])
def test_sparse_decode_matches_the_dense_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prefilled: int
) -> None:
    model = _attached_tiny_model(tmp_path)
    tokens = [int(t) for t in np.random.default_rng(3).integers(0, 240, size=80)]
    outputs: dict[bool, list[mx.array]] = {}
    for sparse in (False, True):
        monkeypatch.setattr(qwen4_exp, "_QSA_SPARSE", sparse)
        cache = model.make_cache()
        model(mx.array([tokens[:prefilled]]), cache)
        steps = [
            model(mx.array([[t]]), cache) for t in tokens[prefilled : prefilled + 30]
        ]
        # and a 3-row call (a verify step's shape) after them
        steps.append(model(mx.array([tokens[prefilled + 30 : prefilled + 33]]), cache))
        outputs[sparse] = steps
    for i, (dense, sparse) in enumerate(
        zip(outputs[False], outputs[True], strict=True)
    ):
        assert _close(sparse, dense), i
