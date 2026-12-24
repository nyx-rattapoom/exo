# pyright: reportUnusedFunction=false, reportPrivateUsage=false
"""Prefill attends in slices of query rows (qwen4_exp.attention_rows, EXO_ATTN_SLICE_BYTES):
the same output as attending with every row at once, with and without a cache, before and
after the indexer starts selecting keys. Past EXO_QSA_SPARSE_PREFILL_FROM keys it attends to
the selected keys gathered, in parts (qwen4_exp.gathered_rows): the same output as the dense
masked path. On the CPU, where only rounding separates them."""

from collections.abc import Generator
from pathlib import Path
from typing import cast

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.base import create_attention_mask, create_ssm_mask

from exo.worker.engines.mlx.models.qwen4 import qwen4_exp
from exo.worker.engines.mlx.models.qwen4.tests.test_qwen4_exp import (
    EOS,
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


def test_slices_are_sized_to_the_budget() -> None:
    budget = qwen4_exp._ATTN_SLICE_BYTES
    per_pair = qwen4_exp._BYTES_PER_QUERY_KEY
    assert qwen4_exp.attention_rows(4096, budget // (per_pair * 1000)) == 1000
    assert qwen4_exp.attention_rows(100, 1000) == 100  # a short prompt is one slice
    assert qwen4_exp.attention_rows(4096, 10**9) == 16  # at least 16 rows


@pytest.mark.parametrize("budget", [1 << 28, 1 << 30, 1 << 31, 1 << 32, 1 << 40])
def test_the_slice_size_leaves_the_same_rows_to_the_vector_kernel(
    monkeypatch: pytest.MonkeyPatch, budget: int
) -> None:
    """MLX rounds slices of up to 8 rows differently: they are those of 1 GiB slices,
    whatever the slice size, or it would change the answers."""
    monkeypatch.setattr(qwen4_exp, "_ATTN_SLICE_BYTES", budget)
    short = 0
    for length in (2, 8, 9, 16, 17, 209, 512, 1263, 1290, 2047, 2048):
        for kv_len in range(length, 36_864, 97):
            slices = qwen4_exp.attention_slices(length, kv_len)
            assert [row for a, b in slices for row in range(a, b)] == [*range(length)]
            rows = max(16, min(length, (1 << 30) // (160 * kv_len)))
            today = [(a, min(length, a + rows)) for a in range(0, length, rows)]
            if budget == 1 << 30:
                assert slices == today
            vector = [(a, b) for a, b in today if b - a <= 8]
            assert [(a, b) for a, b in slices if b - a <= 8] == vector
            largest = qwen4_exp.attention_rows(length, kv_len)
            assert max(b - a for a, b in slices) <= largest + 8
            short += len(vector)
    assert short > 100


@pytest.mark.parametrize("chunks", [[70], [9, 30, 1, 30], [41, 29]])
def test_sliced_prefill_matches_one_slice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, chunks: list[int]
) -> None:
    model = _attached_tiny_model(tmp_path)
    tokens = np.random.default_rng(1).integers(0, 240, size=(1, 70))
    tokens[0, 23] = EOS
    outputs: dict[int, mx.array] = {}
    for budget in (1 << 40, 1):  # every row at once; then 16-row slices
        monkeypatch.setattr(qwen4_exp, "_ATTN_SLICE_BYTES", budget)
        cache = model.make_cache()
        parts: list[mx.array] = []
        start = 0
        for length in chunks:
            parts.append(model(mx.array(tokens[:, start : start + length]), cache))
            start += length
        outputs[budget] = mx.concatenate(parts, axis=1)
    whole, sliced = outputs[1 << 40], outputs[1]
    assert float(mx.abs(sliced - whole).max().item()) < 1e-5, chunks


# Sparse prefill (qwen4_exp._QSA_SPARSE_PREFILL): past a key threshold each prefill row
# attends to its selected keys, gathered in parts, instead of a mask over every key. The
# tiny model's indexer keeps 4 blocks of 4 keys a row, so it selects from 20 keys on.


def _spy_gathered(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Rows attended through the gathered path, one entry per part."""
    parts: list[int] = []
    original = qwen4_exp.Attention._attend_gathered

    def spy(
        self: qwen4_exp.Attention,
        queries: mx.array,
        keys: mx.array,
        values: mx.array,
        cells: mx.array,
        attended: mx.array,
    ) -> mx.array:
        parts.append(int(queries.shape[2]))
        return original(self, queries, keys, values, cells, attended)

    monkeypatch.setattr(qwen4_exp.Attention, "_attend_gathered", spy)
    return parts


def _prefill(
    model: qwen4_exp.Model, tokens: qwen4_exp.IntArray, chunks: list[int]
) -> mx.array:
    cache = model.make_cache()
    parts: list[mx.array] = []
    start = 0
    for length in chunks:
        parts.append(model(mx.array(tokens[:, start : start + length]), cache))
        start += length
    return mx.concatenate(parts, axis=1)


def _tokens(length: int) -> qwen4_exp.IntArray:
    tokens = np.random.default_rng(1).integers(0, 240, size=(1, length))
    tokens[0, 23] = EOS
    return tokens


def test_parts_are_sized_to_the_budget() -> None:
    # Qwen4-35B-A3B at 160k keys: 2 key heads of 256, bf16, 2,051 keys a row; a part's
    # peak is about twice its gathered keys and values plus the selection (measured)
    per_row = 2 * 2 * 2 * 2051 * 256 * 2 + 40_000 * 48
    rows = qwen4_exp.gathered_rows(2048, 40_000, 2051, 2, 256, 2)
    assert rows == qwen4_exp._QSA_SPARSE_PREFILL_BYTES // per_row
    assert rows * per_row <= qwen4_exp._QSA_SPARSE_PREFILL_BYTES
    assert qwen4_exp.gathered_rows(100, 64, 19, 2, 32, 4) == 100  # one part
    assert qwen4_exp.gathered_rows(2048, 10**9, 2051, 2, 256, 2) == 1


@pytest.mark.parametrize("rows", [1, 5, 16])
def test_selected_cells_are_the_keys_the_mask_marks(rows: int) -> None:
    indexer = qwen4_exp.QSAIndexer(qwen4_exp.TextArgs.from_dict(TINY), rotary_dims=8)
    x = mx.random.normal((1, 70, 64))
    queries, raw_keys, _ = indexer._queries_and_keys(x, None)
    pooled = indexer.pooled_keys(raw_keys, None, 0)
    assert indexer.row_keys == 4 * 4 + 3
    # parts that start before, at and after the selection starts, and across block edges
    for start in (14, 17, 19, 20, 39, 40, 41, 50):
        stop = min(70, start + rows)
        if stop // indexer.ratio <= indexer.block_topk:
            continue  # dense: no selection yet
        mask = indexer.select_rows(queries[:, start:stop], pooled, start, stop)
        assert mask is not None
        cells, attended = indexer.select_cells(
            queries[:, start:stop], pooled, start, stop
        )
        assert cells.shape == attended.shape == (stop - start, indexer.row_keys)
        assert int(cells.max().item()) < stop
        keep = cast(list[list[bool]], mask[0, 0].tolist())
        cell_rows = cast(list[list[int]], cells.tolist())
        attended_rows = cast(list[list[bool]], attended.tolist())
        for row in range(stop - start):
            picked = [
                cell
                for cell, used in zip(cell_rows[row], attended_rows[row], strict=True)
                if used
            ]
            assert len(set(picked)) == len(picked)  # no key twice
            want = [key for key, used in enumerate(keep[row]) if used]
            assert sorted(picked) == want, (start, row)


@pytest.mark.parametrize("chunks", [[70], [9, 30, 1, 30], [41, 29], [22, 7, 41]])
# The tiny float32 model counts ~20 KB a row: 64000 bytes are parts of 3 rows
@pytest.mark.parametrize("budget", [1 << 40, 1, 64_000])
def test_sparse_prefill_matches_the_dense_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    chunks: list[int],
    budget: int,
) -> None:
    """Whole chunks, one row per part and a few rows per part (parts that cross the
    chunk's block edges), against the dense masked path."""
    model = _attached_tiny_model(tmp_path)
    tokens = _tokens(70)
    gathered = _spy_gathered(monkeypatch)
    monkeypatch.setattr(qwen4_exp, "_QSA_SPARSE_PREFILL", False)
    dense = _prefill(model, tokens, chunks)
    assert gathered == []
    monkeypatch.setattr(qwen4_exp, "_QSA_SPARSE_PREFILL", True)
    monkeypatch.setattr(qwen4_exp, "_QSA_SPARSE_PREFILL_FROM", 0)
    monkeypatch.setattr(qwen4_exp, "_QSA_SPARSE_PREFILL_BYTES", budget)
    sparse = _prefill(model, tokens, chunks)
    assert gathered, chunks
    if budget == 1:
        assert set(gathered) == {1}
    elif budget == 64_000:
        assert max(gathered) == 3, gathered  # parts of 3 rows, across block edges
    assert float(mx.abs(sparse - dense).max().item()) < 1e-5, (chunks, budget)


@pytest.mark.parametrize("threshold", [35, 39, 40])
def test_sparse_prefill_starts_at_the_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, threshold: int
) -> None:
    """A chunk gathers once its keys (cached plus new) reach the threshold, and gives the
    dense path's output on either side of it."""
    model = _attached_tiny_model(tmp_path)
    tokens = _tokens(70)
    chunks = [31, 4, 4, 4, 27]  # keys after each chunk: 31, 35, 39, 43, 70
    monkeypatch.setattr(qwen4_exp, "_QSA_SPARSE_PREFILL", False)
    dense = _prefill(model, tokens, chunks)
    monkeypatch.setattr(qwen4_exp, "_QSA_SPARSE_PREFILL", True)
    monkeypatch.setattr(qwen4_exp, "_QSA_SPARSE_PREFILL_FROM", threshold)
    gathered = _spy_gathered(monkeypatch)
    sparse = _prefill(model, tokens, chunks)
    # one attention layer, one part a chunk: the chunks whose keys reach the threshold
    want = [
        length
        for length, keys in zip(chunks, [31, 35, 39, 43, 70], strict=True)
        if keys >= threshold
    ]
    assert gathered == want
    assert float(mx.abs(sparse - dense).max().item()) < 1e-5, threshold


def _staged_prefill(
    model: qwen4_exp.Model, tokens: qwen4_exp.IntArray, chunks: list[int], split: int
) -> mx.array:
    """Prefill as a two-stage pipeline: layers ``[:split]`` then ``[split:]``, each stage
    with its own caches and masks (as fix_qwen4_exp_pipeline_shard gives a stage), the
    hidden streams evaluated between them as the ranks' hand-off does."""
    inner = model.model
    cache = model.make_cache()
    stages = [(0, split), (split, len(model.layers))]
    outputs: list[mx.array] = []
    start = 0
    for length in chunks:
        inputs = mx.array(tokens[:, start : start + length])
        start += length
        ids = np.array(inputs, dtype=np.int64)
        h = mx.tile(inner.embed_tokens(inputs), (1, 1, inner.args.hc_count))
        for first, last in stages:
            layers = model.layers[first:last]
            caches = cache[first:last]
            attention = next(i for i, layer in enumerate(layers) if not layer.is_linear)
            linear = next(i for i, layer in enumerate(layers) if layer.is_linear)
            fa_mask = create_attention_mask(h, caches[attention])
            ssm_mask = create_ssm_mask(h, caches[linear])
            for layer, layer_cache in zip(layers, caches, strict=True):
                h = layer(h, ssm_mask if layer.is_linear else fa_mask, layer_cache, ids)
            mx.eval(h)
        mixed, _ = inner.hyper_connection_mixer.mix(h)
        outputs.append(model.language_model.lm_head(mixed))
    return mx.concatenate(outputs, axis=1)


@pytest.mark.parametrize("split", [4, 6])
def test_sparse_prefill_matches_the_dense_path_on_pipeline_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, split: int
) -> None:
    """Two attention layers (3 and 7) of an 8-layer model, on two pipeline stages: each
    stage's layers gather from their own caches."""
    config = {
        **TINY,
        "num_hidden_layers": 8,
        "layer_types": cast(list[str], TINY["layer_types"]) * 2,
    }
    model = _attached_tiny_model(tmp_path, text_config=config)
    tokens = _tokens(70)
    chunks = [30, 17, 23]
    monkeypatch.setattr(qwen4_exp, "_QSA_SPARSE_PREFILL", False)
    whole = _prefill(model, tokens, chunks)
    staged_dense = _staged_prefill(model, tokens, chunks, split)
    assert float(mx.abs(staged_dense - whole).max().item()) < 1e-5
    monkeypatch.setattr(qwen4_exp, "_QSA_SPARSE_PREFILL", True)
    monkeypatch.setattr(qwen4_exp, "_QSA_SPARSE_PREFILL_FROM", 0)
    monkeypatch.setattr(qwen4_exp, "_QSA_SPARSE_PREFILL_BYTES", 64_000)
    gathered = _spy_gathered(monkeypatch)
    staged = _staged_prefill(model, tokens, chunks, split)
    assert max(gathered) == 3 and len(gathered) > 2 * len(
        chunks
    )  # both layers, parts of 3
    assert float(mx.abs(staged - whole).max().item()) < 1e-5, split
