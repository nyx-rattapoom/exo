# pyright: reportPrivateUsage=false
"""Sparse attention that reads the picked keys in place (qsa_in_place.py): prefill past
EXO_QSA_SPARSE_PREFILL_FROM and decode steps of two and three rows. On the CPU: which keys
it is told to read, in which order, and when it runs, with a stand-in for the kernel. On an
M4: the bits, against gathering the keys."""

from pathlib import Path
from typing import cast

import mlx.core as mx
import numpy as np
import pytest

from exo.worker.engines.mlx.models.qwen4 import qsa_in_place, qwen4_exp
from exo.worker.engines.mlx.models.qwen4.tests.test_qwen4_exp import (
    TINY,
    _attached_tiny_model,
)
from exo.worker.engines.mlx.models.qwen4.tests.test_qwen4_exp_exact_prefill import (
    SERVED,
    _prefill,
    _same_bits,
)

on_the_proven_gpu = pytest.mark.skipif(
    not qsa_in_place.serves_in_place(16, 2, 256, mx.bfloat16),
    reason="needs the GPU and the MLX version the in-place kernel is proven for",
)


def _gathered(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    positions: mx.array,
    scale: float,
) -> mx.array:
    """What attend_picked stands for: each row over a copy of its keys, in their order."""
    rows: list[mx.array] = []
    for row in range(int(queries.shape[2])):
        slots = np.array(positions[row])
        picked = mx.array(slots[slots >= 0])
        rows.append(
            mx.fast.scaled_dot_product_attention(
                queries[:, :, row : row + 1],
                mx.take(keys, picked, axis=2),
                mx.take(values, picked, axis=2),
                scale=scale,
            )
        )
    return mx.concatenate(rows, axis=2)


def _use_a_stand_in(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Gather instead of the kernel, for any shape and device. The rows of each call."""
    calls: list[int] = []

    def stand_in(
        queries: mx.array,
        keys: mx.array,
        values: mx.array,
        positions: mx.array,
        scale: float,
        shared: int,
    ) -> mx.array:
        assert positions.dtype == mx.int32
        assert int(positions.max().item()) < keys.shape[2]
        assert shared in (1, 2, 4, 8)
        calls.append(int(queries.shape[2]))
        return _gathered(queries, keys, values, positions, scale)

    def always(*_: object) -> bool:
        return True

    monkeypatch.setattr(qwen4_exp, "attend_picked", stand_in)
    monkeypatch.setattr(qwen4_exp, "serves_in_place", always)
    return calls


@pytest.mark.parametrize("rows", [1, 2, 3])
def test_the_slots_are_the_selected_keys_in_their_order(rows: int) -> None:
    indexer = qwen4_exp.QSAIndexer(qwen4_exp.TextArgs.from_dict(TINY), rotary_dims=8)
    x = mx.random.normal((1, 60, 64))
    for start in (
        19,
        20,
        39,
        40,
        41,
        42,
        57,
    ):  # 5 complete blocks and more, 4 are picked
        lists, arrays = qwen4_exp.QSAKVCache(), qwen4_exp.QSAKVCache()
        for cache in (lists, arrays):
            indexer.select(x[:, :start], cache)
            cache.offset = start
        new = x[:, start : start + rows]
        slots = cast(list[list[int]], indexer.select_slots(new, arrays).tolist())
        assert len(slots) == rows
        for row, want in zip(slots, indexer.select_keys(new, lists), strict=True):
            assert want is not None
            keys = cast(list[int], want.tolist())
            assert row == keys + [-1] * (indexer.row_keys - len(keys))
        assert arrays.pooled_blocks == lists.pooled_blocks


def test_prefill_reads_in_place_where_it_gathered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _attached_tiny_model(tmp_path)
    calls = _use_a_stand_in(monkeypatch)
    monkeypatch.setattr(qwen4_exp, "_QSA_SPARSE_PREFILL_FROM", 40)
    chunks = [30, 9, 11, 20]  # keys after each chunk: 30, 39, 50, 70
    monkeypatch.setattr(qwen4_exp, "_QSA_EXACT", False)
    gathered = _prefill(model, chunks)
    assert calls == []
    monkeypatch.setattr(qwen4_exp, "_QSA_EXACT", True)
    monkeypatch.setattr(qwen4_exp, "_QSA_EXACT_FROM", 1000)
    in_place = _prefill(model, chunks)
    assert calls == [11, 20]
    assert float(mx.abs(in_place - gathered).max().item()) < 1e-5


def test_parts_in_place_ask_for_buffers_of_the_same_sizes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MLX reuses a freed buffer only for nearly its own size, and these are large."""
    model = _attached_tiny_model(tmp_path)
    calls = _use_a_stand_in(monkeypatch)
    monkeypatch.setattr(qwen4_exp, "_QSA_SPARSE_PREFILL_FROM", 60)
    chunks = [30, 30, 40]
    monkeypatch.setattr(qwen4_exp, "_QSA_EXACT_FROM", 1000)
    whole = _prefill(model, chunks)
    assert calls == [30, 40]
    calls.clear()
    # 7 rows a part over the 25 blocks of the last chunk's 100 keys
    monkeypatch.setattr(qwen4_exp, "_QSA_SPARSE_PREFILL_BYTES", 7 * 25 * 48)
    scored: list[tuple[int, int]] = []
    select = qwen4_exp.QSAIndexer.select_cells

    def spy(
        self: qwen4_exp.QSAIndexer,
        queries: mx.array,
        pooled: mx.array,
        start: int,
        kv_len: int,
    ) -> tuple[mx.array, mx.array]:
        scored.append((int(queries.shape[1]), kv_len))
        return select(self, queries, pooled, start, kv_len)

    monkeypatch.setattr(qwen4_exp.QSAIndexer, "select_cells", spy)
    in_parts = _prefill(model, chunks)
    assert scored[-6:] == [(7, 100)] * 5 + [(5, 100)]
    assert float(mx.abs(in_parts - whole).max().item()) < 1e-5


def test_parts_that_copy_no_keys_are_larger() -> None:
    copied = qwen4_exp.gathered_rows(2048, 32_768, 2051, 2, 256, 2)
    in_place = qwen4_exp.gathered_rows(2048, 32_768, 2051, 2, 256, 2, copies=0)
    assert copied < 30 and in_place > 5 * copied
    assert in_place * 32_768 * 48 <= qwen4_exp._QSA_SPARSE_PREFILL_BYTES


@pytest.mark.parametrize("cached", [18, 20, 41])
def test_decode_steps_read_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cached: int
) -> None:
    """Once every row of the step selects (from 20 keys on)."""
    model = _attached_tiny_model(tmp_path)
    calls = _use_a_stand_in(monkeypatch)
    tokens = mx.array(np.random.default_rng(2).integers(0, 240, size=(1, cached + 6)))

    def steps() -> mx.array:
        cache = model.make_cache()
        model(tokens[:, :cached], cache)
        outs: list[mx.array] = []
        start = cached
        for rows in (1, 2, 3):
            outs.append(model(tokens[:, start : start + rows], cache))
            start += rows
        return mx.concatenate(outs, axis=1)

    monkeypatch.setattr(qwen4_exp, "_QSA_EXACT", False)
    gathered = steps()
    assert calls == []
    monkeypatch.setattr(qwen4_exp, "_QSA_EXACT", True)
    in_place = steps()
    # after 18 cached keys the first step sees 4 blocks, all of them picked
    assert calls == ([2, 3] if cached == 18 else [1, 2, 3])
    assert float(mx.abs(in_place - gathered).max().item()) < 1e-5


def test_other_shapes_gpus_and_versions_gather(monkeypatch: pytest.MonkeyPatch) -> None:
    gpu = mx.default_device().type == mx.DeviceType.gpu
    qsa_in_place._device_serves.cache_clear()

    def info() -> dict[str, str]:
        return {"architecture": architecture}

    def available() -> bool:
        return True

    def installed(_: str) -> str:
        return mlx

    monkeypatch.setattr(qsa_in_place, "version", installed)
    monkeypatch.setattr(mx, "device_info", info)
    monkeypatch.setattr(mx.metal, "is_available", available)
    for mlx, architecture, serves in (
        ("0.32.5", "applegpu_g16g", True),
        ("0.33.0", "applegpu_g16g", False),
        ("0.32.5.dev20261224", "applegpu_g16g", False),
        ("0.32.5", "applegpu_g16s", False),
        ("0.32.5", "applegpu_g17g", False),
    ):
        qsa_in_place._device_serves.cache_clear()
        assert qsa_in_place._device_serves() is serves, (mlx, architecture)
        served = qsa_in_place.serves_in_place(16, 2, 256, mx.bfloat16)
        assert served is (serves and gpu)
    mlx, architecture = "0.32.5", "applegpu_g16g"
    qsa_in_place._device_serves.cache_clear()
    for heads, key_heads, head_dim in ((24, 2, 256), (16, 4, 256), (16, 2, 128)):
        assert not qsa_in_place.serves_in_place(heads, key_heads, head_dim, mx.bfloat16)
    assert not qsa_in_place.serves_in_place(16, 2, 256, mx.float32)
    qsa_in_place._device_serves.cache_clear()


def _served_layer(
    cached: int, rows: int, peak: int
) -> tuple[qwen4_exp.Attention, mx.array, qwen4_exp.QSAKVCache]:
    """The served shape with random weights, ``cached`` keys and ``rows`` new inputs."""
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
    mx.clear_cache()  # exo may be serving beside this test
    return attention, x, cache


@on_the_proven_gpu
@pytest.mark.parametrize("peak", [1, 8])
@pytest.mark.parametrize("shared", [1, 2, 4, 8])
@pytest.mark.parametrize(
    ("cached", "rows"),
    [
        (34_816, 2048),  # 36,864 keys, where prefill starts to gather
        (36_861, 31),  # rows off every block edge; gathering leaves a part of one row
        (63_488, 2048),
        (2051, 1),  # decode, from the first step whose rows all select
        (2051, 2),
        (2051, 3),
        (30_001, 1),
        (30_001, 2),
        (30_002, 3),
        (30_003, 3),
    ],
)
def test_reading_in_place_gives_the_bits_of_gathering(
    monkeypatch: pytest.MonkeyPatch, cached: int, rows: int, shared: int, peak: int
) -> None:
    """The control attends to the key behind each picked one."""
    attention, x, cache = _served_layer(cached, rows, peak)
    monkeypatch.setattr(qwen4_exp, "_SHARED_HEADS", shared)
    calls: list[int] = []
    kernel = qsa_in_place.attend_picked
    wrong = False

    def spy(
        queries: mx.array,
        keys: mx.array,
        values: mx.array,
        positions: mx.array,
        scale: float,
        shared: int,
    ) -> mx.array:
        calls.append(int(queries.shape[2]))
        if wrong:
            behind = (positions + 1) % cached
            positions = mx.where(positions < 0, positions, behind)
        return kernel(queries, keys, values, positions, scale, shared)

    monkeypatch.setattr(qwen4_exp, "attend_picked", spy)

    def attend(in_place: bool) -> mx.array:
        monkeypatch.setattr(qwen4_exp, "_QSA_EXACT", in_place)
        out = attention(x, "causal", cache)
        mx.eval(out)
        cache.trim(rows)
        return out

    gathered = attend(False)
    assert calls == []
    assert _same_bits(attend(True), gathered) == 1.0
    assert sum(calls) == rows
    wrong = True
    assert _same_bits(attend(True), gathered) < 1.0


@on_the_proven_gpu
@pytest.mark.parametrize("shared", [1, 2, 4, 8])
def test_no_key_past_the_last_is_read(shared: int) -> None:
    """NaN lies right behind the last key, which every row reads."""
    n_keys, rows, slots = 36_867, 3, 2051
    mx.random.seed(shared)
    rng = np.random.default_rng(shared)

    def poisoned() -> mx.array:
        real = mx.random.normal((1, 2, n_keys, 256)).astype(mx.bfloat16)
        poison = mx.full((1, 2, 64, 256), float("nan"), dtype=mx.bfloat16)
        return mx.concatenate([real, poison], axis=2)[:, :, :n_keys]

    keys, values = poisoned(), poisoned()
    queries = mx.random.normal((1, 16, rows, 256)).astype(mx.bfloat16)
    picked = np.stack([rng.permutation(n_keys)[:slots] for _ in range(rows)])
    picked[:, 7] = n_keys - 1
    picked[1, -3:] = -1  # padded, as a decode step's shorter rows
    picked[2, 100:140] = -1
    positions = mx.array(picked.astype(np.int32))
    out = qsa_in_place.attend_picked(queries, keys, values, positions, 1 / 16, shared)
    want = _gathered(queries, keys, values, positions, 1 / 16)
    mx.eval(out, want)
    assert not bool(mx.any(mx.isnan(out)).item())
    # Leaving out slots in the middle moves the later ones to other sums, so not row 2
    assert _same_bits(out[:, :, :2], want[:, :, :2]) == 1.0
