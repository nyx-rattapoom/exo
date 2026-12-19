# pyright: reportPrivateUsage=false, reportAny=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownVariableType=false, reportUnknownLambdaType=false
"""The n-gram table's read-ahead (qwen4_exp._PageReader, EXO_NGRAM_READAHEAD): it reads
the pages the rows lie in and nothing else, and the rows, and so the model's outputs,
are the same with it as without it, for every table layout exo reads."""

import os
from collections.abc import Callable
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from exo.download import store
from exo.shared.types.common import ModelId
from exo.worker.engines.mlx.models.qwen4 import qwen4_exp
from exo.worker.engines.mlx.models.qwen4.loading import attach_ngram_table
from exo.worker.engines.mlx.models.qwen4.qwen4_exp import (
    Model,
    NGramTable,
    _PageReader,
    packed_table_path,
    write_packed_table,
)
from exo.worker.engines.mlx.models.qwen4.tests.test_qwen4_exp import (
    EOS,
    PLE_PREFIX,
    _tiny_model,
    _write_table,
)
from exo.worker.engines.mlx.models.qwen4.tests.test_qwen4_moe import (
    EIGHT_BIT,
    _card,
    _write_per_head_table,
)

PAGE = qwen4_exp._PAGE_BYTES


def _spy_reads(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int, int]]:
    """Every os.pread from here on, as (fd, bytes, offset)."""
    reads: list[tuple[int, int, int]] = []
    pread = os.pread

    def spy(fd: int, length: int, offset: int) -> bytes:
        reads.append((fd, length, offset))
        return pread(fd, length, offset)

    monkeypatch.setattr(qwen4_exp.os, "pread", spy)
    return reads


@pytest.mark.parametrize("stride", [144, 72, 3 * PAGE + 100])
def test_read_ahead_reads_one_byte_of_each_page_the_rows_lie_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stride: int
) -> None:
    """Rows of an array that starts inside a page (a safetensors header before it), of
    rows narrower than a page, straddling pages, and wider than several pages."""
    header = 1000
    rows = 4 * PAGE // stride + 40
    path = tmp_path / "rows.bin"
    path.write_bytes(os.urandom(header + rows * stride))
    array = np.memmap(
        path, dtype=np.uint8, mode="r", offset=header, shape=(rows, stride)
    )
    wanted = np.array([0, 1, rows // 2, rows - 1], dtype=np.int64)
    reads = _spy_reads(monkeypatch)
    _PageReader(4)([(array, wanted)])

    expected = {
        byte // PAGE * PAGE
        for row in wanted.tolist()
        for byte in range(header + row * stride, header + (row + 1) * stride)
    }
    assert sorted(offset for _, _, offset in reads) == sorted(expected)
    assert {length for _, length, _ in reads} == {1}
    # Arrays that aren't memory maps (nothing to read ahead) are passed over
    reads.clear()
    _PageReader(4)([(np.zeros((4, 8)), wanted[:2])])
    assert reads == []


def _tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str
) -> tuple[Model, Callable[[], None], list[Path]]:
    """The tiny model and how to attach its table in ``layout``, and the files the rows
    must be read from."""
    models = tmp_path / "models"
    monkeypatch.setattr(store, "writable_dirs", lambda: (models,))
    monkeypatch.setattr(store, "read_only_dirs", lambda: ())
    monkeypatch.setattr(store, "default_dir", lambda: models)
    monkeypatch.setattr(qwen4_exp, "_PACKED_ROOT", tmp_path / "ngram")
    model = _tiny_model()
    ple = model.layers[1].ple
    assert ple is not None
    embedding = ple.ple_embedding
    sizes = [int(s) for s in embedding.hasher.sizes.tolist()]
    mx.random.seed(5)
    table = mx.random.normal((embedding.hasher.rows, embedding.width)) * 0.5
    own = tmp_path / "model"
    if layout == "float":  # the official layout, unquantised
        _write_table(own, table, 4, quantized=False, prefix=PLE_PREFIX)
        return (
            model,
            lambda: model.attach_ngram_table(own, prewarm=False),
            [own / "table.safetensors"],
        )
    _write_per_head_table(own, table[: sum(sizes)], sizes)
    if layout == "per_head":  # 4-bit, read from the checkpoint's own shards
        return (
            model,
            lambda: model.attach_ngram_table(own, prewarm=False),
            [own / "table.safetensors"],
        )
    if layout == "packed":  # EXO_NGRAM_PACKED=1, production's
        plain = NGramTable(own, PLE_PREFIX, embedding.width)
        out = packed_table_path(own, PLE_PREFIX)
        write_packed_table(plain, out, chunk_rows=1000)
        monkeypatch.setenv("EXO_NGRAM_PACKED", "1")
        return model, lambda: model.attach_ngram_table(own, prewarm=False), [out]
    # The card's ngram_table: an 8-bit table of another checkpoint, packed too
    eight = models / ModelId(EIGHT_BIT).normalize()
    _write_table(eight, table, 2, quantized=True, prefix=PLE_PREFIX)
    write_packed_table(
        NGramTable(eight, PLE_PREFIX, embedding.width),
        packed_table_path(eight, PLE_PREFIX),
        chunk_rows=1000,
    )
    monkeypatch.setenv("EXO_NGRAM_PACKED", "1")
    return (
        model,
        lambda: attach_ngram_table(model, own, _card(EIGHT_BIT)),
        [packed_table_path(eight, PLE_PREFIX)],
    )


def _prefill_and_decode(model: Model, tokens: np.ndarray) -> list[mx.array]:
    """Prefill in chunks of 32 (the last one partial), then 6 decode steps."""
    cache = model.make_cache()
    outputs: list[mx.array] = []
    prompt = tokens[:, :-6]
    for start in range(0, prompt.shape[1], 32):
        outputs.append(model(mx.array(prompt[:, start : start + 32]), cache))
    for step in range(6, 0, -1):
        outputs.append(model(mx.array(tokens[:, -step:][:, :1]), cache))
    mx.eval(*outputs)
    return outputs


@pytest.mark.parametrize("layout", ["per_head", "packed", "float", "card_table"])
def test_read_ahead_gives_the_rows_and_outputs_of_the_plain_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    """Prefill over chunk boundaries and a last partial chunk, then decode: the logits
    are bit for bit those without read-ahead, and the pages read ahead are the table's
    (the card's table's, not the model's own)."""
    model, attach, files = _tables(tmp_path, monkeypatch, layout)
    monkeypatch.setattr(qwen4_exp, "_READAHEAD_FROM", 1)  # the tiny model's rows too
    rng = np.random.default_rng(2)
    tokens = rng.integers(0, 240, size=(1, 32 * 3 + 7 + 6))
    tokens[0, 40] = EOS

    monkeypatch.setenv("EXO_NGRAM_READAHEAD", "0")
    attach()
    reads = _spy_reads(monkeypatch)
    plain = _prefill_and_decode(model, tokens)
    assert reads == []

    monkeypatch.setenv("EXO_NGRAM_READAHEAD", "1")
    attach()
    ple = model.layers[1].ple
    assert ple is not None and ple.ple_embedding.table is not None
    table = ple.ple_embedding.table
    assert table.files == files
    ahead = _prefill_and_decode(model, tokens)
    assert len(reads) > 0
    assert table._readahead is not None
    assert {Path(name) for name in table._readahead._fds} == set(files)
    for with_ahead, without in zip(ahead, plain, strict=True):
        assert mx.array_equal(with_ahead, without).item()


@pytest.mark.parametrize("decode_ids", [16, 48])
def test_decode_sized_calls_are_read_ahead_with_the_same_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, decode_ids: int
) -> None:
    """A decode step's row ids (16 a token, 48 for an MTP verify of three) are read ahead
    and give the rows of the plain read; a call of fewer than 16 unique row ids, however
    many ids repeat, is read without read-ahead."""
    model, attach, _ = _tables(tmp_path, monkeypatch, "packed")
    attach()
    ple = model.layers[1].ple
    assert ple is not None and ple.ple_embedding.table is not None
    table = ple.ple_embedding.table
    assert qwen4_exp._READAHEAD_FROM == 16
    ids = np.arange(0, 2 * decode_ids, 2, dtype=np.int64)
    expected = table(ids)
    reads = _spy_reads(monkeypatch)
    np.testing.assert_array_equal(table(ids[:15]), expected[:15])
    np.testing.assert_array_equal(
        table(np.tile(ids[:15], 4)), np.tile(expected[:15], (4, 1))
    )
    assert reads == []
    np.testing.assert_array_equal(table(ids), expected)
    assert len(reads) > 0

    monkeypatch.setenv("EXO_NGRAM_READAHEAD", "0")
    attach()
    plain = ple.ple_embedding.table
    assert plain is not None and plain._readahead is None
    np.testing.assert_array_equal(plain(ids), expected)
