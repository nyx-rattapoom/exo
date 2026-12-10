# pyright: reportPrivateUsage=false, reportAny=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownVariableType=false, reportUnknownLambdaType=false
"""Qwen4 MoE (config model_type ``qwen4_moe``, Qwen4-35B-A3B): the qwen4_exp architecture
under another name, with mlx-community's per-head n-gram table layout."""

import hashlib
import json
import os
from pathlib import Path
from typing import Any, final

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten
from transformers.utils.chat_template_utils import (
    _compile_jinja_template,
)

from exo.download import store
from exo.shared.models.model_cards import ModelCard, ModelTask
from exo.shared.types.backends import Backend
from exo.shared.types.common import ModelId
from exo.shared.types.memory import Memory
from exo.shared.types.text_generation import (
    InputMessage,
    InputMessageContent,
    ReasoningEffort,
    TextGenerationTaskParams,
)
from exo.worker.engines.mlx.models import registry
from exo.worker.engines.mlx.models.qwen3 import reasoning as qwen3_reasoning
from exo.worker.engines.mlx.models.qwen4 import qwen4_exp, reasoning
from exo.worker.engines.mlx.models.qwen4.loading import attach_ngram_table
from exo.worker.engines.mlx.models.qwen4.qwen4_exp import (
    _FOLDED_NORMS,
    ModelArgs,
    NGramHasher,
    NGramTable,
    Qwen4MoeModel,
    TextArgs,
    packed_table_path,
    write_packed_table,
)
from exo.worker.engines.mlx.models.qwen4.tests.test_qwen4_exp import (
    PLE_PREFIX,
    TINY,
    _tiny_model,
    _write_table,
)
from exo.worker.engines.mlx.utils_mlx import apply_chat_template

# mlx-community/Qwen4-35B-A3B-4bit's chat_template.jinja (read 2026-12-04)
QWEN4_TEMPLATE = (
    Path(__file__).parent / "fixtures" / "qwen4_chat_template.jinja"
).read_text()


def test_qwen4_moe_loads_with_the_family_model_classes() -> None:
    assert registry.get_model_classes({"model_type": "qwen4_moe"}) == (
        Qwen4MoeModel,
        ModelArgs,
    )


def test_indexed_attention_layers_are_full_attention() -> None:
    args = TextArgs.from_dict(
        {
            "num_hidden_layers": 4,
            "layer_types": ["linear_attention"] * 3 + ["indexed_attention"],
        }
    )
    assert args.layer_types == ["linear_attention"] * 3 + ["full_attention"]


def test_hash_matches_the_buffers_stored_in_qwen4_35b_a3b() -> None:
    """Qwen/Qwen4-35B-A3B stores these for layer 1 (read 2026-12-04)."""
    args = TextArgs.from_dict(
        {
            "vocab_size": 248320,
            "ngram_vocab_size_base": 10_000_000,
            "make_ngram_vocab_size_divisible_by": 512,
        }
    )
    hasher = NGramHasher(args, 0)
    assert hasher.multipliers == [23703573157769, 20109073645365, 8052911324071]
    assert hasher.sizes.tolist()[:3] == [10000019, 10000079, 10000103]
    assert hasher.sizes.tolist()[-1] == 10000339
    assert int(hasher.sizes.sum()) == 160003086
    assert hasher.rows == 160003584


def _write_per_head_table(path: Path, table: mx.array, sizes: list[int]) -> None:
    """mlx-community's Qwen4 MoE layout: one 4-bit shard per head (``ngram_embedding.N``)
    of exactly that head's rows, no padding."""
    tensors: dict[str, mx.array] = {}
    start = 0
    for index, size in enumerate(sizes):
        weight, scales, biases = mx.quantize(
            table[start : start + size].astype(mx.bfloat16), group_size=32, bits=4
        )
        tensors[f"{PLE_PREFIX}.{index}.weight"] = weight
        tensors[f"{PLE_PREFIX}.{index}.scales"] = scales
        tensors[f"{PLE_PREFIX}.{index}.biases"] = biases
        start += size
    path.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(path / "table.safetensors"), tensors)
    (path / "model.safetensors.index.json").write_text(
        json.dumps(
            {"metadata": {}, "weight_map": dict.fromkeys(tensors, "table.safetensors")}
        )
    )


def test_per_head_table_reads_the_same_rows_as_the_padded_layout(
    tmp_path: Path,
) -> None:
    model = _tiny_model()
    ple = model.layers[1].ple
    assert ple is not None
    embedding = ple.ple_embedding
    sizes = [int(s) for s in embedding.hasher.sizes.tolist()]
    rows = embedding.hasher.rows
    mx.random.seed(3)
    table = mx.random.normal((rows, embedding.width)) * 0.5
    _write_per_head_table(tmp_path / "per_head", table, sizes)
    _write_table(tmp_path / "padded", table, 1, quantized=True, prefix=PLE_PREFIX)

    per_head = NGramTable(tmp_path / "per_head", PLE_PREFIX, embedding.width)
    padded = NGramTable(tmp_path / "padded", PLE_PREFIX, embedding.width)
    assert per_head.rows == sum(sizes) < rows == padded.rows
    embedding.attach(per_head)  # the unpadded table is accepted

    ids = np.random.default_rng(0).integers(0, sum(sizes), size=64).astype(np.int64)
    ids[:3] = [0, sum(sizes) - 1, sizes[0]]  # both ends and a shard boundary
    np.testing.assert_allclose(per_head(ids), padded(ids), rtol=0, atol=1e-2)


def _per_head_table(tmp_path: Path) -> tuple[Path, int, int]:
    model = _tiny_model()
    ple = model.layers[1].ple
    assert ple is not None
    embedding = ple.ple_embedding
    sizes = [int(s) for s in embedding.hasher.sizes.tolist()]
    mx.random.seed(7)
    table = mx.random.normal((sum(sizes), embedding.width))
    _write_per_head_table(tmp_path / "per_head", table, sizes)
    return tmp_path / "per_head", embedding.width, sum(sizes)


def _ids(rows: int, seed: int) -> np.ndarray:
    ids = np.random.default_rng(seed).integers(0, rows, size=500).astype(np.int64)
    ids[:2] = [0, rows - 1]
    return ids


def test_packed_table_gives_the_rows_of_the_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, width, rows = _per_head_table(tmp_path)
    monkeypatch.setattr(qwen4_exp, "_PACKED_ROOT", tmp_path / "ngram")
    plain = NGramTable(path, PLE_PREFIX, width)
    out = packed_table_path(path, PLE_PREFIX)
    assert out == tmp_path / "ngram" / "per_head" / "layer1.packed"
    write_packed_table(plain, out, chunk_rows=1000)  # several chunks
    assert out.stat().st_size == rows * plain.row_bytes
    monkeypatch.setenv("EXO_NGRAM_PACKED", "1")
    packed = NGramTable(path, PLE_PREFIX, width)
    assert packed.files == [out]
    for seed in range(3):
        ids = _ids(rows, seed)
        np.testing.assert_array_equal(packed(ids), plain(ids))

    out.with_suffix(".json").write_text('{"rows": 1}')
    _assert_unpacked(path, width, rows, plain, monkeypatch, "does not match")


def _assert_unpacked(
    path: Path,
    width: int,
    rows: int,
    plain: NGramTable,
    monkeypatch: pytest.MonkeyPatch,
    why: str,
) -> None:
    """With EXO_NGRAM_PACKED set and no usable packed copy, the table reads the
    checkpoint's own rows, with one warning naming why."""
    warnings: list[tuple[Path, str]] = []
    monkeypatch.setattr(
        qwen4_exp, "_warn_unpacked", lambda p, reason: warnings.append((p, reason))
    )
    table = NGramTable(path, PLE_PREFIX, width)
    assert table.files == plain.files
    assert len(warnings) == 1 and why in warnings[0][1], warnings
    assert warnings[0][0] == packed_table_path(path, PLE_PREFIX)
    ids = _ids(rows, 7)
    np.testing.assert_array_equal(table(ids), plain(ids))


def test_a_missing_packed_table_reads_the_checkpoints_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plain download under EXO_NGRAM_PACKED=1 (production's env) loads: the rows come
    from the checkpoint until scripts/pack_ngram_table.py has written the copy."""
    path, width, rows = _per_head_table(tmp_path)
    monkeypatch.setattr(qwen4_exp, "_PACKED_ROOT", tmp_path / "ngram")
    plain = NGramTable(path, PLE_PREFIX, width)
    monkeypatch.setenv("EXO_NGRAM_PACKED", "1")
    _assert_unpacked(path, width, rows, plain, monkeypatch, "missing")
    write_packed_table(plain, packed_table_path(path, PLE_PREFIX), chunk_rows=1000)
    out = packed_table_path(path, PLE_PREFIX)
    out.write_bytes(out.read_bytes()[:-1])
    _assert_unpacked(path, width, rows, plain, monkeypatch, "truncated")


def test_a_packed_table_of_changed_checkpoint_files_is_not_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same rows and shard starts, different bytes (a re-download or a re-conversion):
    only the source files' fingerprint tells the stale copy apart."""
    path, width, rows = _per_head_table(tmp_path)
    monkeypatch.setattr(qwen4_exp, "_PACKED_ROOT", tmp_path / "ngram")
    plain = NGramTable(path, PLE_PREFIX, width)
    out = packed_table_path(path, PLE_PREFIX)
    write_packed_table(plain, out, chunk_rows=1000)
    meta = json.loads(out.with_suffix(".json").read_text())
    assert meta["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert [s["name"] for s in meta["sources"]] == sorted(f.name for f in plain.files)
    monkeypatch.setenv("EXO_NGRAM_PACKED", "1")
    packed = NGramTable(path, PLE_PREFIX, width)
    with pytest.raises(ValueError, match="not a packed copy"):
        write_packed_table(packed, out)

    source = plain.files[0]
    stat = source.stat()
    os.utime(source, (stat.st_atime, stat.st_mtime + 60))
    stale = "packed from other checkpoint files"
    _assert_unpacked(path, width, rows, plain, monkeypatch, stale)
    os.utime(source, (stat.st_atime, stat.st_mtime))
    # the same files again: used
    assert NGramTable(path, PLE_PREFIX, width).files == [out]

    del meta["sources"]  # written before the fingerprint existed
    out.with_suffix(".json").write_text(json.dumps(meta))
    _assert_unpacked(path, width, rows, plain, monkeypatch, stale)


def test_per_head_shards_must_start_at_the_heads_offsets(tmp_path: Path) -> None:
    """The converter drops the hash buffers, so the shard boundaries are what is left
    to check: the same total in other sizes is refused."""
    model = _tiny_model()
    ple = model.layers[1].ple
    assert ple is not None
    embedding = ple.ple_embedding
    sizes = [int(s) for s in embedding.hasher.sizes.tolist()]
    table = mx.zeros((sum(sizes), embedding.width))
    _write_per_head_table(tmp_path, table, sizes[::-1])
    with pytest.raises(ValueError, match="shards start at"):
        embedding.attach(NGramTable(tmp_path, PLE_PREFIX, embedding.width))


def _mlx_lm_converted(flat: dict[str, mx.array]) -> dict[str, mx.array]:
    """What mlx-lm's qwen4_exp converter (ml-explore/mlx-lm#2141) writes for these
    parameters: ``model.`` keys, the zero-centred gains stored as ``1 + w``, and each
    block_inject_weight concatenated below its input_mix_weight_down."""
    out: dict[str, mx.array] = {}
    for name, value in flat.items():
        key = name.replace("language_model.model.", "model.").replace(
            "language_model.lm_head", "lm_head"
        )
        out[key] = 1.0 + value if key.endswith(_FOLDED_NORMS) else value
    for key in [k for k in out if ".block_inject_weight." in k]:
        down = key.replace(".block_inject_weight.", ".input_mix_weight_down.")
        out[down] = mx.concatenate([out[down], out.pop(key)], axis=-2)
    return out


@pytest.mark.parametrize("quantized", [False, True])
def test_sanitize_undoes_the_mlx_lm_conversion(quantized: bool) -> None:
    """mlx-community/Qwen4-35B-A3B-4bit merges the hyper-connection rows (else the load
    misses every block_inject_weight) and folds the norm gains (else they compute
    ``2 + w``)."""
    model = _tiny_model()
    if quantized:
        nn.quantize(
            model,
            group_size=32,
            bits=4,
            class_predicate=lambda _, m: isinstance(m, (nn.Linear, nn.Embedding))
            and m.weight.shape[-1] % 32 == 0,
        )
    flat = dict(tree_flatten(model.parameters()))
    converted = _mlx_lm_converted(flat)
    down = "model.layers.0.attn_hyper_connection.input_mix_weight_down.weight"
    args = model.language_model.args
    assert converted[down].shape[-2] == args.hc_lowrank + args.hc_count
    assert not any(".block_inject_weight." in key for key in converted)

    sanitized = model.sanitize(converted)
    assert set(sanitized) == set(flat)
    for name, value in sanitized.items():
        assert value.shape == flat[name].shape, name
        if name.endswith(_FOLDED_NORMS):
            assert value.dtype == mx.float32, name
            assert mx.allclose(value, flat[name], rtol=0, atol=1e-6).item(), name
        else:
            assert mx.array_equal(value, flat[name]), name

    # A checkpoint that keeps block_inject_weight with zero-centred gains is the official
    # layout: left alone
    official = {
        key: flat[f"language_model.{key}"] if key.endswith(_FOLDED_NORMS) else value
        for key, value in converted.items()
    }
    official[down] = official[down][: args.hc_lowrank]
    official[down.replace("input_mix_weight_down", "block_inject_weight")] = mx.zeros(
        (args.hc_count, converted[down].shape[-1])
    )
    norm = "model.layers.0.attn_hyper_connection.hc_norm.weight"
    assert mx.array_equal(
        model.sanitize(official)[f"language_model.{norm}"], official[norm]
    )


def test_sanitize_unfolds_the_gains_of_a_layout_that_keeps_block_inject() -> None:
    """MTPLX packs (Youssofal/Qwen4-35B-A3B-MTPLX-*) keep block_inject_weight apart yet
    store the zero-centred gains as ``1 + w``: unfolded, or they compute ``2 + w``."""
    model = _tiny_model()
    flat = dict(tree_flatten(model.parameters()))
    folded = {
        key: 1.0 + value if key.endswith(_FOLDED_NORMS) else value
        for key, value in flat.items()
    }
    assert any(".block_inject_weight." in key for key in folded)
    assert qwen4_exp._has_folded_norms(folded)
    assert not qwen4_exp._has_folded_norms(flat)
    sanitized = model.sanitize(folded)
    assert set(sanitized) == set(flat)
    for name, value in sanitized.items():
        if name.endswith(_FOLDED_NORMS):
            assert mx.allclose(value, flat[name], rtol=0, atol=1e-6).item(), name
        else:
            assert mx.array_equal(value, flat[name]), name


def test_a_weight_scale_of_one_is_accepted_and_any_other_refused(
    tmp_path: Path,
) -> None:
    """oMLX's oQ conversions (mlx-community/Qwen4-35B-A3B-oQ4e-mtp) store a scalar
    ``weight_scale`` of 1 next to the shards."""
    path, width, rows = _per_head_table(tmp_path)
    plain = NGramTable(path, PLE_PREFIX, width)
    ids = _ids(rows, 0)
    expected = plain(ids)
    index = json.loads((path / "model.safetensors.index.json").read_text())
    for scale, accepted in ((1.0, True), (0.5, False)):
        mx.save_safetensors(
            str(path / "scale.safetensors"),
            {f"{PLE_PREFIX}.weight_scale": mx.array([scale], dtype=mx.bfloat16)},
        )
        index["weight_map"][f"{PLE_PREFIX}.weight_scale"] = "scale.safetensors"
        (path / "model.safetensors.index.json").write_text(json.dumps(index))
        if accepted:
            np.testing.assert_array_equal(
                NGramTable(path, PLE_PREFIX, width)(ids), expected
            )
        else:
            with pytest.raises(ValueError, match="weight_scale other than 1"):
                NGramTable(path, PLE_PREFIX, width)


def test_an_mtplx_separate_table_file_reads_the_same_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An MTPLX pack keeps the table out of the index, in ngram-table.safetensors, as one
    tensor of all heads' rows: found for the model's one PLE layer, read like the
    per-head shards, packed like them."""
    model = _tiny_model()
    ple = model.layers[1].ple
    assert ple is not None
    embedding = ple.ple_embedding
    sizes = [int(s) for s in embedding.hasher.sizes.tolist()]
    mx.random.seed(11)
    table = mx.random.normal((sum(sizes), embedding.width))
    _write_per_head_table(tmp_path / "per_head", table, sizes)
    # Padded to the hasher's row count, as Youssofal's Qwen4 file is (160003584 rows)
    padding = mx.zeros((embedding.hasher.rows - sum(sizes), embedding.width))
    weight, scales, biases = mx.quantize(
        mx.concatenate([table, padding]).astype(mx.bfloat16), group_size=32, bits=4
    )
    pack = tmp_path / "pack"
    pack.mkdir()
    mx.save_safetensors(
        str(pack / "ngram-table.safetensors"),
        {"ngram.weight": weight, "ngram.scales": scales, "ngram.biases": biases},
    )
    trunk = "language_model.model.layers.1.ple.ple_embedding.ngram_heads_offsets"
    mx.save_safetensors(
        str(pack / "model-00001-of-00001.safetensors"), {trunk: mx.zeros(1)}
    )
    (pack / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {trunk: "model-00001-of-00001.safetensors"}})
    )
    (pack / "config.json").write_text(
        json.dumps({"model_type": "qwen4_moe", "text_config": TINY})
    )
    assert qwen4_exp.ngram_table_prefixes(pack) == [PLE_PREFIX]
    separate = NGramTable(pack, PLE_PREFIX, embedding.width)
    shards = NGramTable(tmp_path / "per_head", PLE_PREFIX, embedding.width)
    assert separate.rows == embedding.hasher.rows > shards.rows
    assert separate.files == [pack / "ngram-table.safetensors"]
    ids = _ids(shards.rows, 1)
    ids[2] = sizes[0]  # a head boundary
    np.testing.assert_array_equal(separate(ids), shards(ids))

    model.attach_ngram_table(pack, prewarm=False)
    monkeypatch.setattr(qwen4_exp, "_PACKED_ROOT", tmp_path / "ngram")
    write_packed_table(separate, packed_table_path(pack, PLE_PREFIX), chunk_rows=1000)
    monkeypatch.setenv("EXO_NGRAM_PACKED", "1")
    np.testing.assert_array_equal(
        NGramTable(pack, PLE_PREFIX, embedding.width)(ids), shards(ids)
    )

    (pack / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_moe",
                "text_config": {**TINY, "ple_layer_ids": [2, 3]},
            }
        )
    )
    with pytest.raises(ValueError, match="holds one table"):
        NGramTable(pack, PLE_PREFIX, embedding.width)


def _task(
    model: str, effort: ReasoningEffort | None, thinking: bool | None = None
) -> TextGenerationTaskParams:
    return TextGenerationTaskParams(
        model=ModelId(model),
        input=[InputMessage(role="user", content=InputMessageContent("hi"))],
        reasoning_effort=effort,
        enable_thinking=thinking,
    )


QWEN4 = "mlx-community/Qwen4-35B-A3B-4bit"


def test_qwen4_reasoning_effort_maps_onto_its_template() -> None:
    assert reasoning.applies_to(_task(QWEN4, None))
    expected: dict[ReasoningEffort, str] = {
        "minimal": "low",
        "low": "low",
        "medium": "high",
        "high": "high",
        "xhigh": "xhigh",
    }
    for effort, template in expected.items():
        assert reasoning.template_effort(_task(QWEN4, effort)) == template
    # Qwen3.8 keeps its own table, in the qwen3 family
    qwen3_8 = _task("mlx-community/Qwen3.8-27B-4bit", "medium")
    assert not reasoning.applies_to(qwen3_8)
    assert qwen3_reasoning.applies_to(qwen3_8)
    assert qwen3_reasoning.template_effort(qwen3_8) == "medium"


@final
class Qwen4Tokenizer:
    """Renders the real template with transformers' Jinja environment (which knows its
    ``{% generation %}`` tag), as the Hugging Face tokenizer does."""

    def __init__(self) -> None:
        self.chat_template = QWEN4_TEMPLATE
        self.has_thinking = True
        self.think_start = "<think>"
        self.think_end = "</think>"
        self._tokenizer = self
        self._chat_template = None

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> str:
        assert not tokenize
        kwargs.pop("return_dict", None)
        template = _compile_jinja_template(self.chat_template)
        return str(
            template.render(
                messages=messages,
                tools=tools,
                add_generation_prompt=add_generation_prompt,
                **kwargs,
            )
        )


@pytest.mark.parametrize(
    ("effort", "thinking", "line"),
    [
        (None, None, "high"),
        ("minimal", None, "low"),
        ("medium", None, "high"),
        ("xhigh", True, "xhigh"),
        (None, False, "off"),
        ("medium", False, "off"),
    ],
)
def test_qwen4_template_renders_every_effort(
    effort: ReasoningEffort | None, thinking: bool | None, line: str
) -> None:
    """The real template raises on efforts it doesn't know; every exo level renders."""
    tokenizer = Qwen4Tokenizer()
    prompt = apply_chat_template(tokenizer, _task(QWEN4, effort, thinking))  # pyright: ignore[reportArgumentType]
    assert f"Reasoning effort is set to {line}." in prompt


EIGHT_BIT = "fake-org/Qwen4-tiny-8bit"


def _card(ngram_table: str = "") -> ModelCard:
    return ModelCard(
        model_id=ModelId("fake-org/Qwen4-tiny-4bit"),
        storage_size=Memory.from_bytes(1),
        n_layers=2,
        hidden_size=32,
        supports_tensor=False,
        tasks=[ModelTask.TextGeneration],
        backends=[Backend.MlxMetal],
        ngram_table=ngram_table,
    )


def test_the_cards_ngram_table_reads_the_tables_of_another_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A card's ``ngram_table``: the model's own 4-bit per-head table is replaced by an
    8-bit one (mlx-community's 8-bit conversion's layout) from that repo's models dir;
    without it, the model's own table is read."""
    models = tmp_path / "models"
    monkeypatch.setattr(store, "writable_dirs", lambda: (models,))
    monkeypatch.setattr(store, "read_only_dirs", lambda: ())
    monkeypatch.setattr(store, "default_dir", lambda: models)
    model = _tiny_model()
    ple = model.layers[1].ple
    assert ple is not None
    embedding = ple.ple_embedding
    sizes = [int(s) for s in embedding.hasher.sizes.tolist()]
    mx.random.seed(11)
    table = mx.random.normal((embedding.hasher.rows, embedding.width)) * 0.5
    own = tmp_path / "model"
    _write_per_head_table(own, table[: sum(sizes)], sizes)
    tensors: dict[str, mx.array] = {}
    for index, rows in enumerate(mx.split(table, 2, axis=0)):
        # in groups of the tiny model's width (32)
        weight, scales, biases = mx.quantize(
            rows.astype(mx.bfloat16), group_size=32, bits=8
        )
        tensors[f"{PLE_PREFIX}.shards.{index}.weight"] = weight
        tensors[f"{PLE_PREFIX}.shards.{index}.scales"] = scales
        tensors[f"{PLE_PREFIX}.shards.{index}.biases"] = biases
    # Only the file holding the table, as a download of the card's ngram_table leaves it
    eight = models / ModelId(EIGHT_BIT).normalize()
    eight.mkdir(parents=True)
    mx.save_safetensors(str(eight / "table8.safetensors"), tensors)
    weight_map = dict.fromkeys(tensors, "table8.safetensors")
    weight_map["language_model.model.layers.0.mlp.gate.weight"] = "trunk.safetensors"
    (eight / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map})
    )

    attach_ngram_table(model, own, _card())
    four_bit = embedding.table
    assert four_bit is not None and four_bit.bits == 4
    assert four_bit.files == [own / "table.safetensors"]

    attach_ngram_table(model, own, _card(EIGHT_BIT))
    eight_bit = embedding.table
    assert eight_bit is not None and eight_bit.bits == 8
    assert eight_bit.files == [eight / "table8.safetensors"]
    # Its packed copy is that checkpoint's, never the model's own
    assert packed_table_path(eight, PLE_PREFIX) != packed_table_path(own, PLE_PREFIX)
    ids = _ids(sum(sizes), 5)
    expected = np.array(table.astype(mx.float32))[ids]
    error_8 = np.abs(eight_bit(ids) - expected).max()
    error_4 = np.abs(four_bit(ids) - expected).max()
    assert error_8 < error_4 / 4


def test_a_missing_ngram_table_stops_the_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Never the model's own table in its place: the load fails, naming the setting."""
    models = tmp_path / "models"
    monkeypatch.setattr(store, "writable_dirs", lambda: (models,))
    monkeypatch.setattr(store, "read_only_dirs", lambda: ())
    monkeypatch.setattr(store, "default_dir", lambda: models)
    model = _tiny_model()
    ple = model.layers[1].ple
    assert ple is not None
    embedding = ple.ple_embedding
    sizes = [int(s) for s in embedding.hasher.sizes.tolist()]
    own = tmp_path / "model"
    _write_per_head_table(own, mx.zeros((sum(sizes), embedding.width)), sizes)
    with pytest.raises(ValueError, match="ngram_table is not downloaded"):
        attach_ngram_table(model, own, _card(EIGHT_BIT))
    # A table of other rows (another model's) is refused too
    other = models / ModelId(EIGHT_BIT).normalize()
    _write_per_head_table(other, mx.zeros((sum(sizes), embedding.width)), sizes[::-1])
    with pytest.raises(ValueError, match="shards start at"):
        attach_ngram_table(model, own, _card(EIGHT_BIT))
