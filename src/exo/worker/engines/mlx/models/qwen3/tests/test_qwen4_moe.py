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

from exo.shared.types.common import ModelId
from exo.shared.types.text_generation import (
    InputMessage,
    InputMessageContent,
    ReasoningEffort,
    TextGenerationTaskParams,
)
from exo.worker.engines.mlx.models import registry
from exo.worker.engines.mlx.models.qwen3 import qwen4_exp, reasoning
from exo.worker.engines.mlx.models.qwen3.qwen4_exp import (
    _FOLDED_NORMS,
    ModelArgs,
    NGramHasher,
    NGramTable,
    Qwen4MoeModel,
    TextArgs,
    _RowCache,
    packed_table_path,
    write_packed_table,
)
from exo.worker.engines.mlx.models.qwen3.tests.test_qwen4_exp import (
    PLE_PREFIX,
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


def test_row_cache_gives_the_rows_of_the_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, width, rows = _per_head_table(tmp_path)
    plain = NGramTable(path, PLE_PREFIX, width)
    monkeypatch.setenv("EXO_NGRAM_CACHE_MB", "1")
    cached = NGramTable(path, PLE_PREFIX, width)
    cache = cached._cache
    assert isinstance(cache, _RowCache)
    cache.slots = 61  # far fewer slots than rows: most rows collide
    for seed in range(4):
        ids = _ids(rows, seed % 2)  # seeds 2 and 3 repeat 0 and 1: hits
        np.testing.assert_array_equal(cached(ids), plain(ids))
    assert int(np.count_nonzero(cache.tags[:61] >= 0)) > 0
    hits = cache.gather(np.unique(_ids(rows, 1)), cached.read_raw)[1]
    assert hits > 0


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
    monkeypatch.setenv("EXO_NGRAM_CACHE_MB", "1")
    both = NGramTable(path, PLE_PREFIX, width)
    for seed in range(3):
        ids = _ids(rows, seed)
        np.testing.assert_array_equal(packed(ids), plain(ids))
        np.testing.assert_array_equal(both(ids), plain(ids))

    out.with_suffix(".json").write_text('{"rows": 1}')
    with pytest.raises(ValueError, match="does not match"):
        NGramTable(path, PLE_PREFIX, width)


def test_a_packed_table_of_changed_checkpoint_files_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same rows and shard starts, different bytes (a re-download or a re-conversion):
    only the source files' fingerprint tells the stale copy apart."""
    path, width, _ = _per_head_table(tmp_path)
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
    with pytest.raises(ValueError, match="packed from other checkpoint files"):
        NGramTable(path, PLE_PREFIX, width)
    os.utime(source, (stat.st_atime, stat.st_mtime))
    NGramTable(path, PLE_PREFIX, width)  # the same files again: accepted

    del meta["sources"]  # written before the fingerprint existed
    out.with_suffix(".json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="packed from other checkpoint files"):
        NGramTable(path, PLE_PREFIX, width)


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

    # A checkpoint that keeps block_inject_weight is the official layout: left alone
    official = dict(converted)
    official[down] = official[down][: args.hc_lowrank]
    official[down.replace("input_mix_weight_down", "block_inject_weight")] = mx.zeros(
        (args.hc_count, converted[down].shape[-1])
    )
    norm = "model.layers.0.attn_hyper_connection.hc_norm.weight"
    assert mx.array_equal(
        model.sanitize(official)[f"language_model.{norm}"], official[norm]
    )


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
    # Qwen3.8 keeps its own table
    assert (
        reasoning.template_effort(_task("mlx-community/Qwen3.8-27B-4bit", "medium"))
        == "medium"
    )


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
