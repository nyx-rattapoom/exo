# pyright: reportAny=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownVariableType=false, reportUnknownLambdaType=false, reportPrivateUsage=false
"""Loading a Qwen4 oQh v2 (trellis) checkpoint: a tiny Qwen4 MoE written the way
zviratko/Qwen4-35B-A3B-Uncensored-oQ4h-mtp is (trellis attention, Gated DeltaNet,
indexer and PLE projections; trellis routed experts on t4/t5 under
``switch_mlp.gate_up_proj`` / ``down_proj`` and a t6 shared expert; an 8-bit
shared_expert_gate; ``omlx_oqh.version`` 2) loads through exo's loader
(load_model_checked) with every parameter from the checkpoint, and runs prefill, decode
and a three-row step like a dense twin holding the matrices the codes decode to."""

import json
import math
from pathlib import Path

import mlx.core as mx
import numpy as np
import numpy.typing as npt
import pytest
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from exo.worker.engines.mlx.models.qwen4.qwen4_exp import Model, ModelArgs
from exo.worker.engines.mlx.models.qwen4.tests.test_qwen4_exp import (
    PLE_PREFIX,
    TINY,
    _write_table,
)
from exo.worker.engines.mlx.models.qwen4.trellis import (
    TrellisSparseMoeBlock,
    build_trellis_kernels,
    swap_trellis_modules,
)
from exo.worker.engines.mlx.trellis.linear import TrellisLinear
from exo.worker.engines.mlx.trellis.tests.trellis_reference import (
    sign_bits,
    trellis_experts,
    trellis_matrix,
)
from exo.worker.engines.mlx.utils_mlx import load_model_checked

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(), reason="the kernels need a Metal GPU"
)

# Every trellis matrix needs widths that are multiples of 128
TEXT: dict[str, object] = {
    **TINY,
    "hidden_size": 256,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "num_experts": 8,
    # Every expert routed: a top-k near-tie can't send the two models different ways
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 128,
    "shared_expert_intermediate_size": 128,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 64,
    "linear_value_head_dim": 64,
    "indexer_n_heads": 3,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 32,
    "ple_embed_dim": 128,
}
LAYER = "language_model.model.layers"


def _rel(got: mx.array, want: mx.array) -> float:
    diff = got.astype(mx.float32) - want.astype(mx.float32)
    return math.sqrt(mx.sum(diff * diff).item() / mx.sum(want * want).item())


def _dense_paths(model: Model) -> list[str]:
    paths: list[str] = []
    for index, layer in enumerate(model.layers):
        prefix = f"{LAYER}.{index}"
        if layer.is_linear:
            paths += [
                f"{prefix}.linear_attn.{name}"
                for name in ("in_proj_qkv", "in_proj_z", "out_proj")
            ]
        else:
            paths += [
                f"{prefix}.self_attn.{name}"
                for name in ("q_proj", "k_proj", "v_proj", "o_proj")
            ]
            paths.append(f"{prefix}.self_attn.indexer.index_qk_proj")
        if layer.ple is not None:
            paths += [f"{prefix}.ple.key_proj", f"{prefix}.ple.value_proj"]
    return paths


def _checkpoint(tmp_path: Path) -> tuple[Path, Model]:
    """The trellis checkpoint's directory and its dense twin."""
    mx.random.seed(0)
    twin = Model(ModelArgs.from_dict({"model_type": "qwen4_moe", "text_config": TEXT}))
    # Random zero-centred gains (they start at zero), as test_qwen4_exp's tiny model
    twin.update(
        tree_map(
            lambda p: mx.random.normal(p.shape) * 0.1 if p.dtype == mx.float32 else p,
            twin.parameters(),
        )
    )
    twin.set_dtype(mx.bfloat16)
    mx.eval(twin.parameters())
    flat: dict[str, mx.array] = dict(tree_flatten(twin.parameters()))
    rng = np.random.default_rng(7)
    checkpoint = dict(flat)
    dense: dict[str, mx.array] = {}
    tensors: dict[str, dict[str, str]] = {}

    def put(path: str, stored: dict[str, npt.NDArray[np.generic]], code: str) -> None:
        for name, value in stored.items():
            checkpoint[f"{path}.{name}"] = mx.array(value)
        tensors[path] = {"code": code}

    def bf16(value: npt.NDArray[np.float64]) -> mx.array:
        return mx.array(value.astype(np.float32)).astype(mx.bfloat16)

    for path in _dense_paths(twin):
        n, k = flat[f"{path}.weight"].shape
        stored, matrix = trellis_matrix(rng, "t6", n, k)
        del checkpoint[f"{path}.weight"]
        put(path, stored, "t6")
        dense[f"{path}.weight"] = bf16(matrix)
    hidden, inter, experts = 256, 128, 8
    for index in range(len(twin.layers)):
        mlp = f"{LAYER}.{index}.mlp"
        code = "t4" if index % 2 else "t5"
        isign = sign_bits(rng, hidden)
        gate_up, gate_up_dense = trellis_experts(
            rng, code, experts, 2 * inter, hidden, isign
        )
        down, down_dense = trellis_experts(rng, code, experts, hidden, inter)
        shared_gate_up, shared_gate_up_dense = trellis_matrix(
            rng, "t6", 2 * inter, hidden, isign
        )
        shared_down, shared_down_dense = trellis_matrix(rng, "t6", hidden, inter)
        for group, names in (
            ("switch_mlp", ("gate_proj", "up_proj", "down_proj")),
            ("shared_expert", ("gate_proj", "up_proj", "down_proj")),
        ):
            for name in names:
                del checkpoint[f"{mlp}.{group}.{name}.weight"]
        put(f"{mlp}.switch_mlp.gate_up_proj", gate_up, code)
        put(f"{mlp}.switch_mlp.down_proj", down, code)
        put(f"{mlp}.shared_expert.gate_up_proj", shared_gate_up, "t6")
        put(f"{mlp}.shared_expert.down_proj", shared_down, "t6")
        dense[f"{mlp}.switch_mlp.gate_proj.weight"] = bf16(gate_up_dense[:, :inter])
        dense[f"{mlp}.switch_mlp.up_proj.weight"] = bf16(gate_up_dense[:, inter:])
        dense[f"{mlp}.switch_mlp.down_proj.weight"] = bf16(down_dense)
        dense[f"{mlp}.shared_expert.gate_proj.weight"] = bf16(
            shared_gate_up_dense[:inter]
        )
        dense[f"{mlp}.shared_expert.up_proj.weight"] = bf16(
            shared_gate_up_dense[inter:]
        )
        dense[f"{mlp}.shared_expert.down_proj.weight"] = bf16(shared_down_dense)
        # The shared expert gate is affine 8-bit, as in the checkpoint
        gate = flat[f"{mlp}.shared_expert_gate.weight"]
        weight, scales, biases = mx.quantize(gate, group_size=64, bits=8)
        checkpoint[f"{mlp}.shared_expert_gate.weight"] = weight
        checkpoint[f"{mlp}.shared_expert_gate.scales"] = scales
        checkpoint[f"{mlp}.shared_expert_gate.biases"] = biases
        dense[f"{mlp}.shared_expert_gate.weight"] = mx.dequantize(
            weight, scales, biases, group_size=64, bits=8
        ).astype(mx.bfloat16)
    twin.update(tree_unflatten(list(dense.items())))
    mx.eval(twin.parameters())

    path = tmp_path / "checkpoint"
    path.mkdir()
    mx.save_safetensors(str(path / "model.safetensors"), checkpoint)
    config = {
        "model_type": "qwen4_moe",
        "text_config": TEXT,
        "quantization": {"group_size": 64, "bits": 8, "mode": "affine"},
        "omlx_oqh": {"version": 2, "tensors": tensors},
    }
    (path / "config.json").write_text(json.dumps(config))
    ple = twin.layers[1].ple
    assert ple is not None
    table = (
        mx.random.normal((ple.ple_embedding.hasher.rows, ple.ple_embedding.width)) * 0.5
    )
    _write_table(path, table, 4, quantized=False, prefix=PLE_PREFIX)
    twin.attach_ngram_table(path, prewarm=False)
    return path, twin


def test_trellis_checkpoint_loads_and_runs_like_its_dense_twin(
    tmp_path: Path,
) -> None:
    path, twin = _checkpoint(tmp_path)
    model = load_model_checked(path)
    assert isinstance(model, Model)
    model.attach_ngram_table(path, prewarm=False)
    layers = model.layers
    assert all(isinstance(layer.mlp, TrellisSparseMoeBlock) for layer in layers)
    assert isinstance(layers[0].linear_attn.in_proj_qkv, TrellisLinear)
    assert isinstance(layers[3].self_attn.indexer.index_qk_proj, TrellisLinear)
    ple = layers[1].ple
    assert ple is not None and isinstance(ple.key_proj, TrellisLinear)
    # 4 MoE blocks, 3 x 3 Gated DeltaNet + 5 attention + 2 PLE projections
    assert build_trellis_kernels(model) == 4 + 9 + 5 + 2

    rng = np.random.default_rng(1)
    tokens = mx.array(rng.integers(0, 240, size=(1, 100)))
    assert _rel(model(tokens), twin(tokens)) < 0.05

    # Prefill (GEMM and MoE prefill), decode steps (one-row launches) and a three-row
    # step (as the MTP verify), each against the twin's
    caches = (model.make_cache(), twin.make_cache())
    for chunk in (tokens[:, :90], tokens[:, 90:91], tokens[:, 91:92], tokens[:, 92:95]):
        got = model(chunk, caches[0])
        want = twin(chunk, caches[1])
        assert _rel(got, want) < 0.05, chunk.shape


def test_trellis_tensors_need_format_version_2() -> None:
    model = Model(ModelArgs.from_dict({"model_type": "qwen4_moe", "text_config": TEXT}))
    stored, _ = trellis_matrix(np.random.default_rng(0), "t6", 512, 256)
    weights = {
        f"{LAYER}.0.linear_attn.in_proj_qkv.{name}": mx.array(value)
        for name, value in stored.items()
    }
    with pytest.raises(ValueError, match="version"):
        swap_trellis_modules(model, weights, 1)
    with pytest.raises(ValueError, match="no matching linear"):
        swap_trellis_modules(
            model,
            {key.replace("in_proj_qkv", "nowhere"): v for key, v in weights.items()},
            2,
        )
    assert swap_trellis_modules(model, weights, 2) == 1
    assert isinstance(model.layers[0].linear_attn.in_proj_qkv, TrellisLinear)
