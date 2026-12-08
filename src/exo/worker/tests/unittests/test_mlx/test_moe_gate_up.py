# pyright: reportAny=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownLambdaType=false, reportPrivateUsage=false
"""MoE gate/up fusion (moe_gate_up.py): the fused layer gives the same bits as SwitchGLU's
two projections at decode, verify and prefill widths, quantized or not; the post-load walk
fuses the layers of both production models (through the pipeline and tensor-parallel
wrappers) and of their MTP heads; and fusing a model never holds more than one layer's
gate and up weights above it."""

import gc
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import cast

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_map
from mlx_lm.models.cache import ArraysCache, KVCache
from mlx_lm.models.qwen3_5 import ModelArgs as Qwen3_5MoeModelArgs
from mlx_lm.models.qwen3_5 import TextModelArgs as Qwen3_5TextModelArgs
from mlx_lm.models.qwen3_5_moe import Model as Qwen3_5MoeModel
from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU

from exo.worker.engines.mlx import moe_gate_up
from exo.worker.engines.mlx.models.qwen3.qwen4_exp import Qwen4MoeModel
from exo.worker.engines.mlx.models.qwen3.qwen4_exp_mtp import MTPTracker, Qwen4ExpMTP
from exo.worker.engines.mlx.moe_gate_up import (
    GateUpSwitchGLU,
    fuse_gate_up,
    fuse_moe_gate_up,
    gate_up_fusion_from_env,
)
from exo.worker.engines.mlx.mtp.decode import MtpRuntime, attach_runtime
from exo.worker.engines.mlx.mtp.gdn_rollback import install_gdn_capture
from exo.worker.engines.mlx.mtp.head import Qwen35MtpHead
from exo.worker.engines.mlx.sharding.blocks import LayerCallable, ShardedMoE
from exo.worker.engines.mlx.sharding.pipeline import PipelineFirstLayer
from exo.worker.engines.mlx.utils_mlx import maybe_fuse_moe_gate_up

EXPERTS = 256
TOP_K = 8


def _same_bits(a: mx.array, b: mx.array) -> bool:
    return (
        a.shape == b.shape and a.dtype == b.dtype and bool(mx.array_equal(a, b).item())
    )


def _switch(
    dims: int, hidden: int, experts: int, bits: int | None, group_size: int = 64
) -> SwitchGLU:
    switch = SwitchGLU(dims, hidden, experts)
    switch.update(
        tree_map(
            lambda p: (mx.random.normal(p.shape) * 0.05).astype(mx.bfloat16),
            switch.parameters(),
        )
    )
    if bits is not None:
        nn.quantize(switch, group_size=group_size, bits=bits)
    mx.eval(switch.parameters())
    return switch


def _route(rows: tuple[int, ...], experts: int, top_k: int) -> mx.array:
    scores = mx.random.uniform(shape=(*rows, experts))
    return mx.argpartition(scores, kth=-top_k, axis=-1)[..., -top_k:]


# decode, an MTP verify step, a batch of decode rows, prefill chunks (sorted by expert)
ROWS = [(1, 1), (1, 3), (4, 1), (1, 24), (2, 40)]


@pytest.mark.parametrize(
    ("bits", "group_size"), [(4, 64), (8, 64), (4, 32), (None, 64)]
)
def test_the_fused_layer_gives_the_same_bits(bits: int | None, group_size: int) -> None:
    mx.random.seed(1)
    dims, hidden = 256, 128
    switch = _switch(dims, hidden, EXPERTS, bits, group_size)
    cases = [
        (
            (mx.random.normal((*rows, dims)) * 2).astype(mx.bfloat16),
            _route(rows, EXPERTS, TOP_K),
        )
        for rows in ROWS
    ]
    want = [switch(x, indices) for x, indices in cases]
    mx.eval(*want)
    fused = fuse_gate_up(switch)
    assert fused is not None
    if bits is not None:
        assert isinstance(fused.gate_up_proj, QuantizedSwitchLinear)
        assert fused.gate_up_proj["weight"].shape[1] == 2 * hidden
    got = [fused(x, indices) for x, indices in cases]
    mx.eval(*got)
    for a, b in zip(got, want, strict=True):
        assert _same_bits(a, b)


def test_gate_and_up_in_different_formats_stay_apart() -> None:
    mx.random.seed(2)
    switch = _switch(128, 64, 32, None)
    nn.quantize(
        switch, group_size=64, bits=4, class_predicate=lambda p, _: p == "gate_proj"
    )
    nn.quantize(
        switch, group_size=64, bits=8, class_predicate=lambda p, _: p == "up_proj"
    )
    assert fuse_gate_up(switch) is None
    holder = nn.Module()
    holder.switch_mlp = switch
    assert fuse_moe_gate_up(holder) == 0
    assert holder.switch_mlp is switch


def test_gate_up_fusion_from_env() -> None:
    for off in (None, "", "0", "false", "No", " off "):
        assert not gate_up_fusion_from_env(off)
    for on in ("1", "true", "Yes", " on "):
        assert gate_up_fusion_from_env(on)


def _settled_active_memory() -> int:
    """MLX's active memory once released buffers are back: a buffer a finished command
    buffer still holds goes back when its completion handler runs, which can be after
    mx.eval returns (earlier tests' buffers included)."""
    gc.collect()
    mx.synchronize()
    mx.clear_cache()
    deadline = time.monotonic() + 2.0
    last = mx.get_active_memory()
    steady = 0
    while steady < 5 and time.monotonic() < deadline:
        time.sleep(0.01)
        now = mx.get_active_memory()
        steady = steady + 1 if now == last else 0
        last = now
    return last


def test_fusing_holds_at_most_one_layer_above_the_model() -> None:
    """The replaced gate and up buffers are freed layer by layer: the load transient is one
    layer's gate and up weights, not the model's."""
    mx.random.seed(3)
    layers = 8
    holders: list[nn.Module] = []
    for _ in range(layers):
        holder = nn.Module()
        holder.switch_mlp = _switch(512, 256, 64, 4)
        holders.append(holder)
    root = nn.Module()
    root.layers = holders
    gate = cast(dict[str, mx.array], holders[0]["switch_mlp"]["gate_proj"])
    layer_bytes = 2 * sum(gate[k].nbytes for k in ("weight", "scales", "biases"))
    before = _settled_active_memory()
    mx.reset_peak_memory()
    assert fuse_moe_gate_up(root) == layers
    peak = mx.get_peak_memory()
    assert all(isinstance(h.switch_mlp, GateUpSwitchGLU) for h in holders)
    after = _settled_active_memory()
    assert abs(after - before) <= layer_bytes // 4, (after - before, layer_bytes)
    assert peak - before <= 1.25 * layer_bytes, (peak - before, layer_bytes)


# ----------------------------------------------------------------- whole models


def _steps(
    model: nn.Module, make_cache: Callable[[], Sequence[object]], prompt: list[int]
) -> list[mx.array]:
    """A prefill, a three-row (verify-sized) step and two one-token steps: each step's
    logits and the cache state they leave."""
    cache = make_cache()
    outs: list[mx.array] = []
    for tokens in (prompt, [3, 4, 5], [6], [7]):
        logits = model(mx.array([tokens]), cache=cache)
        mx.eval(logits)
        outs.append(logits)
    for entry in cache:
        if isinstance(entry, ArraysCache):
            outs.extend(a for a in entry.cache if a is not None)
        elif isinstance(entry, KVCache):
            outs.extend(a for a in entry.state[:2] if a is not None)
    return outs


def _assert_same(a: list[mx.array], b: list[mx.array]) -> None:
    assert len(a) == len(b)
    for x, y in zip(a, b, strict=True):
        assert _same_bits(x, y)


QWEN3_6_TEXT: dict[str, object] = {
    "model_type": "qwen3_5_moe_text",
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "vocab_size": 128,
    "linear_num_value_heads": 4,
    "linear_num_key_heads": 2,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "full_attention_interval": 4,
    "num_experts": EXPERTS,
    "num_experts_per_tok": TOP_K,
    "moe_intermediate_size": 32,
    "shared_expert_intermediate_size": 32,
    "rms_norm_eps": 1e-6,
    "rope_parameters": {
        "rope_type": "default",
        "rope_theta": 10000.0,
        "partial_rotary_factor": 0.25,
    },
}


def _quantized(model: nn.Module) -> None:
    model.update(
        tree_map(
            lambda p: (mx.random.normal(p.shape) * 0.1).astype(mx.bfloat16)
            if mx.issubdtype(p.dtype, mx.floating)
            else p,
            model.parameters(),
        )
    )
    # The routed experts only: the tiny models' other widths aren't all group multiples
    nn.quantize(
        model,
        group_size=32,
        bits=4,
        class_predicate=lambda path, m: (
            "switch_mlp" in path and hasattr(m, "to_quantized")
        ),
    )
    mx.eval(model.parameters())


def _tiny_qwen3_6_moe() -> Qwen3_5MoeModel:
    mx.random.seed(0)
    model = Qwen3_5MoeModel(
        Qwen3_5MoeModelArgs.from_dict(
            {"model_type": "qwen3_5_moe", "text_config": QWEN3_6_TEXT}
        )
    )
    _quantized(model)
    return model


def test_qwen3_6_moe_model_gives_the_same_bits_fused() -> None:
    model = _tiny_qwen3_6_moe()
    prompt = list(range(10, 30))
    want = _steps(model, model.make_cache, prompt)
    # Through the pipeline and tensor-parallel wrappers, as after sharding
    layers = cast(list[nn.Module], model.layers)
    layers[1]["mlp"] = ShardedMoE(cast(LayerCallable, layers[1]["mlp"]))
    layers[0] = PipelineFirstLayer(
        cast(LayerCallable, layers[0]),
        r=0,
        group=None,  # pyright: ignore[reportArgumentType]
    )
    assert fuse_moe_gate_up(model) == 4
    assert fuse_moe_gate_up(model) == 0  # once only
    got = _steps(model, model.make_cache, prompt)
    _assert_same(got, want)


def test_qwen4_moe_model_gives_the_same_bits_fused(tmp_path: Path) -> None:
    from exo.worker.engines.mlx.models.qwen3.tests.test_qwen4_exp import (
        TINY,
        _attached_tiny_model,
    )

    config = {**TINY, "num_experts": EXPERTS, "num_experts_per_tok": TOP_K}
    model = _attached_tiny_model(tmp_path, Qwen4MoeModel, config)
    _quantized(model)
    prompt = [int(t) for t in np.random.default_rng(4).integers(0, 240, size=40)]
    want = _steps(model, model.make_cache, prompt)
    assert fuse_moe_gate_up(model) == 4
    got = _steps(model, model.make_cache, prompt)
    _assert_same(got, want)


def test_the_load_hook_fuses_the_trunk_and_the_ornith_mtp_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _tiny_qwen3_6_moe()
    head = Qwen35MtpHead(Qwen3_5TextModelArgs.from_dict(QWEN3_6_TEXT))
    _quantized(head)
    x = mx.random.normal((1, 3, 64)).astype(mx.bfloat16)
    embeds = mx.random.normal((1, 3, 64)).astype(mx.bfloat16)
    want = head.forward(x, embeds)
    mx.eval(want)
    attach_runtime(
        model,
        MtpRuntime(
            draft_tokens=1,
            inner=model.language_model.model,
            lm_head=model.language_model.lm_head,
            gdn=install_gdn_capture(model.layers),  # pyright: ignore[reportArgumentType]
            group=None,
            is_drafting_rank=True,
            head=head,
        ),
    )
    monkeypatch.setattr(moe_gate_up, "ENABLED", False)
    maybe_fuse_moe_gate_up(model)
    assert type(model.layers[0].mlp.switch_mlp) is SwitchGLU
    monkeypatch.setattr(moe_gate_up, "ENABLED", True)
    maybe_fuse_moe_gate_up(model)
    assert all(
        isinstance(layer.mlp.switch_mlp, GateUpSwitchGLU) for layer in model.layers
    )
    assert isinstance(head.layers[0].mlp.switch_mlp, GateUpSwitchGLU)
    got = head.forward(x, embeds)
    mx.eval(got)
    assert _same_bits(got[0], want[0]) and _same_bits(got[1], want[1])


def test_the_load_hook_fuses_the_qwen4_mtp_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from exo.worker.engines.mlx.models.qwen3.tests.test_qwen4_exp import (
        TINY,
        _attached_tiny_model,
    )

    config = {**TINY, "num_experts": EXPERTS, "num_experts_per_tok": TOP_K}
    model = _attached_tiny_model(tmp_path, Qwen4MoeModel, config)
    _quantized(model)
    head = Qwen4ExpMTP(model.language_model.args)
    _quantized(head)
    object.__setattr__(model.language_model, "mtp", MTPTracker(head, None))
    monkeypatch.setattr(moe_gate_up, "ENABLED", True)
    maybe_fuse_moe_gate_up(model)
    assert all(
        isinstance(layer.mlp.switch_mlp, GateUpSwitchGLU) for layer in model.layers
    )
    assert isinstance(head.layers[0].mlp.switch_mlp, GateUpSwitchGLU)
