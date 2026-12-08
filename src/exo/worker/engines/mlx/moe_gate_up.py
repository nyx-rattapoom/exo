# SPDX-License-Identifier: Apache-2.0
"""MoE gate/up fusion: an expert layer's gate and up projections as one ``gather_qmm``.

mlx-lm's ``SwitchGLU`` runs the routed experts' gate and up projections as two
``gather_qmm`` calls over the same rows. Concatenating their weights along the output axis
(``[E, 2 * hidden, input]``, gate first) does the same work in one call: one launch and
one pass over the gathered activations instead of two. Every output column of a
quantized matmul is its own reduction over its own packed row, scales and biases,
computed with the same kernel and accumulation order, so the two halves of the fused
output are the same bits as the separate calls, at decode and in prefill.

The fusion is a post-load transform (``fuse_moe_gate_up``): it runs on the loaded model
after tensor-parallel sharding (which splits gate and up along their output axis, so a
rank's fused weight is its own gate shard followed by its own up shard) and after the MTP
heads are loaded, and replaces each eligible ``SwitchGLU`` with a ``GateUpSwitchGLU``.
Checkpoints, the weight loaders and the sharding code keep seeing ``gate_proj`` and
``up_proj``; only the running model has ``gate_up_proj``. Each layer's old gate and up
buffers are freed, and MLX's buffer cache cleared, before the next layer is fused, so
loading peaks one layer's gate and up weights (Qwen3.6-35B-A3B and Qwen4-35B-A3B, 4-bit:
about 288 MiB) above the model.

Off unless ``EXO_MOE_GATE_UP_FUSION=1``. On the fork's two-node M4 cluster (Qwen4-35B-A3B
and Ornith-1.5-35B-A3B, 4-bit, MTP, 1k to 128k tokens) it measured neutral to 1 % slower
per decode step than the fused router alone and raised Ornith's MLX peak by up to 0.14 GiB:
the two ``gather_qmm`` launches it saves are a small part of a decode step that is GPU
bound there. oMLX measured it on an M3 Ultra.

After oMLX's ``patches/qwen35_moe_gate_up.py`` and ``patches/moe_gate_up_fusion.py``
(jundot/omlx at 4fb81c92, Apache-2.0), which patch ``SwitchGLU`` in place; here the
fused layer is a module of its own.
"""

import os
from typing import cast

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU, SwitchLinear

GATE_UP_FUSION_ENV = "EXO_MOE_GATE_UP_FUSION"


def gate_up_fusion_from_env(value: str | None) -> bool:
    """EXO_MOE_GATE_UP_FUSION: off unless "1", "true", "yes" or "on"."""
    return (value or "0").strip().lower() in ("1", "true", "yes", "on")


ENABLED = gate_up_fusion_from_env(os.environ.get(GATE_UP_FUSION_ENV))

# A routed expert input of at least this many (row, expert) pairs is sorted by expert
# first, as in SwitchGLU
_SORT_FROM = 64


def _gather_sort(x: mx.array, indices: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    # mlx-lm's switch_layers._gather_sort
    *_, m = indices.shape
    flat = indices.flatten()
    order = mx.argsort(flat)
    inv_order = mx.argsort(order)
    return x.flatten(0, -3)[order // m], flat[order], inv_order


def _scatter_unsort(
    x: mx.array, inv_order: mx.array, shape: tuple[int, ...]
) -> mx.array:
    # mlx-lm's switch_layers._scatter_unsort
    return mx.unflatten(x[inv_order], 0, shape)


class GateUpSwitchGLU(nn.Module):
    """``SwitchGLU`` with its gate and up projections fused: ``gate_up_proj`` holds the
    gate's output rows, then the up's (``hidden_dims`` each)."""

    def __init__(
        self,
        gate_up_proj: QuantizedSwitchLinear | SwitchLinear,
        down_proj: nn.Module,
        activation: nn.Module,
        hidden_dims: int,
    ):
        super().__init__()
        self.gate_up_proj = gate_up_proj
        self.down_proj = down_proj
        self.activation = activation
        self.hidden_dims = hidden_dims

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        # SwitchGLU.__call__ with one projection for gate and up
        x = mx.expand_dims(x, (-2, -3))
        indices = mx.stop_gradient(indices)
        do_sort = indices.size >= _SORT_FROM
        idx = indices
        inv_order: mx.array | None = None
        if do_sort:
            x, idx, inv_order = _gather_sort(x, indices)
        gate_up = cast(mx.array, self.gate_up_proj(x, idx, sorted_indices=do_sort))
        x_gate = gate_up[..., : self.hidden_dims]
        x_up = gate_up[..., self.hidden_dims :]
        x = self.down_proj(self.activation(x_up, x_gate), idx, sorted_indices=do_sort)
        if inv_order is not None:
            x = _scatter_unsort(x, inv_order, tuple(indices.shape))
        return x.squeeze(-2)


def _same_format(gate: nn.Module, up: nn.Module) -> bool:
    if type(gate) is not type(up):
        return False
    if isinstance(gate, QuantizedSwitchLinear):
        quant = ("group_size", "bits", "mode")
        if [cast(object, getattr(gate, a, None)) for a in quant] != [
            cast(object, getattr(up, a, None)) for a in quant
        ]:
            return False
        # nvfp4's per-expert tensor scale stays per projection
        if any(
            cast(object, getattr(m, "global_scale", None)) is not None
            for m in (gate, up)
        ):
            return False
    elif not isinstance(gate, SwitchLinear):
        return False
    for field in ("weight", "scales", "biases", "bias"):
        g = cast(object, gate.get(field))
        u = cast(object, up.get(field))
        if (g is None) != (u is None):
            return False
        if (
            isinstance(g, mx.array)
            and isinstance(u, mx.array)
            and (g.shape != u.shape or g.dtype != u.dtype)
        ):
            return False
    return True


def fuse_gate_up(switch: SwitchGLU) -> GateUpSwitchGLU | None:
    """The fused layer of ``switch``, built from its own arrays (the gate module becomes
    the fused projection), or None when gate and up differ in type, quantization or
    shape."""
    gate: nn.Module = switch.gate_proj
    up: nn.Module = switch.up_proj
    if not _same_format(gate, up):
        return None
    assert isinstance(gate, (QuantizedSwitchLinear, SwitchLinear))
    hidden_dims = cast(mx.array, gate["weight"]).shape[1]
    fused: dict[str, mx.array] = {}
    for field in ("weight", "scales", "biases", "bias"):
        g = cast(object, gate.get(field))
        u = cast(object, up.get(field))
        if isinstance(g, mx.array) and isinstance(u, mx.array):
            # [E, out, in] along out; a per-expert bias [E, out] along its last axis
            fused[field] = mx.concatenate([g, u], axis=-1 if field == "bias" else 1)
    mx.eval(*fused.values())
    for field, array in fused.items():
        gate[field] = array
    return GateUpSwitchGLU(gate, switch.down_proj, switch.activation, hidden_dims)


def fuse_moe_gate_up(root: nn.Module) -> int:
    """Replace every eligible ``SwitchGLU`` under ``root`` (layers wrapped by the pipeline
    and tensor-parallel wrappers included) with its fused layer, in place. Returns how
    many were fused."""
    # Hold the parents only: a reference to a replaced SwitchGLU would keep its up
    # projection's buffers alive until the walk ends
    modules = cast(list[tuple[str, nn.Module]], root.named_modules())  # pyright: ignore[reportUnknownMemberType]
    parents = [
        (module, key)
        for _, module in modules
        for key, value in cast(dict[str, object], module).items()
        if type(value) is SwitchGLU
    ]
    del modules
    count = 0
    for parent, key in parents:
        fused = fuse_gate_up(cast(SwitchGLU, parent[key]))
        if fused is None:
            continue
        parent[key] = fused
        del fused
        # The replaced gate and up buffers go back before the next layer
        mx.clear_cache()
        count += 1
    return count
