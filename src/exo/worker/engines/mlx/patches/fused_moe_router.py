"""Route mlx-lm's Qwen3-Next MoE block (Qwen3-Next, Qwen3.5 and Qwen3.6 MoE, Ornith, and
the Qwen3.5-arch MTP head) through the fused top-k (moe_router.py).

``Qwen3NextSparseMoeBlock.__call__`` is replaced by the same body with its
argpartition / take / renormalise chain swapped for ``moe_router.route_top_k``, which keeps
the experts, their order and the scores bit for bit. Rows the kernel doesn't take, a block
with a ``sharding_group`` of its own and ``EXO_MOE_FUSED_ROUTER=0`` run mlx-lm's original
body. exo's tensor parallelism wraps the block in ``ShardedMoE`` and leaves its
``sharding_group`` unset, so sharded blocks take the fused path too.
"""

from typing import cast

import mlx.core as mx
from mlx_lm.models.qwen3_next import Qwen3NextSparseMoeBlock

from exo.worker.engines.mlx import moe_router

_original_call = Qwen3NextSparseMoeBlock.__call__


def _fused_router_call(self: Qwen3NextSparseMoeBlock, x: mx.array) -> mx.array:
    if (
        not moe_router.ENABLED
        or cast(object, getattr(self, "sharding_group", None)) is not None
        or not moe_router.fused_top_k_eligible(
            self.num_experts, self.top_k, moe_router.rows_of(x)
        )
    ):
        return _original_call(self, x)
    gates = mx.softmax(self.gate(x), axis=-1, precise=True)
    routed = moe_router.fused_top_k(
        gates,
        self.top_k,
        order="ascending",
        normalize=self.norm_topk_prob,
        scores_dtype=gates.dtype,
    )
    if routed is None:
        # A dtype the kernel doesn't take; the unused gates above are never evaluated
        return _original_call(self, x)
    indices, scores = routed
    y = self.switch_mlp(x, indices)
    y = (y * scores[..., None]).sum(axis=-2)
    shared_y = self.shared_expert(x)
    shared_y = mx.sigmoid(self.shared_expert_gate(x)) * shared_y
    return y + shared_y


def apply_fused_moe_router_patch() -> None:
    from exo.worker.runner.bootstrap import logger

    setattr(Qwen3NextSparseMoeBlock, "__call__", _fused_router_call)  # noqa: B010
    logger.info(
        "MoE fused router on"
        if moe_router.ENABLED
        else f"MoE fused router off ({moe_router.FUSED_ROUTER_ENV})"
    )


def remove_fused_moe_router_patch() -> None:
    setattr(Qwen3NextSparseMoeBlock, "__call__", _original_call)  # noqa: B010
