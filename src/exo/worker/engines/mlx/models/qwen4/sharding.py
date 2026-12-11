"""Tensor and pipeline sharding of the qwen4_exp architecture (Qwen4 MoE, and
Qwen3.8-Flash-Next in the qwen3 family). Its Gated DeltaNets are split as Qwen3.5's
(qwen3/sharding.py)."""

from collections.abc import Generator
from typing import cast

import mlx.core as mx
import mlx.nn as nn

from exo.shared.types.worker.runner_response import ModelLoadingResponse
from exo.worker.engines.mlx.models.qwen3.sharding import shard_qwen3_5_gated_delta_net
from exo.worker.engines.mlx.models.qwen4.qwen4_exp import Model as Qwen4ExpModel
from exo.worker.engines.mlx.models.qwen4.qwen4_exp import (
    Qwen4ExpModel as Qwen4ExpInnerModel,
)
from exo.worker.engines.mlx.models.qwen4.qwen4_exp import (
    SparseMoeBlock as Qwen4ExpSparseMoeBlock,
)
from exo.worker.engines.mlx.models.qwen4.trellis import (
    TRELLIS_VERSION,
    trellis_version,
)
from exo.worker.engines.mlx.sharding.blocks import LayerCallable, ShardedMoE
from exo.worker.engines.mlx.sharding.tensor import TensorParallelShardingStrategy


class Qwen4ExpShardingStrategy(TensorParallelShardingStrategy):
    """The qwen4_exp architecture (Qwen4 MoE, Qwen3.8-Flash-Next): the Gated DeltaNets,
    attention heads and experts are split as Qwen3.5's. The QSA indexer, hyper-connections, n-gram embedding,
    embeddings and LM head are replicated (they are small, or read on the host)."""

    def shard_model(
        self,
        model: nn.Module,
    ) -> Generator[ModelLoadingResponse, None, nn.Module]:
        assert isinstance(model, Qwen4ExpModel)
        if trellis_version(model.args.omlx_oqh) == TRELLIS_VERSION:
            raise ValueError(
                "Tensor parallelism does not split oQh (trellis-coded) checkpoints; "
                "run the model pipeline parallel"
            )
        kv_heads = model.language_model.args.num_key_value_heads
        if kv_heads % self.N:
            raise ValueError(
                f"Tensor parallelism over {self.N} nodes needs {self.N} to divide the "
                f"{kv_heads} KV heads"
            )
        model.model.tensor_group = self.group
        total = len(model.layers)
        for i, layer in enumerate(model.layers):
            mx.eval(layer.parameters())
            if layer.is_linear:
                shard_qwen3_5_gated_delta_net(self, layer.linear_attn)
            else:
                attention = layer.self_attn
                attention.q_proj = self.all_to_sharded_linear(attention.q_proj)
                attention.k_proj = self.all_to_sharded_linear(attention.k_proj)
                attention.v_proj = self.all_to_sharded_linear(attention.v_proj)
                attention.o_proj = self.sharded_to_all_linear(attention.o_proj)
                attention.n_heads //= self.N
                attention.n_kv_heads //= self.N

            moe = layer.mlp
            assert isinstance(moe, Qwen4ExpSparseMoeBlock)
            self.all_to_sharded_linear_in_place(moe.switch_mlp.gate_proj)
            self.sharded_to_all_linear_in_place(moe.switch_mlp.down_proj)
            self.all_to_sharded_linear_in_place(moe.switch_mlp.up_proj)
            self.all_to_sharded_linear_in_place(moe.shared_expert.gate_proj)
            self.sharded_to_all_linear_in_place(moe.shared_expert.down_proj)
            self.all_to_sharded_linear_in_place(moe.shared_expert.up_proj)
            sharded_moe = ShardedMoE(moe)  # pyright: ignore[reportArgumentType]
            sharded_moe.sharding_group = self.group
            layer.mlp = sharded_moe

            mx.eval(layer)
            mx.clear_cache()
            yield ModelLoadingResponse(layers_loaded=i, total=total)
        return model


def fix_qwen4_exp_pipeline_shard(
    model: nn.Module,
    inner_model_instance: nn.Module,
    layers: list[LayerCallable],
    start_layer: int,
    end_layer: int,
) -> None:
    """Point the attention and linear-attention masks at this stage's own layers (None
    when the stage has no layer of that kind)."""
    assert isinstance(inner_model_instance, Qwen4ExpInnerModel)
    kinds = [cast(bool, getattr(layer, "is_linear")) for layer in layers]  # noqa: B009
    inner_model_instance.fa_idx = next(
        (i for i, linear in enumerate(kinds) if not linear), None
    )
    inner_model_instance.ssm_idx = next(
        (i for i, linear in enumerate(kinds) if linear), None
    )
