from exo.worker.engines.mlx.models.family import (
    Architecture,
    ModelClasses,
    ModelFamily,
)
from exo.worker.engines.mlx.models.qwen4.loading import attach_ngram_table
from exo.worker.engines.mlx.models.qwen4.qwen4_exp import (
    ModelArgs as Qwen4ExpModelArgs,
)
from exo.worker.engines.mlx.models.qwen4.qwen4_exp import Qwen4MoeModel
from exo.worker.engines.mlx.models.qwen4.reasoning import HOOK as REASONING_EFFORT_HOOK
from exo.worker.engines.mlx.models.qwen4.sharding import (
    Qwen4ExpShardingStrategy,
    fix_qwen4_exp_pipeline_shard,
)
from exo.worker.engines.mlx.models.qwen4.spec import SPEC

FAMILY = ModelFamily(
    spec=SPEC,
    architectures=(
        # Qwen4 MoE (Qwen4-35B-A3B): the qwen4_exp architecture, config model_type qwen4_moe
        Architecture(
            model_type="qwen4_moe",
            model_class=Qwen4MoeModel,
            tensor_parallel=Qwen4ExpShardingStrategy,
            fix_pipeline_shard=fix_qwen4_exp_pipeline_shard,
            # The n-gram table is read from the checkpoint files while running
            post_load=attach_ngram_table,
            # Its indexer keys and n-gram context aren't merged into or split from a
            # batch: requests run one at a time.
            batched_generation=False,
            submit_forward_in_parts=True,
            tool_call_opening="<tool_call>\n<function",
        ),
    ),
    # mlx-lm has no qwen4_moe: the model is in this folder's qwen4_exp.py
    model_classes=(
        ModelClasses(
            model_type="qwen4_moe",
            model_class=Qwen4MoeModel,
            model_args_class=Qwen4ExpModelArgs,
        ),
    ),
    # Qwen4's template rejects reasoning_effort values other than xhigh/high/low/off
    reasoning_effort_hook=REASONING_EFFORT_HOOK,
)
