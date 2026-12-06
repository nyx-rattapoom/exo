"""Loop-aware pipeline split for Inkling 2 Mini (config model_type inkling2_loop).

POC for nyx-rattapoom/exo#13. Inkling 2 Mini runs physical layers [core.start, core.stop)
(6-17) three times per token, so a pipeline cut must not fall strictly inside that range:
the loop would then cross the stage boundary twice per token. Any other cut works. A stage
receives [hidden, block states] (float32) from the stage before it, runs the visits of its
own layers in the unsplit model's order, sends [hidden, block states] on, and the last stage
applies the final residual mixer and norm. Every stage then all_gathers the last stage's
output, as exo's generic pipeline does, so every rank samples the same token.

Ranks are in exo's order (rank 0 runs the first layers); mlx-lm's PipelineMixin reverses
it. Sends, receives and the gather are evaluated on their own, as in
sharding/pipeline.py, so no GPU command buffer waits on another node.
"""

from collections.abc import Generator
from dataclasses import dataclass
from typing import Any, cast

import mlx.core as mx
import mlx.nn as nn

from exo.shared.types.worker.runner_response import ModelLoadingResponse
from exo.shared.types.worker.shards import PipelineShardMetadata
from exo.worker.engines.mlx.models.inkling.inkling2.config import TextArgs
from exo.worker.engines.mlx.models.inkling.inkling2.layers import unweighted_rms_norm
from exo.worker.engines.mlx.models.inkling.inkling2.model import Model, TextModel


@dataclass(frozen=True)
class LoopStage:
    group: mx.distributed.Group | None
    start: int
    end: int
    rank: int
    size: int


@dataclass(frozen=True)
class StagePlan:
    prelude: range
    has_loop: bool
    tail: range


def check_cut(args: TextArgs, start: int, end: int) -> None:
    core = cast(range, args.loop_core)  # pyright: ignore[reportAny]
    for cut in (start, end):
        if core.start < cut < core.stop:
            raise ValueError(
                f"Inkling 2 cannot be cut at layer {cut}: layers "
                f"[{core.start}, {core.stop}) run in a loop and must stay on one node "
                f"(stage [{start}, {end}))."
            )


def stage_plan(args: TextArgs, start: int, end: int) -> StagePlan:
    check_cut(args, start, end)
    core = cast(range, args.loop_core)  # pyright: ignore[reportAny]
    return StagePlan(
        prelude=range(max(start, 0), min(end, core.start)),
        has_loop=start <= core.start and end >= core.stop and len(core) > 0,
        tail=range(max(start, core.stop), end),
    )


def blocks_before(args: TextArgs, layer: int) -> int:
    """Attention-residual block states that exist when layer `layer` starts: one per block
    boundary already passed (the loop passes restart from the prelude's blocks)."""
    return -(-layer // cast(int, args.n_layers_per_attn_res_block))


class PipelinedTextModel(TextModel):  # pyright: ignore[reportUntypedBaseClass]
    """TextModel restricted to one pipeline stage. Set by `make_stage` on a loaded model."""

    exo_stage: LoopStage

    @property
    def stage_plan(self) -> StagePlan:
        return stage_plan(self.args, self.exo_stage.start, self.exo_stage.end)  # pyright: ignore[reportAny]

    @property
    def layer_visits(self) -> list[Any]:  # pyright: ignore[reportIncompatibleVariableOverride]
        plan = self.stage_plan
        layers = cast(list[Any], self.layers)
        args = self.args  # pyright: ignore[reportAny]
        core = cast(range, args.loop_core)  # pyright: ignore[reportAny]
        passes = cast(int, args.loop_config["num_passes"]) if plan.has_loop else 0  # pyright: ignore[reportAny]
        return (
            [layers[i] for i in plan.prelude]
            + [layers[i] for i in core] * passes
            + [layers[i] for i in plan.tail]
        )

    def _run_owned(
        self,
        hidden_states: mx.array,
        block_states: mx.array | None,
        cache: list[Any],
        conv_mask: mx.array | None,
    ) -> tuple[mx.array, mx.array]:
        plan = self.stage_plan
        args = self.args  # pyright: ignore[reportAny]
        core = cast(range, args.loop_core)  # pyright: ignore[reportAny]
        layers = cast(list[Any], self.layers)
        caches = iter(cache)

        def run(
            indices: range,
            hidden: mx.array,
            blocks: mx.array | None,
            bank: tuple[mx.array, mx.array] | None = None,
        ) -> tuple[mx.array, mx.array | None]:
            for j, i in enumerate(indices):
                messages = None if bank is None else self.message_input(bank, j)  # pyright: ignore[reportAny]
                hidden, blocks = layers[i](  # pyright: ignore[reportAny]
                    hidden,
                    blocks,
                    cache=next(caches),
                    conv_mask=conv_mask,
                    messages=messages,
                )
            return hidden, blocks

        hidden_states, block_states = run(plan.prelude, hidden_states, block_states)
        if plan.has_loop:
            prelude = (hidden_states, block_states)
            prelude_blocks = 0 if block_states is None else block_states.shape[0]
            for loop_pass in range(cast(int, args.loop_config["num_passes"])):  # pyright: ignore[reportAny]
                bank = None
                if loop_pass > 0:
                    assert block_states is not None
                    bank = (
                        block_states[prelude_blocks + 1 :],
                        unweighted_rms_norm(hidden_states.astype(mx.float32)),
                    )
                    hidden_states, block_states = prelude
                hidden_states, block_states = run(
                    core, hidden_states, block_states, bank
                )
        hidden_states, block_states = run(plan.tail, hidden_states, block_states)
        assert block_states is not None
        return hidden_states, block_states

    def finish(self, hidden_states: mx.array, block_states: mx.array) -> mx.array:
        """The last stage's final residual mixer and norm."""
        normed_states = unweighted_rms_norm(hidden_states.astype(mx.float32))
        output = self.final_input(block_states, normed_states)[..., 0, :]  # pyright: ignore[reportAny]
        return cast(mx.array, self.norm(output)).astype(hidden_states.dtype)  # pyright: ignore[reportAny]

    def __call__(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        stage = self.exo_stage
        first, last = stage.rank == 0, stage.rank == stage.size - 1
        if input_embeddings is None:
            input_embeddings = cast(mx.array, self.embed(inputs))
        hidden_states = input_embeddings
        dtype = hidden_states.dtype
        if cache is None:
            cache = [None] * len(self.layer_visits)
        conv_mask = None
        if cache[0] is not None:
            conv_mask = cast(
                mx.array | None, cache[0][1].make_mask(hidden_states.shape[1])
            )  # pyright: ignore[reportAny]

        block_states: mx.array | None = None
        if not first:
            num_blocks = blocks_before(self.args, stage.start)  # pyright: ignore[reportAny]
            mx.eval(hidden_states)
            states = mx.distributed.recv(
                (num_blocks + 1, *hidden_states.shape),
                mx.float32,
                stage.rank - 1,
                group=stage.group,
            )
            mx.eval(states)
            hidden_states = states[0].astype(dtype)
            block_states = states[1:] if num_blocks else None

        hidden_states, block_states = self._run_owned(
            hidden_states, block_states, cache, conv_mask
        )

        if not last:
            states = mx.concatenate(
                [hidden_states.astype(mx.float32)[None], block_states]
            )
            mx.eval(states)
            sent = mx.distributed.send(states, stage.rank + 1, group=stage.group)
            mx.eval(sent)
            # Same shape and dtype as the last stage's output; only that one is used.
            output = hidden_states
        else:
            output = self.finish(hidden_states, block_states)
            mx.eval(output)

        if stage.size > 1:
            batch = output.shape[0]
            gathered = mx.distributed.all_gather(output, group=stage.group)
            mx.eval(gathered)
            output = gathered[(stage.size - 1) * batch : stage.size * batch]
        return output


def make_stage(
    model: nn.Module, stage: LoopStage, *, drop_vision: bool = True
) -> list[nn.Module]:
    """Restrict a loaded (lazy) Model to `stage`: drop the layers it doesn't run (and the
    vision tower, which text-only serving never uses) before anything is evaluated.
    Returns the stage's layers."""
    assert isinstance(model, Model)
    inkling = cast(nn.Module, model.model)  # pyright: ignore[reportAny]
    text = cast(TextModel, inkling.language_model)  # pyright: ignore[reportAny]
    check_cut(text.args, stage.start, stage.end)  # pyright: ignore[reportAny]
    if drop_vision:
        inkling.pop("vision_tower", None)
    layers = cast(list[nn.Module], text.layers)  # pyright: ignore[reportAny]
    text.layers = [  # pyright: ignore[reportAttributeAccessIssue]
        layer if stage.start <= i < stage.end else None
        for i, layer in enumerate(layers)
    ]
    text.start_idx = stage.start  # pyright: ignore[reportAttributeAccessIssue]
    text.end_idx = stage.end  # pyright: ignore[reportAttributeAccessIssue]
    text.__class__ = PipelinedTextModel
    cast(PipelinedTextModel, text).exo_stage = stage
    return [layers[i] for i in range(stage.start, stage.end)]


def pipeline_parallel(
    model: nn.Module,
    group: mx.distributed.Group,
    model_shard_meta: PipelineShardMetadata,
) -> Generator[ModelLoadingResponse, None, nn.Module]:
    rank, size = model_shard_meta.device_rank, model_shard_meta.world_size
    assert rank == group.rank() and size == group.size()
    owned = make_stage(
        model,
        LoopStage(
            group=group,
            start=model_shard_meta.start_layer,
            end=model_shard_meta.end_layer,
            rank=rank,
            size=size,
        ),
    )
    for i, layer in enumerate(owned):
        mx.eval(layer.parameters())
        mx.clear_cache()
        yield ModelLoadingResponse(layers_loaded=i, total=len(owned))
    return model
