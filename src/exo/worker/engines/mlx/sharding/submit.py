"""Hand a forward pass to the GPU in parts while the rest of it is still being built.

MLX builds a pass's graph on the CPU without running it, so the GPU sits idle until the
whole graph is built and evaluated. ``mx.async_eval`` on the hidden state every few layers
lets the GPU start on the layers built so far while Python builds the next ones. The graph,
and so every output bit, is the same either way: only when its parts start changes.

Taken from strata-mlx (``engine.py`` ``SUBMIT_EVERY``, experiment e57: every 6 layers took
2.4-3.0 ms off a one-token pass of Qwen4-35B-A3B on an M4 Max; cutting every 3 to 8 layers
was within 0.5 ms of that). In a pipeline each stage submits within its own layers; the
stage's first and last layers already evaluate at their receive and send.

Not for tensor parallelism: there the layers hold all-reduces, and a rank that started its
GPU early would wait in one for a rank still building its graph (see
``Qwen4ExpModel.tensor_group``).
"""

import os

import mlx.core as mx
import mlx.nn as nn

from exo.worker.engines.mlx.sharding.blocks import CustomMlxLayer, LayerCallable
from exo.worker.engines.mlx.sharding.pipeline import get_inner_model, get_layers

SUBMIT_EVERY_ENV = "EXO_SUBMIT_EVERY"
DEFAULT_SUBMIT_EVERY = 6


def submit_every_from_env(value: str | None) -> int:
    """Layers per submitted part from EXO_SUBMIT_EVERY: unset is the default (6), 0 turns
    submitting in parts off."""
    if value is None or value.strip() == "":
        return DEFAULT_SUBMIT_EVERY
    try:
        every = int(value)
    except ValueError:
        raise ValueError(
            f"{SUBMIT_EVERY_ENV} must be a whole number of layers (0 = off), got {value!r}"
        ) from None
    if every < 0:
        raise ValueError(
            f"{SUBMIT_EVERY_ENV} must be a whole number of layers (0 = off), got {value!r}"
        )
    return every


def submit_every() -> int:
    return submit_every_from_env(os.environ.get(SUBMIT_EVERY_ENV))


def submit_points(layer_count: int, every: int) -> list[int]:
    """The layers (indices into a stage's layers) after which the pass so far is submitted:
    every `every`-th layer, except the first and the last. A pipeline stage's first layer
    already evaluates at its receive and its last at its send (and the end of the pass is
    evaluated by whoever reads the output), so a submit there would only add a wait."""
    if every <= 0:
        return []
    return [index for index in range(every - 1, layer_count - 1, every) if index > 0]


class SubmitPartLayer(CustomMlxLayer):
    """A layer whose output, and everything the pass computed before it, is handed to the
    GPU as soon as the layer's part of the graph is built."""

    def __call__(self, x: mx.array, *args: object, **kwargs: object) -> mx.array:
        output = self.original_layer(x, *args, **kwargs)
        mx.async_eval(output)
        return output


def submit_forward_in_parts(model: nn.Module, every: int) -> list[int]:
    """Wrap the model's (stage's) layers at the submit points in SubmitPartLayer, in place.
    Returns the wrapped layers' indices. Applied once, after the model is loaded and split:
    the pipeline wrappers sit on the first and last layers, which are never submit points."""
    layers: list[LayerCallable] = get_layers(get_inner_model(model))
    points = submit_points(len(layers), every)
    for index in points:
        layer = layers[index]
        if isinstance(layer, CustomMlxLayer):
            raise RuntimeError(
                f"layer {index} is already wrapped ({type(layer).__name__}); "
                "submitting in parts must not wrap it again"
            )
        layers[index] = SubmitPartLayer(layer)
    return points
