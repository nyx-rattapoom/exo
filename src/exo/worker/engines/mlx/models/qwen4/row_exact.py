"""Qwen4 decode steps that give a token the same bits whatever the step's size
(``EXO_ROW_EXACT``, on unless "0").

Guess-ahead (generator/mtp_speculative.py, generator/mtp_overlap.py) reads one, two or three
tokens a step. In exact arithmetic a token's scores don't depend on that. In MLX they do: a
matrix times one row runs in one kernel (``qmv_fast``, ``gemv``), times two or three rows in
another (``qmv_wide``, ``gemv_wide``), and the two add the same products in another order.
The last bits differ, and where two tokens are almost equally likely the other one can win.
So with guess-ahead the same request could be worded in another way.

Here a single row is sent twice and the first result kept, so it runs in the kernel that
steps of two and three rows run in. Only four kinds of layer need it: the hyper-connection
mixers, the Gated DeltaNet's two small projections, the router and the output layer. The
trellis-coded layers and the attention already compute each row alone. The sparse attention's
block search needs nothing either: on an M4 its product gives a row the same bits in up to 12
rows, and a step of three tokens has 12 (4 heads each); from 13 on they differ (MLX 0.33.0).
Steps of two and three rows stay as they are, and so does the guess-ahead head, whose tokens
are only guesses.

It holds for trellis-coded (oQh v2) checkpoints. In others every projection and the experts
differ too, so there nothing is changed. It rests on MLX's choice of kernels: run
``test_qwen4_row_exact.py`` on an M4 after every MLX update.
"""

import os
from collections.abc import Callable
from typing import cast

import mlx.core as mx
import mlx.nn as nn

from exo.worker.engines.mlx.trellis.linear import TrellisLinear

ROW_EXACT_ENV = "EXO_ROW_EXACT"


def row_exact_from_env(value: str | None) -> bool:
    """EXO_ROW_EXACT: on unless "0", "false", "no" or "off"."""
    return (value or "1").strip().lower() not in ("0", "false", "no", "off")


def row_as_in_longer_steps(
    layer: Callable[[mx.array], mx.array], x: mx.array
) -> mx.array:
    """``layer(x)`` for a linear layer; a single row goes through the kernel that two and
    three rows go through."""
    if x.ndim < 2 or x.size != x.shape[-1]:
        return layer(x)
    return layer(mx.concatenate([x, x], axis=-2))[..., :1, :]


def use_exact_rows(model: nn.Module, group: mx.distributed.Group | None) -> bool:
    """After loading, before the first forward: turn it on in the layers of ``model`` that
    have a ``row_exact`` switch, if the model is trellis coded and every rank of ``group``
    has it on. The ranks must agree: when they decode without guess-ahead each of them
    computes the scores and draws the token itself. Returns whether it is on."""
    from exo.worker.runner.bootstrap import logger

    modules = cast(
        list[nn.Module],
        model.modules(),  # pyright: ignore[reportUnknownMemberType]
    )
    wanted = row_exact_from_env(os.environ.get(ROW_EXACT_ENV)) and any(
        isinstance(module, TrellisLinear) for module in modules
    )
    on = wanted
    if group is not None:
        # On the CPU, where a wait for a rank that is still loading can't time out
        votes = mx.distributed.all_gather(
            mx.array([int(wanted)], dtype=mx.int32),
            group=group,
            stream=mx.default_stream(mx.Device(mx.cpu)),
        )
        mx.eval(votes)
        on = all(cast(list[int], votes.tolist()))
        if wanted and not on:
            logger.warning(f"{ROW_EXACT_ENV} is not on for every node: off")
    for module in modules:
        if hasattr(module, "row_exact"):
            setattr(module, "row_exact", on)  # noqa: B010
    logger.info(
        "qwen4_exp: steps of one, two and three tokens give the same bits"
        if on
        else f"qwen4_exp: a token's last bits depend on the step's size ({ROW_EXACT_ENV})"
    )
    return on
