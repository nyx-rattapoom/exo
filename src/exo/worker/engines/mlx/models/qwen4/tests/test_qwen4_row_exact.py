# pyright: reportAny=false, reportUnknownMemberType=false, reportPrivateUsage=false
"""Decode steps of one, two and three tokens give a token the same bits (row_exact.py).

On a CPU that computes every row alone the difference between MLX's Metal kernels is
planted: a single row through one of the four kinds of layer comes out a little off. Not
every CPU library does that; where it doesn't, only the shapes the layers get are checked.
The tests on a GPU check MLX's kernels themselves; run them on an M4 after every MLX update.
"""

from collections.abc import Callable, Generator, Sequence
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import cast

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from exo.worker.engines.mlx.generator import mtp_speculative
from exo.worker.engines.mlx.generator.generate import patch_embed_tokens
from exo.worker.engines.mlx.models.qwen4 import qwen4_exp, row_exact
from exo.worker.engines.mlx.models.qwen4.qwen4_exp import (
    GatedDeltaNet,
    GatedResidual,
    Model,
    QSAIndexer,
    TextArgs,
)
from exo.worker.engines.mlx.models.qwen4.qwen4_exp_mtp import MTPTracker
from exo.worker.engines.mlx.models.qwen4.row_exact import (
    ROW_EXACT_ENV,
    row_as_in_longer_steps,
    row_exact_from_env,
    use_exact_rows,
)
from exo.worker.engines.mlx.models.qwen4.tests.test_qwen4_exp import (
    _attached_tiny_model,
)
from exo.worker.engines.mlx.models.qwen4.tests.test_qwen4_exp_exact_prefill import (
    SERVED,
)
from exo.worker.engines.mlx.models.qwen4.tests.test_qwen4_exp_mtp import _random_head
from exo.worker.engines.mlx.types import Model as ExoModel
from exo.worker.engines.mlx.vision import create_vision_embeddings

PROMPT = [int(t) for t in np.random.default_rng(4).integers(0, 240, size=60)]
REPLY = [int(t) for t in np.random.default_rng(5).integers(0, 240, size=12)]
PICTURE = 251  # the token whose places a picture's features take


@pytest.fixture
def on_the_cpu() -> Generator[None]:
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


def _modules(module: nn.Module) -> list[nn.Module]:
    return cast(list[nn.Module], module.modules())


def _switches(model: Model) -> list[bool]:
    return [cast(bool, m.row_exact) for m in _modules(model) if hasattr(m, "row_exact")]


def _pretend_coded(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tiny model's plain linears stand for the trellis-coded ones."""
    monkeypatch.setattr(row_exact, "TrellisLinear", nn.Linear)


def test_a_single_row_is_sent_twice() -> None:
    seen: list[tuple[int, ...]] = []

    def layer(x: mx.array) -> mx.array:
        seen.append(x.shape)
        return x * 2

    x = mx.arange(8.0).reshape(1, 1, 8)
    assert mx.array_equal(row_as_in_longer_steps(layer, x), x * 2).item()
    for rows in (2, 3):
        longer = mx.zeros((1, rows, 8))
        assert row_as_in_longer_steps(layer, longer).shape == longer.shape
    assert seen == [(1, 2, 8), (1, 2, 8), (1, 3, 8)]


@pytest.mark.parametrize(
    ("value", "on"), [(None, True), ("1", True), ("0", False), ("off", False)]
)
def test_the_environment_switches_it(value: str | None, on: bool) -> None:
    assert row_exact_from_env(value) is on


@pytest.mark.usefixtures("on_the_cpu")
def test_it_is_on_in_the_trunk_of_a_coded_model_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ROW_EXACT_ENV, raising=False)
    model = _attached_tiny_model(tmp_path)
    head = _random_head(model.language_model.args)
    object.__setattr__(model.language_model, "mtp", MTPTracker(head, None))
    assert not use_exact_rows(model, None) and not model.steps_agree
    _pretend_coded(monkeypatch)
    assert use_exact_rows(model, None) and model.steps_agree
    assert all(_switches(model)) and len(_switches(model)) > 2 * len(model.layers)
    mixers = [m for m in _modules(head) if isinstance(m, GatedResidual)]
    assert mixers and not any(m.row_exact for m in mixers)
    monkeypatch.setenv(ROW_EXACT_ENV, "0")
    assert not use_exact_rows(model, None) and not any(_switches(model))


@pytest.mark.usefixtures("on_the_cpu")
@pytest.mark.parametrize("others", [0, 1])
def test_every_rank_must_have_it_on(
    others: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ROW_EXACT_ENV, raising=False)
    _pretend_coded(monkeypatch)
    model = _attached_tiny_model(tmp_path)

    def all_gather(x: mx.array, **_: object) -> mx.array:
        return mx.concatenate([x, mx.array([others], dtype=x.dtype)])

    monkeypatch.setattr(mx.distributed, "all_gather", all_gather)
    group = cast(mx.distributed.Group, object())
    assert use_exact_rows(model, group) is (others == 1)
    assert set(_switches(model)) == {others == 1}


def four_kinds(model: Model) -> set[int]:
    layers: list[nn.Module] = [model.language_model.lm_head]
    for module in _modules(model):
        if isinstance(module, GatedResidual):
            layers += [module.input_mix_weight_down, module.input_mix_weight_up]
            if module.block_inject_weight is not None:
                layers.append(module.block_inject_weight)
        elif isinstance(module, GatedDeltaNet):
            layers += [module.in_proj_a, module.in_proj_b]
    return {id(layer) for layer in layers}


def _picture(model: Model) -> AbstractContextManager[None]:
    """While the prompt is read: made-up features take the place of all its tokens from
    the tenth to the last two, with which decoding starts."""
    exo_model = cast(ExoModel, cast(object, model))
    tokens = mx.array([*PROMPT[:10], *[PICTURE] * (len(PROMPT) - 12), *PROMPT[-2:]])
    width = model.language_model.args.hidden_size
    features = 0.1 * mx.random.normal((len(PROMPT) - 12, width), key=mx.random.key(1))
    embeddings = create_vision_embeddings(exo_model, tokens, features, PICTURE)
    return patch_embed_tokens(exo_model, embeddings, token_count=len(PROMPT))


def _reply_scores(
    model: Model, steps: Sequence[int], picture: bool = False
) -> mx.array:
    """The scores after the prompt's last two tokens and each token of the reply, read in
    ``steps`` (tokens a step); a step of several is a verify step whose last draft is wrong
    and taken back."""
    cache = model.make_cache()
    with _picture(model) if picture else nullcontext():
        mx.eval(model(mx.array([PROMPT[:-2]]), cache))
    out: list[mx.array] = []
    if steps[0] == 1:  # as the loop without guess-ahead starts
        model(mx.array([PROMPT[-2:-1]]), cache)
        out.append(model(mx.array([PROMPT[-1:]]), cache))
    else:
        out.append(model(mx.array([PROMPT[-2:]]), cache)[:, -1:])
    at = 0
    while at < len(REPLY):
        rows = min(steps[len(out) % len(steps)], len(REPLY) - at)
        if rows == 1:
            out.append(model(mx.array([REPLY[at : at + 1]]), cache))
            at += 1
            continue
        kept = rows - 1
        model.spec_begin_verify(cache, rows)
        tokens = [*REPLY[at : at + kept], (REPLY[at + kept] + 1) % 240]
        out.append(model(mx.array([tokens]), cache)[:, :kept])
        model.spec_end_verify()
        model.spec_rollback(cache, 1)
        at += kept
    return mx.concatenate(out, axis=1)


def _rows_are_computed_alone() -> bool:
    """Whether this CPU gives a row the same bits in a product of one, two or three rows."""
    mx.random.seed(6)
    for inputs, outputs in ((32, 64), (64, 32), (64, 256), (128, 64)):
        weight = mx.random.normal((inputs, outputs))
        x = mx.random.normal((3, inputs))
        alone = mx.concatenate([x[i : i + 1] @ weight for i in range(3)])
        for rows in (2, 3):
            if not mx.array_equal(x[:rows] @ weight, alone[:rows]).item():
                return False
    return True


@pytest.mark.usefixtures("on_the_cpu")
@pytest.mark.parametrize("on", [True, False])
def test_no_single_row_reaches_the_four_kinds_of_layer(
    on: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _attached_tiny_model(tmp_path)
    kinds = four_kinds(model)
    real = cast(Callable[[nn.Linear, mx.array], mx.array], nn.Linear.__call__)
    rows: dict[int, set[int]] = {}

    def noted(self: nn.Linear, x: mx.array) -> mx.array:
        if id(self) in kinds:
            rows.setdefault(id(self), set()).add(x.size // x.shape[-1])
        return real(self, x)

    monkeypatch.setenv(ROW_EXACT_ENV, "1" if on else "0")
    _pretend_coded(monkeypatch)
    assert use_exact_rows(model, None) is on
    cache = model.make_cache()
    mx.eval(model(mx.array([PROMPT]), cache))
    monkeypatch.setattr(nn.Linear, "__call__", noted)
    mx.eval(model(mx.array([REPLY[:1]]), cache))
    assert rows.keys() == kinds
    assert all(seen == {2 if on else 1} for seen in rows.values())


@pytest.mark.usefixtures("on_the_cpu")
@pytest.mark.parametrize("picture", [False, True])
@pytest.mark.parametrize("on", [True, False])
def test_the_scores_do_not_depend_on_the_steps(
    on: bool, picture: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not _rows_are_computed_alone():
        pytest.skip("this CPU library gives a row other bits in a longer step")
    model = _attached_tiny_model(tmp_path)
    kinds = four_kinds(model)
    real = cast(Callable[[nn.Linear, mx.array], mx.array], nn.Linear.__call__)

    def as_on_metal(self: nn.Linear, x: mx.array) -> mx.array:
        y = real(self, x)
        return y * (1 + 1e-6) if id(self) in kinds and x.size == x.shape[-1] else y

    monkeypatch.setattr(nn.Linear, "__call__", as_on_metal)
    monkeypatch.setenv(ROW_EXACT_ENV, "1" if on else "0")
    _pretend_coded(monkeypatch)
    assert use_exact_rows(model, None) is on
    alone = _reply_scores(model, [1], picture)
    assert not picture or not mx.array_equal(alone, _reply_scores(model, [1])).item()
    for steps in ([2], [3], [3, 1, 2]):
        scores = _reply_scores(model, steps, picture)
        assert mx.array_equal(scores, alone).item() is on, steps


# (inputs, outputs, bits, group size) as in the oQ4h checkpoint; bits 0: 16-bit weights.
# The output layer with fewer tokens
KERNELS = {
    "mixer down": (8192, 512, 8, 64),
    "mixer up": (512, 8192, 8, 64),
    "mixer inject": (8192, 4, 8, 64),
    "gated delta": (2048, 32, 8, 64),
    "router": (2048, 256, 0, 0),
    "output layer": (2048, 8192, 6, 64),
}


@pytest.mark.skipif(not mx.metal.is_available(), reason="compares Metal kernels")
@pytest.mark.parametrize("kind", KERNELS)
def test_metal_gives_a_row_the_same_bits_in_every_step(kind: str) -> None:
    inputs, outputs, bits, group_size = KERNELS[kind]
    mx.random.seed(3)
    layer: nn.Module = nn.Linear(inputs, outputs, bias=False)
    layer.set_dtype(mx.bfloat16)
    if bits:
        layer = nn.QuantizedLinear.from_linear(layer, group_size=group_size, bits=bits)
        layer.set_dtype(mx.bfloat16)
    call = cast(Callable[[mx.array], mx.array], layer)
    for _ in range(20):
        x = mx.random.normal((1, 3, inputs)).astype(mx.bfloat16)
        three = call(x)
        two = mx.concatenate([call(x[:, :2]), call(x[:, 1:])], axis=1)
        assert mx.array_equal(two, three[:, mx.array([0, 1, 1, 2])]).item()
        for i in range(3):
            alone = row_as_in_longer_steps(call, x[:, i : i + 1])
            assert mx.array_equal(alone, three[:, i : i + 1]).item(), i


# The block search multiplies the queries of all heads and tokens of a step in one product. On
# an M4 (MLX 0.33.0) a row has the same bits in products of up to this many rows
_SAME_BITS_UP_TO = 12
_LARGEST_STEP = max(qwen4_exp.SPEC_MAX_ROWS, mtp_speculative.SPEC_MAX_ROWS)


def test_the_largest_step_stays_where_the_block_search_keeps_its_bits() -> None:
    """A step of more tokens needs another way to score blocks. Runs without an M4."""
    assert (
        TextArgs.from_dict(SERVED).indexer_n_heads * _LARGEST_STEP <= _SAME_BITS_UP_TO
    )


@pytest.mark.skipif(not mx.metal.is_available(), reason="compares Metal kernels")
@pytest.mark.parametrize("keys", [2100, 20_000, 34_000, 126_000])
def test_metal_scores_a_rows_blocks_with_the_same_bits_in_every_step(keys: int) -> None:
    mx.random.seed(keys)
    args = TextArgs.from_dict(SERVED)
    indexer = QSAIndexer(args, int(args.head_dim * args.partial_rotary_factor))
    indexer.set_dtype(mx.bfloat16)
    heads, dims = indexer.n_heads, indexer.head_dim
    pooled = mx.random.normal((1, keys // indexer.ratio, dims))
    for _ in range(20):
        projected = mx.random.normal((1, _LARGEST_STEP, heads * dims))
        queries = projected.astype(mx.bfloat16).reshape(1, _LARGEST_STEP, heads, dims)
        whole = indexer._block_scores(queries, pooled, keys)
        for first in range(_LARGEST_STEP):
            for last in range(first + 1, _LARGEST_STEP + 1):
                part = indexer._block_scores(
                    queries[:, first:last], pooled, keys + first
                )
                assert mx.array_equal(part, whole[:, first:last]).item(), (first, last)
