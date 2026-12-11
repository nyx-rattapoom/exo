# pyright: reportAny=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownLambdaType=false, reportPrivateUsage=false, reportUnusedFunction=false
"""The hyper-connection kernels (hc_kernels.py) against the plain ops they replace:
- at the production checkpoint's geometry (hidden 2048, low rank 256, four streams) and
  its 8-bit group-64 projections, and at 4-bit group 32/64 (and 5/6-bit), for 1 to 16 rows
  (decode, MTP verify steps), with and without the pending residual write and the
  injection rows: the outputs within a few 16-bit ulps, the written streams the same bits;
- the one-launch down/inject projection and the compiled one-token path: the same bits;
- what the kernels don't take (prefill rows, float32, unquantized, the CPU, the switch
  off, a kernel that fails) runs the plain ops;
- a tiny model decodes the same greedy tokens with the kernels as without, and its MTP
  verify rows stay close.
"""

from collections.abc import Generator
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from exo.worker.engines.mlx.models.qwen4 import hc_kernels
from exo.worker.engines.mlx.models.qwen4.qwen4_exp import (
    GatedResidual,
    Model,
    TextArgs,
    add_to_streams,
)
from exo.worker.engines.mlx.models.qwen4.tests.test_qwen4_exp import (
    TINY,
    _attached_tiny_model,
)

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(), reason="the kernels need a Metal GPU"
)

HIDDEN, LOWRANK = 2048, 256  # Qwen4-35B-A3B
# (bits, group size): the oQ4e checkpoint's HC projections are 8-bit group 64
QUANTS = [(8, 64), (4, 64), (4, 32), (8, 32), (5, 64), (6, 64)]
ROWS = [1, 2, 3, 4, 6, 7, 16]


@pytest.fixture(autouse=True)
def _fresh_kernels(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    """Kernels on, and no checked or failed specializations carried between tests."""
    monkeypatch.setattr(hc_kernels, "ENABLED", True)
    monkeypatch.setattr(hc_kernels, "_VALIDATED", set())
    monkeypatch.setattr(hc_kernels, "_BROKEN", set())
    yield


def _module(
    bits: int,
    group: int,
    combine: bool,
    hidden: int = HIDDEN,
    lowrank: int = LOWRANK,
    quantize: bool = True,
    dtype: mx.Dtype = mx.bfloat16,
) -> GatedResidual:
    args = TextArgs.from_dict(
        {"hidden_size": hidden, "hc_lowrank": lowrank, "hc_count": 4}
    )
    mx.random.seed(bits * 100 + group + int(combine))
    module = GatedResidual(args, use_combine=combine)
    width = 4 * hidden
    params: dict[str, dict[str, mx.array]] = {
        "hc_norm": {"weight": mx.random.normal((width,)) * 0.2},
        "input_mix_weight_down": {"weight": mx.random.normal((lowrank, width)) * 0.02},
        "input_mix_weight_up": {"weight": mx.random.normal((width, lowrank)) * 0.06},
    }
    if combine:
        params["block_inject_weight"] = {"weight": mx.random.normal((4, width)) * 0.02}
    module.update(params)
    if quantize:
        nn.quantize(module, group_size=group, bits=bits)
    module.set_dtype(dtype)
    mx.eval(module.parameters())
    return module


def _streams(
    rows: int, dtype: mx.Dtype = mx.bfloat16, hidden: int = HIDDEN
) -> mx.array:
    return (mx.random.normal((1, rows, 4 * hidden)) * 3).astype(dtype)


def _within(got: mx.array, want: mx.array) -> None:
    """Within a few 16-bit ulps of the output's scale: the kernels' float32 epilogues
    against the plain ops' per-op rounding (measured on an M4: worst 0.93 % of the scale,
    i.e. two bfloat16 ulps, and on average 0.095 % for the block input). The injection
    weights are four values near 1 a row, so they are held to the worst case only."""
    got32, want32 = got.astype(mx.float32), want.astype(mx.float32)
    scale = float(mx.abs(want32).max().item())
    diff = mx.abs(got32 - want32)
    assert float(diff.max().item()) <= 1.5e-2 * scale
    if want.shape[-1] > 4:
        assert float(diff.mean().item()) <= 1.5e-3 * scale


def _same(a: mx.array, b: mx.array) -> bool:
    return a.shape == b.shape and bool(mx.array_equal(a, b).item())


@pytest.mark.parametrize("combine", [True, False], ids=["block", "mixer"])
@pytest.mark.parametrize(
    ("bits", "group"), QUANTS, ids=[f"{b}bit-g{g}" for b, g in QUANTS]
)
def test_fused_mix_matches_the_plain_ops(bits: int, group: int, combine: bool) -> None:
    module = _module(bits, group, combine)
    state = module._kernels()
    assert state.layout is not None
    for rows in ROWS:
        hyper = _streams(rows)
        fused = hc_kernels.fused_mix(state.layout, hyper, max_rows=16)
        assert fused is not None, rows
        mixed, streams, inject = fused
        plain_mixed, plain_inject = module.plain_mix(hyper)
        assert streams is hyper
        _within(mixed, plain_mixed)
        if not combine:
            assert inject is None and plain_inject is None
            continue
        assert inject is not None and plain_inject is not None
        _within(inject, plain_inject)
        # With the previous block's write folded into the norm
        branch = mx.random.normal((1, rows, HIDDEN)).astype(mx.bfloat16)
        gate = (mx.random.uniform(shape=(1, rows, 4)) * 2).astype(mx.bfloat16)
        written = add_to_streams(hyper, branch, gate)
        fused = hc_kernels.fused_mix(state.layout, hyper, (branch, gate), max_rows=16)
        assert fused is not None
        mixed, streams, inject = fused
        assert _same(streams, written), rows
        plain_mixed, plain_inject = module.plain_mix(written)
        assert inject is not None and plain_inject is not None
        _within(mixed, plain_mixed)
        _within(inject, plain_inject)


@pytest.mark.parametrize(
    ("bits", "group"), QUANTS, ids=[f"{b}bit-g{g}" for b, g in QUANTS]
)
def test_the_one_launch_projection_and_the_compiled_path_are_exact(
    bits: int, group: int
) -> None:
    module = _module(bits, group, combine=True)
    state = module._kernels()
    assert state.layout is not None and hc_kernels.projection_usable(state.layout)
    assert module.block_inject_weight is not None
    hyper = _streams(1)
    normed = module.hc_norm(hyper)
    down, inject = hc_kernels.hybrid_projection(state.layout, normed)
    assert _same(down, module.input_mix_weight_down(normed))
    assert _same(inject, module.block_inject_weight(normed))
    assert state.compiled is not None
    compiled_mixed, compiled_inject = state.compiled(hyper)
    plain_mixed, plain_inject = module.plain_mix(hyper)
    assert plain_inject is not None
    assert _same(compiled_mixed, plain_mixed)
    assert _same(compiled_inject, plain_inject)


def test_mix_takes_the_kernels_for_short_rows_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _module(8, 64, combine=True)
    calls: list[int] = []
    real = hc_kernels.fused_mix

    def counted(*args: object, **kwargs: object) -> object:
        result = real(*args, **kwargs)  # pyright: ignore[reportArgumentType]
        if result is not None:
            calls.append(1)
        return result

    monkeypatch.setattr(hc_kernels, "fused_mix", counted)
    for rows in range(1, hc_kernels.fast_rows() + 1):
        hyper = _streams(rows)
        mixed, inject = module.mix(hyper)
        plain_mixed, plain_inject = module.plain_mix(hyper)
        assert inject is not None and plain_inject is not None
        _within(mixed, plain_mixed)
        _within(inject, plain_inject)
    assert len(calls) == hc_kernels.fast_rows()
    # A prefill chunk runs the plain ops, the same bits
    hyper = _streams(hc_kernels.fast_rows() + 1)
    mixed, inject = module.mix(hyper)
    plain_mixed, plain_inject = module.plain_mix(hyper)
    assert inject is not None and plain_inject is not None
    assert _same(mixed, plain_mixed) and _same(inject, plain_inject)
    assert len(calls) == hc_kernels.fast_rows()


@pytest.mark.parametrize(
    "case", ["switched off", "float32", "unquantized", "cpu", "kernel fails"]
)
def test_what_the_kernels_do_not_take_runs_the_plain_ops(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    dtype = mx.float32 if case == "float32" else mx.bfloat16
    module = _module(8, 64, True, quantize=case != "unquantized", dtype=dtype)
    hyper = _streams(1, dtype)
    branch = mx.random.normal((1, 1, HIDDEN)).astype(dtype)
    gate = mx.random.uniform(shape=(1, 1, 4)).astype(dtype)
    tried: list[int] = []
    if case == "switched off":
        monkeypatch.setattr(hc_kernels, "ENABLED", False)
    elif case == "kernel fails":

        def broken(*args: object) -> object:
            tried.append(1)
            raise RuntimeError("no Metal for you")

        monkeypatch.setattr(hc_kernels, "_launch_v1", broken)
        monkeypatch.setattr(hc_kernels, "_launch_v2", broken)
    device = mx.default_device()
    if case == "cpu":
        mx.set_default_device(mx.cpu)
    try:
        mixed, inject = module.mix(hyper)
        streams, written_mixed, written_inject = module.mix_written(hyper, branch, gate)
        plain_mixed, plain_inject = module.plain_mix(hyper)
        want_streams = add_to_streams(hyper, branch, gate)
        want_mixed, want_inject = module.plain_mix(want_streams)
        mx.eval(mixed, written_mixed)
    finally:
        mx.set_default_device(device)
    assert inject is not None and plain_inject is not None
    assert written_inject is not None and want_inject is not None
    assert _same(streams, want_streams)
    if case == "kernel fails":
        # One-row bf16: the compiled plain path, the same bits; the broken kernels were
        # tried once per specialization (with and without the write), then never again
        assert len(tried) == 2
        module.mix(hyper)
        module.mix_written(hyper, branch, gate)
        assert len(tried) == 2
    for got, want in ((mixed, plain_mixed), (inject, plain_inject)):
        assert _same(got, want)
    for got, want in ((written_mixed, want_mixed), (written_inject, want_inject)):
        assert _same(got, want)
    if case in ("switched off", "float32", "cpu"):
        state = module._kernel_state
        assert state is None or state.layout is None or case == "cpu"


# ------------------------------------------------------------------------ tiny model

# The tiny model of test_qwen4_exp.py, wide enough for the kernels' geometry. It routes to
# every expert and its indexer selects every key: a top-k selection (experts, QSA blocks)
# that flips on a near-tie turns an ulp of difference into a different step, which would
# make a greedy comparison of this random model test its near-ties rather than the kernels.
TINY_HC: dict[str, object] = {
    **TINY,
    "hidden_size": 128,
    "hc_lowrank": 64,
    "num_experts_per_tok": 8,
    "indexer_budget": 4096,
}


def _tiny_hc_model(tmp_path: Path, bits: int, group: int) -> Model:
    model = _attached_tiny_model(tmp_path, text_config=TINY_HC)
    nn.quantize(
        model,
        group_size=group,
        bits=bits,
        class_predicate=lambda path, module: (
            isinstance(module, nn.Linear) and "hyper_connection" in path
        ),
    )
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    return model


def _greedy_tokens(model: Model, prompt: list[int], count: int) -> list[int]:
    cache = model.make_cache()
    logits = model(mx.array([prompt]), cache)
    out = [int(mx.argmax(logits[0, -1]).item())]
    while len(out) < count:
        logits = model(mx.array([[out[-1]]]), cache)
        out.append(int(mx.argmax(logits[0, -1]).item()))
    return out


@pytest.mark.parametrize(
    ("bits", "group"), [(8, 64), (4, 32)], ids=["8bit-g64", "4bit-g32"]
)
def test_a_tiny_model_decodes_the_same_greedy_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bits: int, group: int
) -> None:
    model = _tiny_hc_model(tmp_path, bits, group)
    prompt = [int(t) for t in np.random.default_rng(5).integers(0, 240, size=24)]
    monkeypatch.setattr(hc_kernels, "ENABLED", False)
    plain = _greedy_tokens(model, prompt, 32)
    monkeypatch.setattr(hc_kernels, "ENABLED", True)
    used: list[int] = []
    real = hc_kernels.fused_mix

    def counted(*args: object, **kwargs: object) -> object:
        result = real(*args, **kwargs)  # pyright: ignore[reportArgumentType]
        if result is not None:
            used.append(1)
        return result

    monkeypatch.setattr(hc_kernels, "fused_mix", counted)
    fused = _greedy_tokens(model, prompt, 32)
    # 31 one-token steps x (4 layers x 2 + the mixer); the prompt ran the plain ops
    assert len(used) == 31 * 9
    assert fused == plain


def test_a_tiny_models_verify_rows_stay_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An MTP verify step of three rows (and two) with the kernels against without."""
    model = _tiny_hc_model(tmp_path, 8, 64)
    tokens = [int(t) for t in np.random.default_rng(6).integers(0, 240, size=40)]

    def verify(rows: int) -> mx.array:
        cache = model.make_cache()
        mx.eval(model(mx.array([tokens[:30]]), cache))
        model.spec_begin_verify(cache, rows)
        try:
            out = model(mx.array([tokens[30 : 30 + rows]]), cache)
            mx.eval(out)
        finally:
            model.spec_end_verify()
        return out

    for rows in (2, 3):
        monkeypatch.setattr(hc_kernels, "ENABLED", False)
        plain = verify(rows)
        monkeypatch.setattr(hc_kernels, "ENABLED", True)
        fused = verify(rows)
        assert mx.array_equal(
            mx.argmax(fused, axis=-1), mx.argmax(plain, axis=-1)
        ).item()
        scale = float(mx.abs(plain.astype(mx.float32)).max().item())
        diff = mx.abs(fused.astype(mx.float32) - plain.astype(mx.float32))
        assert float(diff.max().item()) <= 5e-2 * scale
