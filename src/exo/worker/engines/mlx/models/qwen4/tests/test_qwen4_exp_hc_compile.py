"""Qwen4's compiled hyper-connection calls (EXO_QWEN4_HC_COMPILE): the same results as the
plain ops at every decode-sized row count, the plain ops past it and when turned off."""

from typing import cast

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_map

from exo.worker.engines.mlx.models.qwen4 import qwen4_exp
from exo.worker.engines.mlx.models.qwen4.qwen4_exp import (
    HC_COMPILE_MAX_ROWS,
    GatedResidual,
    TextArgs,
    add_to_streams,
    add_to_streams_plain,
    hc_compiles,
    precompile_hyper_connections,
)

ARGS: dict[str, object] = {
    "vocab_size": 256,
    "hidden_size": 64,
    "hc_count": 4,
    "hc_lowrank": 16,
}


def _random_gain(parameter: mx.array) -> mx.array:
    return mx.random.normal(parameter.shape) * 0.1


def _doubled(parameter: mx.array) -> mx.array:
    return parameter * 2


def _module(use_combine: bool = True) -> GatedResidual:
    mx.random.seed(0)
    module = GatedResidual(TextArgs.from_dict(ARGS), use_combine=use_combine)
    # Random gains (they start at zero) so that the norm's (1 + w) is exercised
    module.update(cast(dict[str, object], tree_map(_random_gain, module.parameters())))
    mx.eval(module.parameters())
    return module


def _streams(module: GatedResidual, rows: int) -> tuple[mx.array, mx.array]:
    hyper = mx.random.normal((1, rows, module.hc_count * module.hidden_size))
    block_out = mx.random.normal((1, rows, module.hidden_size))
    return hyper, block_out


@pytest.mark.parametrize("rows", range(1, HC_COMPILE_MAX_ROWS + 1))
def test_compiled_hyper_connection_calls_agree_with_the_plain_ops(
    rows: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(qwen4_exp, "HC_COMPILE", True)
    module = _module()
    hyper, block_out = _streams(module, rows)
    assert hc_compiles(hyper)

    mixed, inject = module.mix(hyper)
    plain_mixed, plain_inject = module.mix_plain(hyper)
    assert inject is not None and plain_inject is not None
    assert mx.allclose(mixed, plain_mixed, rtol=1e-5, atol=1e-6).item()
    assert mx.allclose(inject, plain_inject, rtol=1e-5, atol=1e-6).item()

    streams = add_to_streams(hyper, block_out, inject)
    plain_streams = add_to_streams_plain(hyper, block_out, plain_inject)
    assert mx.allclose(streams, plain_streams, rtol=1e-5, atol=1e-6).item()

    # A mixer without the injection weights (the final mixer, the MTP head's)
    final = _module(use_combine=False)
    final_mixed, none = final.mix(hyper)
    assert none is None
    assert mx.allclose(
        final_mixed, final.mix_plain(hyper)[0], rtol=1e-5, atol=1e-6
    ).item()


def test_longer_calls_and_the_kill_switch_keep_the_plain_ops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(qwen4_exp, "HC_COMPILE", True)
    module = _module()
    assert not hc_compiles(_streams(module, HC_COMPILE_MAX_ROWS + 1)[0])
    assert not hc_compiles(mx.zeros((2, 3, module.hc_count * module.hidden_size)))

    monkeypatch.setattr(qwen4_exp, "HC_COMPILE", False)
    assert not hc_compiles(_streams(module, 1)[0])
    assert precompile_hyper_connections([module], mx.float32) == 0


def test_a_weight_update_after_tracing_is_seen(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(qwen4_exp, "HC_COMPILE", True)
    module = _module()
    container = nn.Sequential(module, module)
    assert precompile_hyper_connections([container, module], mx.float32) == 1

    module.update(cast(dict[str, object], tree_map(_doubled, module.parameters())))
    hyper, _ = _streams(module, 2)
    mixed, _ = module.mix(hyper)
    assert mx.allclose(mixed, module.mix_plain(hyper)[0], rtol=1e-5, atol=1e-6).item()
