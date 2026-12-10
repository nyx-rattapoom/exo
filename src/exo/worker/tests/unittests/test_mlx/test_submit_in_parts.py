# pyright: reportAny=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownLambdaType=false, reportPrivateUsage=false
"""Submitting a forward in parts (sharding/submit.py): where the parts are cut, the
EXO_SUBMIT_EVERY switch, and that a pass submitted in parts gives the same bits as one
evaluated whole - on Qwen3.6 MoE and Qwen4 MoE, through the MTP capture of Qwen3.6's GDN
layers, and in a two-rank pipeline."""

import json
import multiprocessing as mp
import os
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_map
from mlx_lm.models.cache import ArraysCache, KVCache
from mlx_lm.models.qwen3_5 import ModelArgs as Qwen3_5MoeModelArgs
from mlx_lm.models.qwen3_5_moe import Model as Qwen3_5MoeModel

from exo.worker.engines.mlx.models.qwen4.qwen4_exp import Qwen4MoeModel
from exo.worker.engines.mlx.models.registry import architecture_for_model
from exo.worker.engines.mlx.mtp.gdn_rollback import install_gdn_capture
from exo.worker.engines.mlx.sharding import submit
from exo.worker.engines.mlx.sharding.pipeline import (
    PipelineFirstLayer,
    PipelineLastLayer,
    patch_pipeline_model,
)
from exo.worker.engines.mlx.sharding.submit import (
    DEFAULT_SUBMIT_EVERY,
    SubmitPartLayer,
    submit_every_from_env,
    submit_forward_in_parts,
    submit_points,
)


@pytest.mark.parametrize(
    ("layer_count", "every", "points"),
    [
        # A pipeline stage of the 40-layer 35B-A3B models (20/20 split)
        (20, 6, [5, 11, 17]),
        # The whole model on one node
        (40, 6, [5, 11, 17, 23, 29, 35]),
        # Never the stage's last layer: it is evaluated at the send / by the caller
        (18, 6, [5, 11]),
        (6, 6, []),
        (7, 6, [5]),
        # Never the first: it is evaluated at the receive
        (4, 1, [1, 2]),
        (1, 6, []),
        (0, 6, []),
        # Off
        (20, 0, []),
    ],
)
def test_submit_points(layer_count: int, every: int, points: list[int]) -> None:
    assert submit_points(layer_count, every) == points


def test_submit_every_from_env() -> None:
    assert submit_every_from_env(None) == DEFAULT_SUBMIT_EVERY == 6
    assert submit_every_from_env("") == DEFAULT_SUBMIT_EVERY
    assert submit_every_from_env("0") == 0
    assert submit_every_from_env(" 8 ") == 8
    for bad in ("-1", "six", "1.5"):
        with pytest.raises(ValueError, match="EXO_SUBMIT_EVERY"):
            submit_every_from_env(bad)


def _count_async_evals(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls = [0]
    real = mx.async_eval

    def counting(*arrays: mx.array) -> None:
        calls[0] += 1
        real(*arrays)

    monkeypatch.setattr(submit.mx, "async_eval", counting)
    return calls


def _tiny_qwen3_6_moe() -> Qwen3_5MoeModel:
    """Qwen3.6-35B-A3B's architecture (qwen3_5_moe), 8 layers: GDN x3 + attention, twice."""
    mx.random.seed(0)
    model = Qwen3_5MoeModel(
        Qwen3_5MoeModelArgs.from_dict(
            {
                "model_type": "qwen3_5_moe",
                "text_config": {
                    "model_type": "qwen3_5_moe_text",
                    "hidden_size": 64,
                    "intermediate_size": 128,
                    "num_hidden_layers": 8,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 16,
                    "vocab_size": 128,
                    "linear_num_value_heads": 4,
                    "linear_num_key_heads": 2,
                    # Production-shaped GDN heads: the packed Metal kernel needs Dk == 128
                    "linear_key_head_dim": 128,
                    "linear_value_head_dim": 128,
                    "linear_conv_kernel_dim": 4,
                    "full_attention_interval": 4,
                    "num_experts": 8,
                    "num_experts_per_tok": 2,
                    "moe_intermediate_size": 32,
                    "shared_expert_intermediate_size": 32,
                    "rms_norm_eps": 1e-6,
                    "rope_parameters": {
                        "rope_type": "default",
                        "rope_theta": 10000.0,
                        "partial_rotary_factor": 0.25,
                    },
                },
            }
        )
    )
    model.update(
        tree_map(
            lambda p: mx.random.normal(p.shape) * 0.1 if p.dtype == mx.float32 else p,
            model.parameters(),
        )
    )
    mx.eval(model.parameters())
    return model


def _steps(
    model: nn.Module, make_cache: Callable[[], Sequence[object]], prompt: list[int]
) -> tuple[list[mx.array], Sequence[object]]:
    """A prefill, a three-row (verify-sized) step and two one-token steps: each step's
    logits, evaluated, and the cache they leave."""
    cache = make_cache()
    outs: list[mx.array] = []
    for tokens in (prompt, [3, 4, 5], [6], [7]):
        logits = model(mx.array([tokens]), cache=cache)
        mx.eval(logits)
        outs.append(logits)
    return outs, cache


def _state_arrays(cache: Sequence[object]) -> list[mx.array]:
    arrays: list[mx.array] = []
    for entry in cache:
        if isinstance(entry, ArraysCache):
            arrays.extend(a for a in entry.cache if a is not None)
        elif isinstance(entry, KVCache):
            arrays.extend(a for a in entry.state[:2] if a is not None)
    return arrays


def _assert_same_bits(a: list[mx.array], b: list[mx.array]) -> None:
    assert len(a) == len(b)
    for x, y in zip(a, b, strict=True):
        assert x.shape == y.shape
        assert bool(mx.array_equal(x, y).item())


def test_qwen3_6_moe_gives_the_same_bits_in_parts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _tiny_qwen3_6_moe()
    architecture = architecture_for_model(model)
    assert architecture is not None and architecture.submit_forward_in_parts
    prompt = list(range(10, 30))
    whole, whole_cache = _steps(model, model.make_cache, prompt)

    calls = _count_async_evals(monkeypatch)
    assert submit_forward_in_parts(model, 3) == [2, 5]
    assert isinstance(model.layers[2], SubmitPartLayer)
    parts, parts_cache = _steps(model, model.make_cache, prompt)

    assert calls[0] == 2 * 4  # two submit points, four forwards
    _assert_same_bits(parts, whole)
    _assert_same_bits(_state_arrays(parts_cache), _state_arrays(whole_cache))


def test_qwen3_6_mtp_capture_sees_every_gdn_layer_through_the_parts() -> None:
    """The Ornith MTP loop rolls its GDN layers back after a verify (mtp/gdn_rollback.py);
    the submit wrapper must not hide a GDN layer from it, nor call one twice."""
    model = _tiny_qwen3_6_moe()
    submit_forward_in_parts(model, 1)
    layers = cast(list[nn.Module], model.layers)
    gdn = install_gdn_capture(layers)
    assert len(gdn.layers) == 6
    cache = model.make_cache()
    mx.eval(model(mx.array([list(range(10, 20))]), cache=cache))
    gdn.arm()
    mx.eval(model(mx.array([[3, 4, 5]]), cache=cache))
    gdn.disarm()
    assert all(len(sink.records) == 1 for sink in gdn.sinks)
    gdn.rollback(1)


def test_qwen4_moe_gives_the_same_bits_in_parts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from exo.worker.engines.mlx.models.qwen4.tests.test_qwen4_exp import (
        _attached_tiny_model,
    )

    model = _attached_tiny_model(tmp_path, Qwen4MoeModel)
    architecture = architecture_for_model(model)
    assert architecture is not None and architecture.submit_forward_in_parts
    prompt = [int(t) for t in np.random.default_rng(4).integers(0, 240, size=40)]
    whole, whole_cache = _steps(model, model.make_cache, prompt)

    calls = _count_async_evals(monkeypatch)
    # 4 layers: after layers 1 and 2 (layer 1 is the PLE layer, whose n-gram rows are
    # read on the host while the graph is built)
    assert submit_forward_in_parts(model, 1) == [1, 2]
    assert model.layers[1].ple is not None  # attributes still reach the layer
    parts, parts_cache = _steps(model, model.make_cache, prompt)

    assert calls[0] == 2 * 4
    _assert_same_bits(parts, whole)
    _assert_same_bits(_state_arrays(parts_cache), _state_arrays(whole_cache))


def test_a_wrapped_layer_is_never_wrapped_again() -> None:
    model = _tiny_qwen3_6_moe()
    submit_forward_in_parts(model, 3)
    with pytest.raises(RuntimeError, match="already wrapped"):
        submit_forward_in_parts(model, 3)


def _run_pipeline_rank(
    rank: int,
    world_size: int,
    hostfile_path: str,
    result_queue: Any,
    every: int,
) -> None:
    os.environ["MLX_HOSTFILE"] = hostfile_path
    os.environ["MLX_RANK"] = str(rank)

    class Layer(nn.Module):
        def __init__(self, index: int) -> None:
            super().__init__()
            self.index = index

        def __call__(self, x: mx.array, *args: object, **kwargs: object) -> mx.array:
            return mx.tanh(x * 1.5 + self.index)

    class Inner(nn.Module):
        def __init__(self, layers: list[nn.Module]) -> None:
            super().__init__()
            self.layers = layers

    class Model(nn.Module):
        def __init__(self, layers: list[nn.Module]) -> None:
            super().__init__()
            self.model = Inner(layers)

        def __call__(self, x: mx.array) -> mx.array:
            for layer in self.model.layers:
                x = layer(x)
            return x

    try:
        group = mx.distributed.init(backend="ring", strict=True)
        per_stage = 6
        start = rank * per_stage
        layers: list[nn.Module] = [Layer(start + i) for i in range(per_stage)]
        layers[0] = PipelineFirstLayer(layers[0], r=rank, group=group)
        layers[-1] = PipelineLastLayer(layers[-1], r=rank, s=world_size, group=group)
        model = patch_pipeline_model(Model(layers), group)
        points = submit_forward_in_parts(model, every)
        x = mx.linspace(-1, 1, 8).reshape(1, 2, 4)
        outputs: list[list[float]] = []
        for _ in range(3):  # a few passes, as decode steps
            out = model(x)
            mx.eval(out)
            outputs.append(cast(list[float], out.reshape(-1).tolist()))
        result_queue.put((rank, True, (points, outputs)))
    except Exception as e:
        result_queue.put((rank, False, repr(e)))


@pytest.mark.parametrize(("every", "base_port"), [(2, 29540), (1, 29550)])
def test_a_two_rank_pipeline_gives_the_same_output_in_parts(
    every: int, base_port: int
) -> None:
    world_size = 2
    hosts = [f"127.0.0.1:{base_port + i}" for i in range(world_size)]
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(hosts, f)
        hostfile_path = f.name
    try:
        ctx = mp.get_context("spawn")
        result_queue: Any = ctx.Queue()
        processes: list[Any] = [
            ctx.Process(
                target=_run_pipeline_rank,
                args=(rank, world_size, hostfile_path, result_queue, every),
            )
            for rank in range(world_size)
        ]
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=30)
        results: dict[int, Any] = {}
        while not result_queue.empty():
            rank, ok, value = result_queue.get()
            assert ok, f"rank {rank}: {value}"
            results[rank] = value
        assert sorted(results) == [0, 1]

        x = mx.linspace(-1, 1, 8).reshape(1, 2, 4)
        for index in range(12):
            x = mx.tanh(x * 1.5 + index)
        expected = cast(list[float], x.reshape(-1).tolist())
        for rank in range(world_size):
            points, outputs = results[rank]
            assert points == submit_points(6, every)
            for output in outputs:
                assert output == pytest.approx(expected, abs=1e-6)
    finally:
        os.unlink(hostfile_path)
