"""Inkling 2's loop-aware pipeline split (inkling/pipeline.py), single process: stage 0
(layers 0-17: prelude and the three loop passes) then stage 1 (layers 18-23), with the
[hidden, block states] bundle handed over directly instead of over mx.distributed. The
logits must equal the unsplit model's bit for bit over a chunked prefill past the
sliding-window wrap and several decode steps. A tiny random config with the released
config's layer structure (24 layers, loop core 6-18, blocks of 6, globals 5/11/17/23).

Runs on the CPU by default (EXO_INKLING2_PARITY_DEVICE=gpu for the GPU): it is safe to run
next to a serving exo, which owns the GPU."""

import os
from collections.abc import Iterator
from typing import Any, cast

import mlx.core as mx
import pytest
from mlx.utils import tree_flatten

from exo.worker.engines.mlx.models.inkling.inkling2.config import ModelArgs
from exo.worker.engines.mlx.models.inkling.inkling2.model import Model
from exo.worker.engines.mlx.models.inkling.pipeline import (
    LoopStage,
    PipelinedTextModel,
    make_stage,
)

_GLOBAL_LAYERS = (5, 11, 17, 23)


def _tiny_args(dtype_window: int = 16) -> ModelArgs:
    text: dict[str, Any] = {
        "model_type": "inkling2_loop_text",
        "hidden_size": 64,
        "num_hidden_layers": 24,
        "vocab_size": 128,
        "unpadded_vocab_size": 120,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "swa_num_attention_heads": 4,
        "swa_num_key_value_heads": 2,
        "swa_head_dim": 16,
        "sliding_window_size": dtype_window,
        "local_layer_ids": [i for i in range(24) if i not in _GLOBAL_LAYERS],
        "d_rel": 4,
        "rel_extent": dtype_window,
        "log_scaling_n_floor": 32,
        "log_scaling_alpha": 0.1,
        "rms_norm_eps": 1e-6,
        "qk_l2_clip_threshold": 22.627416997969522,
        "rel_l2_clip_threshold": 8.0,
        "sconv_kernel_size": 4,
        "n_layers_per_attn_res_block": 6,
        "n_routed_experts": 8,
        "num_experts_per_tok": 2,
        "intermediate_size": 32,
        "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0,
        "route_scale": 8.0,
        "final_logit_softcapping": 30.0,
        "loop_config": {
            "core_start": 6,
            "core_end": 18,
            "num_passes": 3,
            "gate_rank": 8,
            "is_varloop": False,
        },
    }
    return ModelArgs.from_dict({"model_type": "inkling2_loop", "text_config": text})


@pytest.fixture(autouse=True)
def _device() -> Iterator[None]:
    previous = mx.default_device()
    gpu = os.environ.get("EXO_INKLING2_PARITY_DEVICE", "cpu") == "gpu"
    mx.set_default_device(mx.gpu if gpu else mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(previous)


def _models(dtype: mx.Dtype) -> tuple[Model, Model, Model]:
    mx.random.seed(0)
    args = _tiny_args()
    reference = Model(args)
    # Perturbed so that zero-initialised queries and gates matter too.
    weights = [
        (name, (w + mx.random.normal(w.shape) * 0.05).astype(dtype))
        for name, w in tree_flatten(reference.parameters())
        if isinstance(w, mx.array)
    ]
    reference.load_weights(weights)
    stage0, stage1 = Model(args), Model(args)
    stage0.load_weights(weights)
    stage1.load_weights(weights)
    make_stage(stage0, LoopStage(group=None, start=0, end=18, rank=0, size=2))
    make_stage(stage1, LoopStage(group=None, start=18, end=24, rank=1, size=2))
    mx.eval(reference.parameters(), stage0.parameters(), stage1.parameters())
    return reference, stage0, stage1


def _text(model: Model) -> PipelinedTextModel:
    return cast(PipelinedTextModel, model.model.language_model)  # pyright: ignore[reportAny]


def _logits(model: Model, hidden: mx.array) -> mx.array:
    """Model.__call__ after the text model."""
    text = model.args.text  # pyright: ignore[reportAny]
    logits = cast(mx.array, model.lm_head(hidden)).astype(mx.float32)  # pyright: ignore[reportAny]
    softcap = cast(float, text.final_logit_softcapping)  # pyright: ignore[reportAny]
    logits = mx.tanh(logits / softcap) * softcap
    return logits[..., : cast(int, text.unpadded_vocab_size)]  # pyright: ignore[reportAny]


def _split_forward(
    stage0: Model, stage1: Model, tokens: mx.array, cache0: list[Any], cache1: list[Any]
) -> mx.array:
    text0, text1 = _text(stage0), _text(stage1)
    hidden = cast(mx.array, text0.embed(tokens))
    dtype = hidden.dtype
    mask0 = cast(mx.array | None, cache0[0][1].make_mask(hidden.shape[1]))  # pyright: ignore[reportAny]
    hidden0, blocks0 = text0._run_owned(hidden, None, cache0, mask0)  # pyright: ignore[reportPrivateUsage]
    # What crosses the cut: [hidden, 3 block states] in float32.
    states = mx.concatenate([hidden0.astype(mx.float32)[None], blocks0])
    assert states.shape[0] == 4, states.shape
    mask1 = cast(mx.array | None, cache1[0][1].make_mask(hidden.shape[1]))  # pyright: ignore[reportAny]
    hidden1, blocks1 = text1._run_owned(  # pyright: ignore[reportPrivateUsage]
        states[0].astype(dtype), states[1:], cache1, mask1
    )
    return _logits(stage1, text1.finish(hidden1, blocks1))


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_split_18_6_matches_unsplit_model(dtype: mx.Dtype) -> None:
    if dtype == mx.bfloat16 and mx.default_device() == mx.cpu:
        pytest.skip(
            "MLX's CPU gather_mm is float32 only: EXO_INKLING2_PARITY_DEVICE=gpu"
        )
    reference, stage0, stage1 = _models(dtype)
    cache = reference.make_cache()
    cache0, cache1 = stage0.make_cache(), stage1.make_cache()
    assert (len(cache), len(cache0), len(cache1)) == (48, 42, 6)
    assert len(stage0.layers) == 18 and len(stage1.layers) == 6

    mx.random.seed(1)
    prompt = mx.random.randint(0, 120, (1, 63))
    # Prefill chunks of 40 and 23 tokens (past the 16-token sliding window within a chunk
    # and across chunks), then 10 greedy decode steps.
    tokens = prompt[:, :40]
    for step in range(12):
        expected = reference(tokens, cache=cache)
        actual = _split_forward(stage0, stage1, tokens, cache0, cache1)
        mx.eval(expected, actual)
        assert expected.shape == actual.shape
        assert not mx.isnan(expected).any().item()
        assert mx.array_equal(expected, actual).item(), (
            f"step {step}: max |diff| {mx.abs(expected - actual).max().item()}"
        )
        tokens = (
            prompt[:, 40:] if step == 0 else mx.argmax(expected[:, -1:, :], axis=-1)
        )

    # The split caches hold exactly the unsplit model's visits, in its order.
    for offset, entries in ((0, cache0), (42, cache1)):
        for j, entry in enumerate(entries):
            ref_kv, kv = cache[offset + j][0], entry[0]
            assert type(ref_kv) is type(kv)
            assert ref_kv.offset == kv.offset
            assert mx.array_equal(ref_kv.state[0], kv.state[0]).item(), (offset, j)


@pytest.mark.parametrize("cut", [7, 12, 17])
def test_cut_inside_the_loop_is_refused(cut: int) -> None:
    model = Model(_tiny_args())
    with pytest.raises(ValueError, match="loop"):
        make_stage(model, LoopStage(group=None, start=0, end=cut, rank=0, size=2))
