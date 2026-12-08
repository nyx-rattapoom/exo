# pyright: reportAny=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownLambdaType=false, reportPrivateUsage=false
"""The fused MoE router (moe_router.py, patches/fused_moe_router.py): the same experts,
in the same order, with the same score bits as the composed ops it replaces, for both
call sites (mlx-lm's Qwen3-Next block, used by Qwen3.6 / Ornith and its MTP head, and
Qwen4's float32 router), with ties and NaN; and the same model outputs end to end."""

from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_map
from mlx_lm.models.cache import ArraysCache, KVCache
from mlx_lm.models.qwen3_5 import ModelArgs as Qwen3_5MoeModelArgs
from mlx_lm.models.qwen3_5 import TextModelArgs as Qwen3_5TextModelArgs
from mlx_lm.models.qwen3_5_moe import Model as Qwen3_5MoeModel
from mlx_lm.models.qwen3_next import Qwen3NextSparseMoeBlock

from exo.worker.engines.mlx import moe_router
from exo.worker.engines.mlx.models.qwen3.qwen4_exp import (
    Qwen4MoeModel,
    SparseMoeBlock,
    TextArgs,
)
from exo.worker.engines.mlx.moe_router import (
    TopKOrder,
    composed_top_k,
    fused_router_from_env,
    fused_top_k,
    route_top_k,
)
from exo.worker.engines.mlx.patches.fused_moe_router import (
    apply_fused_moe_router_patch,
    remove_fused_moe_router_patch,
)

# Both production models: 256 experts, 8 routed
EXPERTS = 256
TOP_K = 8


def _same_bits(a: mx.array, b: mx.array) -> bool:
    # NaN scores (a NaN probability, or 0 / 0 from a row of zeros) count as equal
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and bool(mx.array_equal(a, b, equal_nan=True).item())
    )


def _check(
    probs: mx.array,
    top_k: int,
    order: TopKOrder,
    normalize: bool,
    scores_dtype: mx.Dtype,
) -> None:
    fused = fused_top_k(
        probs, top_k, order=order, normalize=normalize, scores_dtype=scores_dtype
    )
    assert fused is not None
    want = composed_top_k(
        probs, top_k, order=order, normalize=normalize, scores_dtype=scores_dtype
    )
    mx.eval(fused, want)
    # The same experts in the same order, and the same score bits
    assert _same_bits(fused[0], want[0]), (fused[0].tolist(), want[0].tolist())
    assert _same_bits(fused[1], want[1]), (fused[1].tolist(), want[1].tolist())


# (order, the probabilities' dtype, the scores' dtype): mlx-lm's block routes over its
# own-dtype softmax, Qwen4 over float32 probabilities cast to the model's bfloat16
CALL_SITES: list[tuple[TopKOrder, mx.Dtype, mx.Dtype]] = [
    ("ascending", mx.bfloat16, mx.bfloat16),
    ("ascending", mx.float16, mx.float16),
    ("ascending", mx.float32, mx.float32),
    ("descending", mx.float32, mx.bfloat16),
    ("descending", mx.float32, mx.float32),
    ("descending", mx.bfloat16, mx.bfloat16),
]


@pytest.mark.parametrize(("order", "dtype", "scores_dtype"), CALL_SITES)
@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("rows", [1, 3, 8])
def test_random_rows_match_the_composed_ops(
    order: TopKOrder,
    dtype: mx.Dtype,
    scores_dtype: mx.Dtype,
    normalize: bool,
    rows: int,
) -> None:
    mx.random.seed(rows * 7 + int(normalize))
    for scale in (0.5, 2.0, 8.0):
        logits = mx.random.normal((rows, EXPERTS)) * scale
        probs = mx.softmax(logits.astype(dtype), axis=-1, precise=True)
        _check(probs, TOP_K, order, normalize, scores_dtype)


@pytest.mark.parametrize(("order", "dtype", "scores_dtype"), CALL_SITES)
@pytest.mark.parametrize(
    ("experts", "top_k"), [(32, 1), (32, 32), (64, 2), (128, 4), (512, 10), (1024, 8)]
)
def test_other_widths_match_the_composed_ops(
    order: TopKOrder,
    dtype: mx.Dtype,
    scores_dtype: mx.Dtype,
    experts: int,
    top_k: int,
) -> None:
    mx.random.seed(experts + top_k)
    logits = mx.random.normal((2, 1, experts)) * 3
    probs = mx.softmax(logits.astype(dtype), axis=-1, precise=True)
    _check(probs, top_k, order, True, scores_dtype)


@pytest.mark.parametrize(("order", "dtype", "scores_dtype"), CALL_SITES)
def test_ties_take_the_same_experts_as_the_stable_sort(
    order: TopKOrder, dtype: mx.Dtype, scores_dtype: mx.Dtype
) -> None:
    """Equal probabilities straddling the k-th place: argpartition (MLX's stable sort)
    takes the higher indices for "ascending" and the lower ones for "descending"."""
    rng = np.random.default_rng(1)
    rows: list[np.ndarray] = []
    for levels in (2, 3, 5, 16):
        rows.append(rng.integers(0, levels, size=EXPERTS).astype(np.float32))
    rows.append(np.zeros(EXPERTS, dtype=np.float32))  # all equal
    probs = mx.array(np.stack(rows)) / EXPERTS
    _check(probs.astype(dtype), TOP_K, order, True, scores_dtype)


@pytest.mark.parametrize(("order", "dtype", "scores_dtype"), CALL_SITES)
def test_nan_ranks_as_in_the_sort(
    order: TopKOrder, dtype: mx.Dtype, scores_dtype: mx.Dtype
) -> None:
    """NaN sorts above every number: first for "ascending", never for "descending"."""
    values = np.linspace(0.001, 0.01, EXPERTS, dtype=np.float32)
    values[[3, 100, 200]] = np.nan
    probs = mx.array(values[None]).astype(dtype)
    _check(probs, TOP_K, order, False, scores_dtype)


def test_inputs_the_kernel_doesnt_take() -> None:
    probs = mx.softmax(mx.random.normal((9, EXPERTS)), axis=-1)
    assert (
        fused_top_k(
            probs, TOP_K, order="ascending", normalize=True, scores_dtype=mx.float32
        )
        is None
    )  # a prefill chunk: more than MAX_ROWS rows
    odd = mx.softmax(mx.random.normal((1, 48)), axis=-1)
    assert (
        fused_top_k(odd, 2, order="ascending", normalize=True, scores_dtype=mx.float32)
        is None
    )
    ints = mx.zeros((1, EXPERTS), dtype=mx.int32)
    assert (
        fused_top_k(ints, 2, order="ascending", normalize=True, scores_dtype=mx.float32)
        is None
    )


def test_route_top_k_falls_back_and_switches_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probs = mx.softmax(mx.random.normal((12, EXPERTS)), axis=-1)
    a = route_top_k(
        probs, TOP_K, order="descending", normalize=True, scores_dtype=mx.bfloat16
    )
    b = composed_top_k(
        probs, TOP_K, order="descending", normalize=True, scores_dtype=mx.bfloat16
    )
    assert _same_bits(a[0], b[0]) and _same_bits(a[1], b[1])
    calls: list[int] = []
    real = moe_router.fused_top_k

    def counting(*args: object, **kwargs: object) -> tuple[mx.array, mx.array] | None:
        calls.append(1)
        return real(*args, **kwargs)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(moe_router, "fused_top_k", counting)
    route_top_k(
        probs[:1], TOP_K, order="descending", normalize=True, scores_dtype=mx.bfloat16
    )
    assert calls == [1]
    monkeypatch.setattr(moe_router, "ENABLED", False)
    route_top_k(
        probs[:1], TOP_K, order="descending", normalize=True, scores_dtype=mx.bfloat16
    )
    assert calls == [1]


def test_fused_router_from_env() -> None:
    assert fused_router_from_env(None)
    assert fused_router_from_env("")
    assert fused_router_from_env("1")
    for off in ("0", "false", "No", " off "):
        assert not fused_router_from_env(off)


@pytest.fixture
def no_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any launch of the fused kernel."""

    def refuse() -> object:
        raise AssertionError("the fused kernel ran")

    monkeypatch.setattr(moe_router, "_router_kernel", refuse)


@pytest.mark.parametrize("rows", [1, 3])
def test_a_cpu_stream_runs_the_composed_ops(rows: int, no_kernel: None) -> None:
    """A forward on a CPU stream (Metal present) keeps the composed ops: MLX's CPU
    partition (nth_element) may order the experts differently from the GPU's stable
    sort, and the kernel would run on the GPU."""
    mx.random.seed(11 + rows)
    probs = mx.softmax(mx.random.normal((rows, EXPERTS)), axis=-1)
    with mx.stream(mx.Device(mx.cpu)):
        assert not moe_router.fused_top_k_eligible(EXPERTS, TOP_K, rows)
        assert (
            fused_top_k(
                probs,
                TOP_K,
                order="descending",
                normalize=True,
                scores_dtype=mx.float32,
            )
            is None
        )
        got = route_top_k(
            probs, TOP_K, order="descending", normalize=True, scores_dtype=mx.float32
        )
        want = composed_top_k(
            probs, TOP_K, order="descending", normalize=True, scores_dtype=mx.float32
        )
        mx.eval(got, want)
    assert _same_bits(got[0], want[0]) and _same_bits(got[1], want[1])


def test_the_kernel_runs_on_the_current_gpu_stream() -> None:
    """Under another GPU stream the kernel launches there and keeps the bits."""
    mx.random.seed(12)
    probs = mx.softmax(mx.random.normal((3, EXPERTS)), axis=-1)
    with mx.stream(mx.new_stream(mx.Device(mx.gpu))):
        _check(probs, TOP_K, "descending", True, mx.bfloat16)


def test_a_rank_one_vector_runs_the_composed_ops() -> None:
    """MLX sums a rank-one selection with its all-reduce (groups of values, then the
    partial sums), not one after another as the kernel does. The kernel's order gives
    another float32 denominator for this vector (the largest probability just under one,
    then seven equal tiny ones), so a rank-one input keeps the composed ops; the same
    values as a [1, experts] row go through the kernel and keep the bits."""
    values = np.zeros(EXPERTS, dtype=np.float32)
    values[0] = np.float32(1 - 2.0**-23)
    values[1:TOP_K] = np.float32(2.0**-26)
    vector = mx.array(values)
    assert (
        fused_top_k(
            vector, TOP_K, order="descending", normalize=True, scores_dtype=mx.float32
        )
        is None
    )
    got = route_top_k(
        vector, TOP_K, order="descending", normalize=True, scores_dtype=mx.float32
    )
    want = composed_top_k(
        vector, TOP_K, order="descending", normalize=True, scores_dtype=mx.float32
    )
    mx.eval(got, want)
    assert _same_bits(got[0], want[0]) and _same_bits(got[1], want[1])
    _check(vector[None], TOP_K, "descending", True, mx.float32)


# ----------------------------------------------------------------- the MoE blocks


@pytest.fixture
def fused_router_patch() -> Iterator[None]:
    apply_fused_moe_router_patch()
    try:
        yield
    finally:
        remove_fused_moe_router_patch()


def _randomize(module: nn.Module, dtype: mx.Dtype) -> None:
    module.update(
        tree_map(
            lambda p: (mx.random.normal(p.shape) * 0.2).astype(dtype)
            if mx.issubdtype(p.dtype, mx.floating)
            else p,
            module.parameters(),
        )
    )
    mx.eval(module.parameters())


def _block_outputs(block: nn.Module, inputs: Sequence[mx.array]) -> list[mx.array]:
    outputs = [block(x) for x in inputs]
    mx.eval(*outputs)
    return outputs


def _inputs(width: int, dtype: mx.Dtype) -> list[mx.array]:
    # decode, a verify step, a batch of decode rows and a prefill chunk (composed)
    shapes = [(1, 1, width), (1, 3, width), (4, 1, width), (1, 24, width)]
    return [(mx.random.normal(s) * 2).astype(dtype) for s in shapes]


def _qwen3_next_block(dtype: mx.Dtype = mx.bfloat16) -> Qwen3NextSparseMoeBlock:
    args = Qwen3_5TextModelArgs.from_dict(
        {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": 64,
            "num_experts": EXPERTS,
            "num_experts_per_tok": TOP_K,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
        }
    )
    block = Qwen3NextSparseMoeBlock(args)
    _randomize(block, dtype)
    return block


def _qwen4_block(dtype: mx.Dtype = mx.bfloat16) -> SparseMoeBlock:
    args = TextArgs.from_dict(
        {
            "hidden_size": 64,
            "num_experts": EXPERTS,
            "num_experts_per_tok": TOP_K,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
        }
    )
    block = SparseMoeBlock(args)
    _randomize(block, dtype)
    return block


def test_qwen3_next_block_gives_the_same_bits(
    monkeypatch: pytest.MonkeyPatch, fused_router_patch: None
) -> None:
    mx.random.seed(3)
    block = _qwen3_next_block()
    inputs = _inputs(64, mx.bfloat16)
    fused = _block_outputs(block, inputs)
    monkeypatch.setattr(moe_router, "ENABLED", False)
    composed = _block_outputs(block, inputs)
    for a, b in zip(fused, composed, strict=True):
        assert _same_bits(a, b)


def test_qwen4_block_gives_the_same_bits(monkeypatch: pytest.MonkeyPatch) -> None:
    mx.random.seed(4)
    block = _qwen4_block()
    inputs = _inputs(64, mx.bfloat16)
    fused = _block_outputs(block, inputs)
    monkeypatch.setattr(moe_router, "ENABLED", False)
    composed = _block_outputs(block, inputs)
    for a, b in zip(fused, composed, strict=True):
        assert _same_bits(a, b)


def test_blocks_on_a_cpu_stream_run_the_composed_ops(
    monkeypatch: pytest.MonkeyPatch, fused_router_patch: None
) -> None:
    """Both call sites, 256 experts, a forward on a CPU stream: the fused kernel never
    runs and the outputs are the composed ops' on that stream (float32: MLX's CPU
    gather_mm takes nothing else)."""
    mx.random.seed(5)
    blocks: list[nn.Module] = [_qwen3_next_block(mx.float32), _qwen4_block(mx.float32)]
    inputs = _inputs(64, mx.float32)[:2]
    with mx.stream(mx.Device(mx.cpu)):
        monkeypatch.setattr(moe_router, "ENABLED", False)
        want = [_block_outputs(block, inputs) for block in blocks]
        monkeypatch.setattr(moe_router, "ENABLED", True)

        def refuse() -> object:
            raise AssertionError("the fused kernel ran")

        monkeypatch.setattr(moe_router, "_router_kernel", refuse)
        got = [_block_outputs(block, inputs) for block in blocks]
    for got_block, want_block in zip(got, want, strict=True):
        for a, b in zip(got_block, want_block, strict=True):
            assert _same_bits(a, b)


# ----------------------------------------------------------------- whole models


def _steps(
    model: nn.Module, make_cache: Callable[[], Sequence[object]], prompt: list[int]
) -> list[mx.array]:
    """A prefill, a three-row (verify-sized) step and two one-token steps: each step's
    logits and the cache state they leave."""
    cache = make_cache()
    outs: list[mx.array] = []
    for tokens in (prompt, [3, 4, 5], [6], [7]):
        logits = model(mx.array([tokens]), cache=cache)
        mx.eval(logits)
        outs.append(logits)
    for entry in cache:
        if isinstance(entry, ArraysCache):
            outs.extend(a for a in entry.cache if a is not None)
        elif isinstance(entry, KVCache):
            outs.extend(a for a in entry.state[:2] if a is not None)
    return outs


def _assert_same(a: list[mx.array], b: list[mx.array]) -> None:
    assert len(a) == len(b)
    for x, y in zip(a, b, strict=True):
        assert _same_bits(x, y)


def test_qwen3_6_moe_model_gives_the_same_bits(
    monkeypatch: pytest.MonkeyPatch, fused_router_patch: None
) -> None:
    mx.random.seed(0)
    model = Qwen3_5MoeModel(
        Qwen3_5MoeModelArgs.from_dict(
            {
                "model_type": "qwen3_5_moe",
                "text_config": {
                    "model_type": "qwen3_5_moe_text",
                    "hidden_size": 64,
                    "intermediate_size": 128,
                    "num_hidden_layers": 4,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 16,
                    "vocab_size": 128,
                    "linear_num_value_heads": 4,
                    "linear_num_key_heads": 2,
                    "linear_key_head_dim": 128,
                    "linear_value_head_dim": 128,
                    "linear_conv_kernel_dim": 4,
                    "full_attention_interval": 4,
                    "num_experts": EXPERTS,
                    "num_experts_per_tok": TOP_K,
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
    _randomize(model, mx.bfloat16)
    prompt = list(range(10, 30))
    fused = _steps(model, model.make_cache, prompt)
    monkeypatch.setattr(moe_router, "ENABLED", False)
    composed = _steps(model, model.make_cache, prompt)
    _assert_same(fused, composed)


def test_qwen4_moe_model_gives_the_same_bits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from exo.worker.engines.mlx.models.qwen3.tests.test_qwen4_exp import (
        TINY,
        _attached_tiny_model,
    )

    config = {**TINY, "num_experts": EXPERTS, "num_experts_per_tok": TOP_K}
    model = _attached_tiny_model(tmp_path, Qwen4MoeModel, config)
    model.set_dtype(mx.bfloat16)
    prompt = [int(t) for t in np.random.default_rng(4).integers(0, 240, size=40)]
    fused = _steps(model, model.make_cache, prompt)
    monkeypatch.setattr(moe_router, "ENABLED", False)
    composed = _steps(model, model.make_cache, prompt)
    _assert_same(fused, composed)
