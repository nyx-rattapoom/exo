# pyright: reportAny=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownVariableType=false
"""The trellis kernels against the NumPy reference decode (trellis_reference.py, oMLX's
own reference), for the code types and shapes of the Qwen4 oQ4h v2 checkpoint
(zviratko/Qwen4-35B-A3B-Uncensored-oQ4h-mtp):

- dense t6 matrices: [512 | 640 | 1024 | 2048, 2048] with a 2048 input rotation
  (attention q/k/v, QSA indexer, Gated DeltaNet in_proj, PLE key/value, shared expert
  gate_up), [2048, 4096] with 4096 (o_proj, out_proj) and [2048, 512] with 512 (shared
  expert down), at 1-4 rows (one decode launch), 7 and 12 (decode launches of 4) and
  40 / 300 rows (the prefill GEMM, with and without the K split);
- t4 and t5 to cover the routed experts' codes on the dense path too;
- the MoE block: 2048 hidden, 512-wide experts on t4 or t5, a t6 shared expert with
  its sigmoid gate, top-8, at decode rows (1, 3, 64) and prefill rows (65, 300);
- the MoE block's prefill row tiles of 32 against 16, bit for bit, with 256 experts.
"""

import math

import mlx.core as mx
import numpy as np
import numpy.typing as npt
import pytest

from exo.worker.engines.mlx.trellis import codes, moe
from exo.worker.engines.mlx.trellis.linear import TrellisLinear
from exo.worker.engines.mlx.trellis.tests.trellis_reference import (
    sign_bits,
    trellis_experts,
    trellis_matrix,
)

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(), reason="the kernels need a Metal GPU"
)

DENSE_SHAPES = [(512, 2048), (640, 2048), (2048, 4096), (2048, 512), (1024, 2048)]
ROWS = [1, 2, 3, 4, 7, 12, 40, 300]


def _rel(got: mx.array, want: mx.array) -> float:
    diff = got.astype(mx.float32) - want.astype(mx.float32)
    return math.sqrt(
        mx.sum(diff * diff).item() / max(mx.sum(want * want).item(), 1e-30)
    )


def _linear(
    tensors: dict[str, npt.NDArray[np.generic]], path: str = "p"
) -> TrellisLinear:
    return TrellisLinear(
        path, {f"{path}.{name}": mx.array(value) for name, value in tensors.items()}
    )


@pytest.mark.parametrize(("n", "k"), DENSE_SHAPES)
@pytest.mark.parametrize("code", ["t6", "t5", "t4"])
def test_dense_matches_the_reference_decode(code: str, n: int, k: int) -> None:
    rng = np.random.default_rng(n + k + len(code))
    tensors, dense = trellis_matrix(rng, code, n, k)
    linear = _linear(tensors)
    weight = mx.array(dense.astype(np.float32))
    for rows in ROWS:
        x = mx.random.normal((rows, k)).astype(mx.bfloat16)
        want = x.astype(mx.float32) @ weight.T
        got = linear(x)
        assert got.dtype == mx.bfloat16
        assert got.shape == (rows, n)
        assert _rel(got, want) < 0.02, (code, n, k, rows)


def test_dense_keeps_leading_axes_and_empty_inputs() -> None:
    tensors, dense = trellis_matrix(np.random.default_rng(3), "t6", 512, 2048)
    linear = _linear(tensors)
    weight = mx.array(dense.astype(np.float32))
    x = mx.random.normal((1, 3, 2048)).astype(mx.bfloat16)
    got = linear(x)
    assert got.shape == (1, 3, 512)
    assert _rel(got, x.astype(mx.float32) @ weight.T) < 0.02
    assert linear(mx.zeros((1, 0, 2048), dtype=mx.bfloat16)).shape == (1, 0, 512)


@pytest.mark.parametrize(("n", "k"), DENSE_SHAPES)
@pytest.mark.parametrize("code", ["t6", "t5", "t4"])
def test_decode_rows_are_independent_of_their_batch(code: str, n: int, k: int) -> None:
    """A row's output has the same bits whatever other rows are in its launch, so decode
    and the MTP verify steps agree (models/qwen4/row_exact.py relies on it)."""
    tensors, _ = trellis_matrix(np.random.default_rng(5), code, n, k)
    linear = _linear(tensors)
    x = mx.random.normal((4, k)).astype(mx.bfloat16)
    together = linear(x)
    for rows in (1, 2, 3):
        parts = [linear(x[i : i + rows]) for i in range(0, 4, rows)]
        assert mx.array_equal(together, mx.concatenate(parts)).item(), rows


def _moe_reference(
    x: mx.array,
    inds: mx.array,
    scores: mx.array,
    gate_up: npt.NDArray[np.float64],
    down: npt.NDArray[np.float64],
    shared_gate_up: npt.NDArray[np.float64],
    shared_down: npt.NDArray[np.float64],
    shared_gate: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    xs = np.array(x.astype(mx.float32)).astype(np.float64)
    idx = np.array(inds)
    sc = np.array(scores.astype(mx.float32)).astype(np.float64)
    inter = down.shape[-1]

    def expert(
        w_gu: npt.NDArray[np.float64],
        w_dn: npt.NDArray[np.float64],
        row: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        h = w_gu @ row
        g, u = h[:inter], h[inter:]
        return w_dn @ (g / (1.0 + np.exp(-g)) * u)

    out = np.zeros_like(xs)
    for r in range(xs.shape[0]):
        for j in range(idx.shape[1]):
            e = int(idx[r, j])
            out[r] += sc[r, j] * expert(gate_up[e], down[e], xs[r])
        gate = 1.0 / (1.0 + np.exp(-(shared_gate @ xs[r])))
        out[r] += gate * expert(shared_gate_up, shared_down, xs[r])
    return out


@pytest.mark.parametrize("code", ["t4", "t5"])
def test_moe_block_matches_the_reference_decode(code: str) -> None:
    rng = np.random.default_rng(11 if code == "t4" else 12)
    experts, hidden, inter, top_k = 16, 2048, 512, 8
    isign = sign_bits(rng, hidden)
    gu, gu_dense = trellis_experts(rng, code, experts, 2 * inter, hidden, isign)
    dn, dn_dense = trellis_experts(rng, code, experts, hidden, inter)
    sgu, sgu_dense = trellis_matrix(rng, "t6", 2 * inter, hidden, isign)
    sdn, sdn_dense = trellis_matrix(rng, "t6", hidden, inter)
    shared_gate = rng.normal(0, 0.02, (1, hidden))

    def stack(t: dict[str, npt.NDArray[np.generic]]) -> moe.Experts:
        words = mx.array(t["tq_words"])
        isg = mx.array(t["tq_isign"])
        count = int(words.shape[0])
        return moe.Experts(
            words.reshape(count, -1),
            mx.array(t["tq_rscale"]),
            mx.array(t["tq_osign"]).reshape(count, -1),
            isg.reshape(-1) if isg.ndim == 2 else isg.reshape(count, -1),
        )

    shared = moe.Shared(
        mx.array(sgu["tq_words"]).reshape(-1),
        mx.array(sgu["tq_rscale"]),
        mx.array(sgu["tq_osign"]).reshape(-1),
        mx.array(sdn["tq_words"]).reshape(-1),
        mx.array(sdn["tq_rscale"]),
        mx.array(sdn["tq_osign"]).reshape(-1),
        mx.array(sdn["tq_isign"]).reshape(-1),
        mx.array(shared_gate.astype(np.float32)).astype(mx.bfloat16),
    )
    block = moe.MoEBlock(code, "t6", hidden, inter, top_k, stack(gu), stack(dn), shared)
    gate_bf16 = np.array(
        mx.array(shared_gate.astype(np.float32)).astype(mx.bfloat16).astype(mx.float32)
    ).astype(np.float64)
    for rows in (1, 3, 64, 65, 300):
        x = (mx.random.normal((rows, hidden)) * 0.5).astype(mx.bfloat16)
        inds = mx.array(
            np.stack([rng.permutation(experts)[:top_k] for _ in range(rows)]).astype(
                np.uint32
            )
        )
        raw = mx.random.uniform(shape=(rows, top_k)) + 0.1
        scores = (raw / raw.sum(axis=-1, keepdims=True)).astype(mx.bfloat16)
        want = _moe_reference(
            x, inds, scores, gu_dense, dn_dense, sgu_dense, sdn_dense, gate_bf16
        )
        got = block(x, inds, scores)
        assert got.dtype == mx.bfloat16
        assert got.shape == (rows, hidden)
        assert _rel(got, mx.array(want.astype(np.float32))) < 0.03, (code, rows)
        residual = (mx.random.normal((rows, hidden)) * 0.1).astype(mx.bfloat16)
        with_residual = block(x, inds, scores, residual)
        assert (
            _rel(
                with_residual,
                residual.astype(mx.float32) + mx.array(want.astype(np.float32)),
            )
            < 0.03
        ), (code, rows)


@pytest.mark.parametrize("code", ["t4", "t5"])
def test_moe_wide_tiles_give_the_same_bits(
    code: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Row tiles of 32 against 16 in the production shapes, on both sides of the
    1,536-row threshold, on a full chunk and on short last chunks. Half of the rows pick
    from 12 experts, so tiles are full, partly filled and missing."""
    rng = np.random.default_rng(21 if code == "t4" else 22)
    experts, hidden, inter, top_k = 256, 2048, 512, 8

    def words(count: int, n: int, k: int, name: str) -> mx.array:
        size = (count, n * k // 256 * codes.SPEC[name].words)
        return mx.array(rng.integers(0, 2**32, size, dtype=np.uint32))

    def signs(*shape: int) -> mx.array:
        return mx.array(rng.integers(0, 2**32, shape, dtype=np.uint32))

    def scales(*shape: int) -> mx.array:
        return mx.array(rng.uniform(2e-4, 6e-4, shape).astype(np.float32))

    isign = signs(hidden // 32)
    block = moe.MoEBlock(
        code,
        "t6",
        hidden,
        inter,
        top_k,
        moe.Experts(
            words(experts, 2 * inter, hidden, code),
            scales(experts, 2 * inter),
            signs(experts, 2 * inter // 32),
            isign,
        ),
        moe.Experts(
            words(experts, hidden, inter, code),
            scales(experts, hidden),
            signs(experts, hidden // 32),
            signs(experts, inter // 32),
        ),
        moe.Shared(
            words(1, 2 * inter, hidden, "t6").reshape(-1),
            scales(2 * inter),
            signs(2 * inter // 32),
            words(1, hidden, inter, "t6").reshape(-1),
            scales(hidden),
            signs(hidden // 32),
            signs(inter // 32),
            mx.array(rng.normal(0, 0.02, (1, hidden)).astype(np.float32)),
        ),
    )
    used: list[int] = []

    def run(tile: int, x: mx.array, inds: mx.array, scores: mx.array) -> mx.array:
        def fixed(rows: int, top_k: int, n_experts: int, wide_tiles: bool) -> int:
            used.append(tile)
            return tile

        with monkeypatch.context() as patch:
            patch.setattr(moe, "gemm_rows", fixed)
            y = block(x, inds, scores)
            mx.eval(y)
        return y.view(mx.uint16)

    for rows in (65, 257, 1535, 1536, 2048):
        x = mx.array(rng.normal(0, 0.5, (rows, hidden)).astype(np.float32))
        x = x.astype(mx.bfloat16)
        pools = [12 if row % 2 else experts for row in range(rows)]
        inds = mx.array(
            np.stack([rng.permutation(pool)[:top_k] for pool in pools]).astype(
                np.uint32
            )
        )
        raw = mx.array(rng.uniform(0.1, 1.1, (rows, top_k)).astype(np.float32))
        scores = (raw / raw.sum(axis=-1, keepdims=True)).astype(mx.bfloat16)
        used.clear()
        narrow = run(16, x, inds, scores)
        wide = run(32, x, inds, scores)
        assert used == [16, 32]
        values = wide.view(mx.bfloat16)
        assert mx.all(mx.isfinite(values)).item(), (code, rows)
        assert mx.mean(mx.not_equal(values, 0)).item() > 0.99, (code, rows)
        assert mx.array_equal(wide, narrow).item(), (code, rows)
