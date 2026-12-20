# pyright: reportPrivateUsage=false, reportUnusedFunction=false, reportUnknownMemberType=false
"""How the Qwen4 ``DraftGate`` learns its step costs (``generator/mtp_speculative.py``),
on the gate alone with made-up step times:
- an outlier first sample (a KV-cache growth step) does not stop a row count being chosen;
- a drafting row count that has not run for ``REPROBE_STEPS`` decisions runs once;
- steady samples converge to the same cost as before.
"""

from collections.abc import Generator

import pytest

from exo.worker.engines.mlx.generator import mtp_speculative
from exo.worker.engines.mlx.generator.mtp_speculative import DraftGate

BAND = mtp_speculative.context_band(32_000)
# The 32k run's real loop times by rows (ms), and its chain call
TRUE_MS = {1: 47.8, 2: 56.6, 3: 68.0}
CHAIN_MS = 5.5
GROWTH_MS = 27.0  # what a KV-cache growth step added to the first 3-row step


@pytest.fixture(autouse=True)
def _adaptive(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    monkeypatch.setattr(mtp_speculative, "_ADAPTIVE", True)
    yield


def _step(gate: DraftGate, p1: float, chainable: bool = True) -> int:
    """The rows of the step the gate decides on for drafts of probability p1."""
    send, chain = gate.first(BAND, p1, chainable)
    if not send:
        return 1
    if not chain:
        return 2
    gate.record_chain(CHAIN_MS)
    return 3 if gate.second(BAND, p1, p1) else 2


def _two_rows_measured() -> DraftGate:
    """A gate that has timed 1- and 2-row steps in the band, but no 3-row step yet."""
    gate = DraftGate()
    for _ in range(40):
        gate.record(BAND, 1, TRUE_MS[1], (0.0, 0.0), 0)
        gate.record(BAND, 2, TRUE_MS[2], (0.95, 0.0), 1)
    return gate


def test_a_growth_sized_first_sample_does_not_lock_out_three_rows() -> None:
    gate = _two_rows_measured()
    rows_run: list[int] = []
    for _ in range(300):
        rows = _step(gate, 0.95)
        grown = rows == 3 and 3 not in rows_run
        ms = TRUE_MS[rows] + (GROWTH_MS if grown else 0.0)
        gate.record(BAND, rows, ms, (0.95, 0.95), rows - 1)
        rows_run.append(rows)
    assert rows_run[0] == 3  # the guess chose it, and the growth step landed on it
    # it keeps being chosen after the outlier, and learns the real cost
    assert rows_run[1:5] == [3, 3, 3, 3]
    assert rows_run.count(3) >= 0.95 * len(rows_run)
    assert gate.cost[(BAND, 3)] == pytest.approx(TRUE_MS[3], abs=0.5)


def test_an_outlier_moves_a_measured_cost_by_at_most_half_its_share() -> None:
    gate = _two_rows_measured()
    before = gate.cost[(BAND, 2)]
    gate.record(BAND, 2, 3 * before, (0.95, 0.0), 1)
    assert gate.cost[(BAND, 2)] == pytest.approx(
        before + DraftGate.ALPHA * (DraftGate.CLAMP - 1) * before
    )


def test_a_stale_three_row_slot_is_re_probed() -> None:
    gate = _two_rows_measured()
    gate.cost[(BAND, 3)] = 200.0  # inflated by some stall: never chosen on its own
    probes: list[int] = []
    for decision in range(1, 3 * DraftGate.REPROBE_STEPS + 10):
        rows = _step(gate, 0.95)
        if rows == 3:
            probes.append(decision)
        gate.record(BAND, rows, TRUE_MS[rows], (0.95, 0.95), rows - 1)
    period = DraftGate.REPROBE_STEPS + 1
    assert probes == [period, 2 * period, 3 * period]
    assert gate.cost[(BAND, 3)] < 200.0  # each probe brought it down


def test_a_stale_two_row_slot_is_re_probed_when_one_draft_at_most_is_sent() -> None:
    gate = _two_rows_measured()
    rows_run = [
        _step(gate, 0.01, chainable=False) for _ in range(DraftGate.REPROBE_STEPS)
    ]
    assert rows_run == [1] * DraftGate.REPROBE_STEPS  # unlikely drafts aren't sent
    assert _step(gate, 0.01, chainable=False) == 2  # until the 2-row slot is stale
    assert _step(gate, 0.01, chainable=False) == 1


def test_only_the_row_count_that_is_not_running_is_probed() -> None:
    gate = _two_rows_measured()
    rows_run: list[int] = []
    for _ in range(4 * DraftGate.REPROBE_STEPS):
        rows = _step(gate, 0.95)
        gate.record(BAND, rows, TRUE_MS[rows], (0.95, 0.95), rows - 1)
        rows_run.append(rows)
    # 3 rows wins and runs every step but one in REPROBE_STEPS + 1, a 2-row probe
    period = DraftGate.REPROBE_STEPS + 1
    assert [i + 1 for i, rows in enumerate(rows_run) if rows != 3] == [
        period,
        2 * period,
        3 * period,
    ]


def test_static_gates_never_re_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mtp_speculative, "_ADAPTIVE", False)
    gate = DraftGate()
    for _ in range(3 * DraftGate.REPROBE_STEPS):
        assert gate.first(BAND, 0.5) == (False, False)
    assert not gate.decisions


@pytest.mark.parametrize("rows", [1, 2, 3])
def test_steady_samples_converge_to_the_sample(rows: int) -> None:
    """The same value the raw first sample gave (exactly) before: now from the guess."""
    gate = DraftGate()
    for _ in range(150):
        gate.record(BAND, rows, 61.3, (0.95, 0.95), rows - 1)
    assert gate.cost[(BAND, rows)] == pytest.approx(61.3, rel=1e-3)
