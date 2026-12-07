"""Whether a round of the Qwen3.5/3.6 (Ornith) MTP loop drafts, on the drafting rank.

A K=1 round that verifies a draft costs more than a plain one-token step (2-node M4
pipeline at 32k: ~51.5 ms vs ~34 ms), so a rejected draft wastes the difference. Two
rules decide, and neither changes what is emitted (every token is still the trunk's
sample), only how many rows a round verifies and whether the head runs:

- the gate: the fork's Qwen4 ``DraftGate`` (``generator/mtp_speculative.py``). With the
  head's probability p1 of its draft and the acceptance a(p1) learned per bin of p1, the
  round sends the draft when (1 + a(p1)) / cost(2-row round) beats 1 / cost(1-row round),
  both timed per context band on this machine. A round it skips is a plain step: one row,
  no GDN capture, no trim, no rollback. The head has already run for it.
- the park (oMLX ``patches/mlx_lm_mtp/batch_policy.py``): when drafting as a whole loses
  to plain decode - the head's cost included - for 16 decisions in a row, or by more than
  10 % for 4 in a row, the loop stops running the head for a cooldown of rounds (128,
  doubling up to 4096 each time it parks again; back to 128 once drafting holds up for 32
  decisions). The head catches up on the skipped positions in one batched call afterwards.
  Each request starts unparked, with the first cooldown.

``EXO_MTP_ORNITH_GATE`` picks the rules: ``park`` (default: both), ``gate`` (the gate
alone) or ``off`` (a draft every round, as before). They apply to K=1 (the cards' draft
count); with K > 1 every round drafts K, as before. ``EXO_MTP_GATES=static`` switches
the gate to the fixed ``EXO_MTP_MIN_P1`` threshold as it does for Qwen4.
"""

from __future__ import annotations

import os
from typing import Literal, final

from exo.worker.engines.mlx.generator.mtp_speculative import DraftGate

GateMode = Literal["off", "gate", "park"]
_MODES: tuple[GateMode, ...] = ("off", "gate", "park")


def gate_mode() -> GateMode:
    """``EXO_MTP_ORNITH_GATE``, read live so a test can set it."""
    value = os.environ.get("EXO_MTP_ORNITH_GATE", "park").strip().lower() or "park"
    if value not in _MODES:
        raise ValueError(f"EXO_MTP_ORNITH_GATE must be one of {_MODES}, got {value!r}")
    return value


@final
class DraftPark:
    """oMLX's park/cooldown rule over a stream of decisions.

    Each decision is the ratio of drafting's expected tokens per ms (head included) to
    plain decode's, smoothed over recent rounds. A ratio within ``WIN_MARGIN`` of plain
    or below it is a losing decision; below ``CLEAR_LOSS`` a clear one. ``LOSING_STREAK``
    losing or ``CLEAR_STREAK`` clear ones in a row park the loop for ``cooldown`` rounds,
    and the next park lasts twice as long (up to ``MAX_COOLDOWN``). ``HELD_UP`` decisions
    without a park reset the backoff."""

    WIN_MARGIN = 1.03
    CLEAR_LOSS = 0.9
    LOSING_STREAK = 16
    CLEAR_STREAK = 4
    FIRST_COOLDOWN = 128
    MAX_COOLDOWN = 4096
    HELD_UP = 32
    ALPHA = 0.2

    def __init__(self) -> None:
        self.remaining = 0  # parked rounds left
        self.cooldown = self.FIRST_COOLDOWN  # the next park's length
        self.ratio: float | None = None  # smoothed drafting / plain rate
        self.losing = 0
        self.clear_losing = 0
        self.decisions = 0  # since the last park ended (or the start)
        self.parks = 0

    @property
    def parked(self) -> bool:
        return self.remaining > 0

    def observe(self, ratio: float) -> bool:
        """One decision's rate ratio; True when it parks the loop."""
        self.ratio = (
            ratio
            if self.ratio is None
            else (1 - self.ALPHA) * self.ratio + self.ALPHA * ratio
        )
        self.decisions += 1
        if self.decisions >= self.HELD_UP:
            self.cooldown = self.FIRST_COOLDOWN
        self.losing = self.losing + 1 if self.ratio <= self.WIN_MARGIN else 0
        self.clear_losing = self.clear_losing + 1 if self.ratio < self.CLEAR_LOSS else 0
        if self.losing < self.LOSING_STREAK and self.clear_losing < self.CLEAR_STREAK:
            return False
        self.remaining = self.cooldown
        self.cooldown = min(self.MAX_COOLDOWN, 2 * self.cooldown)
        self.parks += 1
        self.ratio = None
        self.losing = self.clear_losing = self.decisions = 0
        return True

    def tick(self) -> None:
        """One parked round done."""
        self.remaining = max(0, self.remaining - 1)


@final
class OrnithDraftPolicy:
    """The gate and the park, with what they measure on the drafting rank. One per
    process: costs and acceptance carry over between requests, the park does not."""

    ALPHA = 0.1

    def __init__(self) -> None:
        self.gate = DraftGate()
        self.park = DraftPark()
        self.head_ms: float | None = None  # one head call for a round's pairs
        self.plain_ms: dict[int, float] = {}  # band -> a parked (head-free) round

    def start_request(self) -> None:
        """A park answers the last request's content: the next one starts unparked."""
        self.park = DraftPark()

    def parked_rounds(self, mode: GateMode) -> int:
        """Rounds left to run without the head (0: run it this round)."""
        return self.park.remaining if mode == "park" else 0

    def plain_cost(self, band: int) -> float | None:
        """ms of a plain step without the head: measured while parked, or else a 1-row
        round's minus the head's. None until the head has been timed. Never more than a
        1-row round with the head, so a slow parked stretch can't make drafting look
        better than plain decode and stop the park from ever firing again."""
        measured = self.plain_ms.get(band)
        one_row = self.gate.step_cost(band, 1)
        if measured is not None:
            return min(measured, one_row)
        if self.head_ms is None:
            return None
        return max(one_row - self.head_ms, 0.5 * one_row)

    def decide(self, mode: GateMode, band: int, p1: float) -> bool:
        """Whether this round sends the head's draft of probability ``p1``."""
        send, _ = self.gate.first(band, p1, chainable=False)
        if mode != "park":
            return send
        plain = self.plain_cost(band)
        if plain is not None and any(b == band for b, _ in self.gate.cost):
            a1 = self.gate.acceptance(0, p1)
            drafting = (
                (1 + a1) / self.gate.step_cost(band, 2)
                if send
                else 1 / self.gate.step_cost(band, 1)
            )
            self.park.observe(drafting * plain)
        return send

    def record_round(
        self, band: int, rows: int, ms: float, p1: float, kept: int, head_ms: float
    ) -> None:
        """A round that ran the head (for one round's pairs) took ``ms`` in all."""
        self.gate.record(band, rows, ms, (p1, 0.0), kept)
        self.head_ms = (
            head_ms
            if self.head_ms is None
            else (1 - self.ALPHA) * self.head_ms
            + self.ALPHA * min(head_ms, 3 * self.head_ms)
        )

    def record_parked(self, band: int, ms: float) -> None:
        """A round without the head took ``ms``."""
        self.park.tick()
        cost = self.plain_ms.get(band)
        self.plain_ms[band] = (
            ms
            if cost is None
            else (1 - self.ALPHA) * cost + self.ALPHA * min(ms, 3 * cost)
        )

    def describe(self, band: int) -> str:
        plain = self.plain_ms.get(band)
        head = "-" if self.head_ms is None else f"{self.head_ms:.1f}"
        return (
            f"{self.gate.describe(band)}; head {head} ms, parked step "
            f"{'-' if plain is None else f'{plain:.1f}'} ms; parks {self.park.parks}, "
            f"{self.park.remaining} parked rounds left"
        )
