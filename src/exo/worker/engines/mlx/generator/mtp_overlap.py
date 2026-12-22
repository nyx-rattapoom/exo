"""Speculative decoding with the two pipeline stages overlapped (prototype, off unless
``EXO_MTP_OVERLAP=1`` on both nodes).

In mtp_speculative.py's loop the stages take turns: while one runs its layers the other's
GPU is idle. Here the first stage starts step k + 1 on tokens the drafter guesses while the
last stage is still checking step k. When the guess turns out right the step stands and its
output is already with the last stage; otherwise the first stage undoes the whole step
(``spec_snapshot`` / ``spec_restore``) and runs the real one, as the other loop would.
The drafter stays on the last stage. What a request's tokens are doesn't change: every kept
token is still the main model's own sample. Only the mix of 1, 2 and 3-row steps does, and
with it the rounding, as it already does between runs of the other loop.

Per step k the stages exchange, always in this order and always all of them:
1. first -> last: step k's output (already sent if step k was started early);
2. last -> first: the guess for step k + 1 (its input tokens, or none);
3. first -> last: step k + 1's output, if there was a guess, right or wrong;
4. last -> first: the decision on step k (tokens kept, the next drafts, guess right or not).
The last stage takes in 3 right after sending 4, before it yields a token. So whenever this
generator yields, no message is under way, and the runner's own collectives between tokens
(agreeing on cancellations and tasks, the barrier at the end) can't meet one. A request that
ends at a yield (cancelled, a stop sequence, end of text, length) leaves nothing to receive:
the first stage only undoes the step nobody has checked. No clean-up communicates, and a
lost peer fails the send or the receive as it fails the other loop's gather.

It runs over MLX's ring between two nodes: a ring's send returns once the socket has the
data. JACCL's may wait for the receive, which here can come later, so there the requests
keep the other loop (``overlap_ready``).

- ``EXO_MTP_OVERLAP`` (0): 1 for every request, or ``seed:N`` for only the requests that
  carry the seed N, to compare the two loops on one loaded model;
- ``EXO_MTP_OVERLAP_ROWS`` (2): input tokens of a step started early, 1 to 3;
- ``EXO_MTP_OVERLAP_MIN_P`` (0.2): the least chance that the guess is right to start one.
"""

import os
import time
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass, field
from typing import Protocol, cast, final

import mlx.core as mx
from mlx_lm.generate import GenerationResponse, generation_stream, wired_limit
from mlx_lm.tokenizer_utils import TokenizerWrapper

from exo.worker.engines.mlx.generator.mtp_speculative import (
    SPEC_MAX_ROWS,
    DraftGate,
    MTPSpeculativeModel,
    context_band,
)
from exo.worker.engines.mlx.memory_peak import get_peak_memory
from exo.worker.engines.mlx.sharding.pipeline import (
    PipelineFirstLayer,
    PipelineLastLayer,
    set_pipeline_one_way,
)
from exo.worker.engines.mlx.types import KVCacheType, Model
from exo.worker.runner.bootstrap import logger

_SWITCH = os.environ.get("EXO_MTP_OVERLAP", "0").strip().lower()
_ONLY_SEED = int(_SWITCH.removeprefix("seed:")) if _SWITCH.startswith("seed:") else None
_ON = _ONLY_SEED is not None or _SWITCH in ("1", "true", "on")
_EARLY_ROWS = min(max(int(os.environ.get("EXO_MTP_OVERLAP_ROWS", "2")), 1), 3)
_EARLY_MIN_P = float(os.environ.get("EXO_MTP_OVERLAP_MIN_P", "0.2"))

# This loop's own: its steps that wait for the first stage aren't timed quite as the other
# loop's are, and neither should learn from the other
_DRAFT_GATE = DraftGate()

_FIRST, _LAST = 0, 1  # the two stages' ranks
_MESSAGE = 3 + SPEC_MAX_ROWS + (SPEC_MAX_ROWS - 1)  # int32s in every message


class _Detokenizer(Protocol):
    @property
    def last_segment(self) -> str: ...
    def add_token(self, token: int) -> None: ...
    def finalize(self) -> None: ...


class OverlapModel(MTPSpeculativeModel, Protocol):
    def spec_snapshot(self, caches: Sequence[object]) -> object: ...
    def spec_restore(self, caches: Sequence[object], snapshot: object) -> None: ...


def overlap_ready(
    model: Model, seed: int | None, group: mx.distributed.Group | None
) -> bool:
    """Whether this rank can overlap its steps with the other's: switched on (for a request
    with this seed), the first or the last of two pipeline stages over MLX's ring, of a
    model that can undo a step."""
    if not _ON or group is None or group.size() != 2:
        return False
    if _ONLY_SEED is not None and seed != _ONLY_SEED:
        return False
    if "MLX_JACCL_COORDINATOR" in os.environ or not hasattr(model, "spec_restore"):
        return False
    layers = cast(list[object], model.layers)
    return isinstance(layers[0], PipelineFirstLayer) and isinstance(
        layers[-1], PipelineLastLayer
    )


@final
@dataclass(frozen=True)
class Decision:
    """What the last stage made of a step (of the prompt's last tokens, for step 0)."""

    kept: int  # drafts of the step that stand
    guess_right: bool  # the step started early stands: it is the next one
    tokens: list[int]  # the step's new tokens: the drafts kept and the sample after
    drafts: list[int]  # what the next step verifies after the last of them

    def encode(self, step: int) -> list[int]:
        return [
            step,
            self.kept,
            int(self.guess_right),
            *_padded(self.tokens, SPEC_MAX_ROWS),
            *_padded(self.drafts, SPEC_MAX_ROWS - 1),
        ]

    @staticmethod
    def decode(message: list[int]) -> "Decision":
        tokens, drafts = message[3 : 3 + SPEC_MAX_ROWS], message[3 + SPEC_MAX_ROWS :]
        return Decision(
            message[1],
            bool(message[2]),
            [t for t in tokens if t >= 0],
            [d for d in drafts if d >= 0],
        )


def _padded(tokens: list[int], length: int) -> list[int]:
    return tokens + [-1] * (length - len(tokens))


@final
class _Link:
    """The messages from the last stage to the first. Each carries its step's number (a
    guess's negated), so stages that lost step with each other stop instead of decoding on."""

    def __init__(self, group: mx.distributed.Group):
        self.group = group

    def _send(self, message: list[int]) -> None:
        mx.eval(
            mx.distributed.send(
                mx.array(message, dtype=mx.int32), _FIRST, group=self.group
            )
        )

    def _receive(self, tag: int) -> list[int]:
        received = mx.distributed.recv((_MESSAGE,), mx.int32, _LAST, group=self.group)
        mx.eval(received)
        message = cast(list[int], received.tolist())
        if message[0] != tag:
            raise RuntimeError(
                f"MTP overlap: expected message {tag}, got {message[0]}: "
                "the stages are out of step"
            )
        return message

    def send_decision(self, step: int, decision: Decision) -> None:
        self._send(decision.encode(step))

    def receive_decision(self, step: int) -> Decision:
        return Decision.decode(self._receive(step))

    def send_guess(self, step: int, tokens: list[int]) -> None:
        self._send(_padded([-step, *tokens], _MESSAGE))

    def receive_guess(self, step: int) -> list[int]:
        return [t for t in self._receive(-step)[1:] if t >= 0]


@final
@dataclass
class _Drafter:
    """The head on the last stage: its chain of drafts after the last kept row, as far as
    someone asked for it. Every draft after the first is a head call and leaves a pair in
    the head's cache, which ``drop_chain`` takes back before the head's next real pairs."""

    model: OverlapModel
    caches: Sequence[object]
    gate: DraftGate
    row: int = 0
    tokens: list[int] = field(default_factory=list)
    probs: list[float] = field(default_factory=list)
    gate_chain_ms: float = 0.0  # the gate's own chain call, timed apart from the step

    def start(self, drafts: mx.array, probs: mx.array, row: int) -> None:
        self.row = row
        self.tokens = [int(drafts[row].item())]
        self.probs = [float(probs[row].item())]

    def learn(self, chain: list[tuple[int, float]], tokens: list[int]) -> None:
        """What a chain's drafts turned out to be: ``tokens`` are the main model's own
        after the row it started from. Every step teaches the gate this way, started early
        or not, and about every draft made: the ones its rows checked and the guess of the
        token after them. The drafts after a wrong one had the wrong tokens before them."""
        for depth, ((draft, p), token) in enumerate(zip(chain, tokens, strict=False)):
            self.gate.record_draft(int(depth > 0), p, token == draft)
            if token != draft:
                break

    def drop_chain(self) -> list[tuple[int, float]]:
        """The chain's drafts and their probabilities; only the first is left of it."""
        chain = list(zip(self.tokens, self.probs, strict=True))
        self.model.spec_head_trim(self.caches, max(len(chain) - 1, 0))
        self.tokens, self.probs = self.tokens[:1], self.probs[:1]
        return chain

    def draft(self, depth: int) -> tuple[int, float]:
        """The draft of the ``depth``-th token (from 1) after the last kept row's sample,
        and the head's probability of it, given the drafts before it."""
        while len(self.tokens) < depth:
            # The head's streams of the last call: every row's, or the last chained draft's
            row = self.row if len(self.tokens) == 1 else 0
            token, p = self.model.spec_chain(self.tokens[-1], row, self.caches)
            mx.eval(token, p)
            self.tokens.append(int(token.item()))
            self.probs.append(float(p.item()))
        return self.tokens[depth - 1], self.probs[depth - 1]

    def next_drafts(self, band: int) -> list[int]:
        """The drafts a step sends when it isn't started early, as the gate decides."""
        d1, p1 = self.draft(1)
        self.gate_chain_ms = 0.0
        send, chain = self.gate.first(band, p1)
        if not send:
            return []
        if not chain:
            return [d1]
        began = time.perf_counter()
        d2, p2 = self.draft(2)
        self.gate_chain_ms = 1000 * (time.perf_counter() - began)
        self.gate.record_chain(self.gate_chain_ms)
        return [d1, d2] if self.gate.second(band, p1, p2) else [d1]

    def guess(self, drafts: list[int]) -> tuple[list[int], float]:
        """The input tokens to start the step after one that verifies ``drafts`` on: the
        guessed sample after them and the drafts after that, and the chance that they are
        right: every one of ``drafts`` must stand, and the guessed sample be the one. No
        tokens if that is unlikely."""
        chance = 1.0
        for depth in range(1, len(drafts) + 2):
            token, p = self.draft(depth)
            # A step started early carries older drafts than the head's now
            if depth <= len(drafts) and token != drafts[depth - 1]:
                return [], 0.0
            chance *= self.gate.acceptance(int(depth > 1), p)
            if chance < _EARLY_MIN_P:
                return [], 0.0
        first = len(drafts) + 1
        return [self.draft(first + i)[0] for i in range(_EARLY_ROWS)], chance


@final
@dataclass
class _Tally:
    """How the steps went, for the log line."""

    steps: int = 0
    drafts_kept: int = 0
    guesses: int = 0
    expected: float = 0.0  # of the guesses to be right, by the chances they started on
    # The steps run on the real tokens, and those started early that stood: [count, ms]
    real: list[float] = field(default_factory=lambda: [0, 0.0])
    early: list[float] = field(default_factory=lambda: [0, 0.0])
    late_ms: float = 0.0  # the last stage's wait for a step started early, once decided

    def add(self, started_early: bool, ms: float, kept: int, guessed: bool) -> None:
        self.steps += 1
        self.drafts_kept += kept
        self.guesses += int(guessed)
        kind = self.early if started_early else self.real
        kind[0] += 1
        kind[1] += ms

    def describe(self) -> str:
        real, early = (
            f"{n:.0f} at {ms / max(n, 1):.1f} ms" for n, ms in (self.real, self.early)
        )
        return (
            f"{self.drafts_kept} drafts kept, {self.guesses} steps started early, "
            f"{self.early[0]:.0f} of them kept"
            + (f" ({self.expected:.0f} expected)" if self.expected else "")
            + f"; steps after a wait {real}, "
            f"overlapped {early}, waited {self.late_ms:.0f} ms for early steps"
        )


def mtp_overlap_stream_generate(
    model: Model,
    tokenizer: TokenizerWrapper,
    prompt: list[int],
    max_tokens: int,
    sampler: Callable[[mx.array], mx.array],
    logits_processors: list[Callable[[mx.array, mx.array], mx.array]],
    caches: KVCacheType,
    group: mx.distributed.Group | None,
) -> Generator[GenerationResponse]:
    """mtp_speculative.mtp_stream_generate with the stages overlapped: same arguments, same
    responses. Every rank must be ``overlap_ready``."""
    assert group is not None
    m = cast(OverlapModel, cast(object, model))
    detokenizer = cast(_Detokenizer, tokenizer.detokenizer)
    eos = set(tokenizer.eos_token_ids or ())
    no_logprobs = cast(mx.array, cast(object, None))  # never asked for here
    last_stage = m.spec_is_last_stage()
    first_layer = cast(PipelineFirstLayer, cast(list[object], model.layers)[0])
    link = _Link(group)
    gate = _DRAFT_GATE
    drafter = _Drafter(m, caches, gate)
    tally = _Tally()
    history = mx.array(prompt)

    def pick(logits: mx.array, tokens: mx.array) -> mx.array:
        for processor in logits_processors:
            logits = processor(tokens, logits)
        return sampler(logits - mx.logsumexp(logits, keepdims=True))

    def forward(tokens: list[int]) -> mx.array | None:
        if len(tokens) > 1:
            m.spec_begin_verify(caches, len(tokens))
        try:
            return m.spec_forward(mx.array([tokens]), caches)
        finally:
            m.spec_end_verify()

    def check(logits: mx.array, drafts: list[int]) -> tuple[int, list[int]]:
        """On the last stage: how many of the step's drafts stand, and its new tokens. The
        drafter then starts from the last of them (see mtp_speculative.py's loop)."""
        samples: list[mx.array] = []
        for i in range(len(drafts) + 1):
            seen = (
                mx.concatenate([history, mx.array(drafts[:i], dtype=history.dtype)])
                if logits_processors and i
                else history
            )
            samples.append(pick(logits[:, i, :], seen))
        rows = mx.concatenate(samples)
        chain = drafter.drop_chain()
        next_drafts, probs = m.spec_draft(rows, caches)
        mx.eval(rows, next_drafts, probs)
        ys = cast(list[int], rows.tolist())
        kept = 0
        while kept < len(drafts) and ys[kept] == drafts[kept]:
            kept += 1
        drafter.learn(chain, ys[: kept + 1])
        m.spec_head_trim(caches, len(drafts) - kept)
        drafter.start(next_drafts, probs, kept)
        return kept, ys[: kept + 1]

    step = index = 0
    context = 0  # the trunk's length on the last stage, for the gate's context band
    finish: str | None = None
    token = prompt[-1]
    prompt_tps = 0.0
    # On the first stage: its caches before the step that ran early and nobody has checked
    undo: object | None = None
    tic = time.perf_counter()
    with wired_limit(model, [generation_stream]), mx.stream(generation_stream):
        try:
            set_pipeline_one_way(model, True)
            logits = m.spec_forward(mx.array([prompt]), caches)
            m.spec_track_head(False)
            if last_stage:
                assert logits is not None
                first = pick(logits[:, -1, :], history)
                drafts, probs = m.spec_draft(first, caches, first=len(prompt) - 1)
                mx.eval(first, drafts, probs)
                context = m.spec_offsets(caches)[0]
                drafter.start(drafts, probs, 0)
                decision = Decision(
                    0,
                    False,
                    [int(first.item())],
                    drafter.next_drafts(context_band(context)),
                )
                link.send_decision(step, decision)
            else:
                decision = link.receive_decision(step)
            prompt_tps = len(prompt) / max(time.perf_counter() - tic, 1e-9)
            tic = time.perf_counter()
            while True:
                # No message is under way here, so the caller may stop at any yield or
                # talk to the other rank
                for i, token in enumerate(decision.tokens):
                    if token in eos:
                        finish = "stop"
                        break
                    detokenizer.add_token(token)
                    if index + 1 == max_tokens:
                        finish = "length"
                        break
                    yield GenerationResponse(
                        text=detokenizer.last_segment,
                        token=token,
                        logprobs=no_logprobs,
                        from_draft=i < decision.kept,
                        prompt_tokens=len(prompt),
                        prompt_tps=prompt_tps,
                        generation_tokens=index + 1,
                        generation_tps=(index + 1)
                        / max(time.perf_counter() - tic, 1e-9),
                        peak_memory=get_peak_memory() / 1e9,
                        finish_reason=None,
                    )
                    index += 1
                if finish is not None:
                    break
                if logits_processors and last_stage:
                    history = mx.concatenate(
                        [history, mx.array(decision.tokens, dtype=history.dtype)]
                    )
                step += 1
                started_early = decision.guess_right
                ds = decision.drafts
                inputs = [decision.tokens[-1], *ds]
                began = time.perf_counter()
                if last_stage:
                    band = context_band(context + index)
                    # No step follows one that reaches the length or the end of the text
                    guess, chance = (
                        drafter.guess(ds)
                        if index + len(inputs) < max_tokens
                        else ([], 0.0)
                    )
                    if guess and guess[0] in eos:
                        guess, chance = [], 0.0
                    tally.expected += chance
                    link.send_guess(step, guess)
                    logits = forward(inputs)
                    assert logits is not None
                    kept, tokens = check(logits, ds)
                    right = bool(guess) and kept == len(ds) and tokens[-1] == guess[0]
                    decision = Decision(
                        kept,
                        right,
                        tokens,
                        guess[1:]
                        if right
                        else drafter.next_drafts(
                            context_band(context + index + kept + 1)
                        ),
                    )
                    link.send_decision(step, decision)
                    if len(ds) - kept:
                        m.spec_rollback(caches, len(ds) - kept)
                    ms = 1000 * (time.perf_counter() - began)
                    if not started_early:
                        # What the gate compares: steps that wait for the first stage
                        chain_ms = 0.0 if right else drafter.gate_chain_ms
                        gate.record_cost(band, len(inputs), ms - chain_ms)
                    tally.add(started_early, ms, kept, bool(guess))
                    if guess:
                        decided = time.perf_counter()
                        first_layer.receive_ahead(len(guess))
                        tally.late_ms += 1000 * (time.perf_counter() - decided)
                        if not right:
                            first_layer.ahead.output = None
                else:
                    undo = None  # a step started early has been confirmed
                    if not started_early:
                        forward(inputs)
                    guess = link.receive_guess(step)
                    if guess:
                        undo = m.spec_snapshot(caches)
                        forward(guess)
                    decision = link.receive_decision(step)
                    kept = decision.kept
                    if decision.guess_right != (
                        bool(guess)
                        and kept == len(ds)
                        and decision.tokens[-1] == guess[0]
                    ):
                        raise RuntimeError(
                            "MTP overlap: the stages disagree on a guess"
                        )
                    if not decision.guess_right:
                        if undo is not None:
                            m.spec_restore(caches, undo)
                            undo = None
                        if len(ds) - kept:
                            m.spec_rollback(caches, len(ds) - kept)
                    ms = 1000 * (time.perf_counter() - began)
                    tally.add(started_early, ms, kept, bool(guess))
                if step % 256 == 0:
                    mx.clear_cache()
        finally:
            # Nothing here communicates: the other rank may be gone
            m.spec_end_verify()
            if undo is not None:
                m.spec_restore(caches, undo)
            m.spec_release(caches)
            if last_stage:
                drafter.drop_chain()  # leave the head in step
            m.spec_track_head(True)
            set_pipeline_one_way(model, False)
            elapsed = time.perf_counter() - tic
            trunk_at, head_at = m.spec_offsets(caches)
            logger.info(
                f"MTP overlap: {index + 1} tokens in {step} steps "
                f"({(index + 1) / max(step, 1):.2f} per step), "
                f"{(index + 1) / max(elapsed, 1e-9):.1f} tok/s; {tally.describe()}; "
                f"cache offsets trunk {trunk_at}, head {head_at}"
                + (f"; {gate.describe(context_band(trunk_at))}" if last_stage else "")
            )
    detokenizer.finalize()
    yield GenerationResponse(
        text=detokenizer.last_segment,
        token=token,
        logprobs=no_logprobs,
        from_draft=False,
        prompt_tokens=len(prompt),
        prompt_tps=prompt_tps,
        generation_tokens=index + 1,
        generation_tps=(index + 1) / max(time.perf_counter() - tic, 1e-9),
        peak_memory=get_peak_memory() / 1e9,
        finish_reason="stop" if token in eos else "length",
    )
