# pyright: reportPrivateUsage=false, reportUnusedFunction=false, reportUnknownMemberType=false, reportAny=false
"""The Ornith (Qwen3.5/3.6) MTP loop's draft gate and park (mtp/draft_policy.py):
- the park's rule: losing streaks park for a doubling cooldown, held-up drafting resets it;
- the policy: what it sends, when it parks, what it measures;
- a round the gate skips is a plain decode step (same caches), and greedy decoding gives
  the plain tokens whatever the gate and the park decide, on a tiny Qwen3.5 model.
"""

from collections.abc import Callable, Generator, Sequence
from typing import NamedTuple, cast

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.cache import ArraysCache, KVCache
from mlx_lm.models.qwen3_5 import TextModel, TextModelArgs
from mlx_lm.tokenizer_utils import TokenizerWrapper

from exo.worker.engines.mlx.generator import mtp_speculative
from exo.worker.engines.mlx.mtp import decode
from exo.worker.engines.mlx.mtp.decode import MtpRuntime, mtp_stream_generate
from exo.worker.engines.mlx.mtp.draft_policy import (
    DraftPark,
    GateMode,
    OrnithDraftPolicy,
    gate_mode,
)
from exo.worker.engines.mlx.mtp.gdn_rollback import install_gdn_capture
from exo.worker.engines.mlx.mtp.head import Qwen35MtpHead
from exo.worker.engines.mlx.types import KVCacheType, Model


@pytest.fixture(autouse=True)
def _on_the_cpu() -> Generator[None]:
    """On the CPU, where a 2-row matmul differs from two 1-row ones by rounding only, so
    greedy picks of this tiny model can be compared exactly."""
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(device)


# ---- the park -------------------------------------------------------------


def test_sixteen_losing_decisions_park_for_a_doubling_cooldown() -> None:
    park = DraftPark()
    for _ in range(15):
        assert not park.observe(1.0)  # within 3 % of plain: losing, not clearly
    assert park.observe(1.0)
    assert park.parked and park.remaining == 128 and park.cooldown == 256
    for _ in range(128):
        park.tick()
    assert not park.parked
    for _ in range(15):
        assert not park.observe(1.0)
    assert park.observe(1.0)
    assert park.remaining == 256 and park.cooldown == 512


def test_four_clear_losses_park_at_once() -> None:
    park = DraftPark()
    assert not park.observe(0.8)
    assert not park.observe(0.8)
    assert not park.observe(0.8)
    assert park.observe(0.8)
    assert park.remaining == 128


def test_winning_decisions_never_park_and_reset_the_streaks() -> None:
    park = DraftPark()
    for _ in range(10):
        park.observe(1.0)
    for _ in range(20):
        assert not park.observe(1.5)
    assert park.losing == 0
    for _ in range(1000):
        assert not park.observe(1.3)


def test_drafting_that_holds_up_resets_the_backoff() -> None:
    park = DraftPark()
    park.cooldown = 1024  # after several parks
    for _ in range(DraftPark.HELD_UP):
        park.observe(1.5)
    assert park.cooldown == DraftPark.FIRST_COOLDOWN


def test_the_cooldown_stops_doubling_at_its_cap() -> None:
    park = DraftPark()
    park.cooldown = DraftPark.MAX_COOLDOWN
    for _ in range(4):
        park.observe(0.5)
    assert park.remaining == DraftPark.MAX_COOLDOWN
    assert park.cooldown == DraftPark.MAX_COOLDOWN


# ---- the policy -----------------------------------------------------------


def test_gate_mode_reads_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EXO_MTP_ORNITH_GATE", raising=False)
    assert gate_mode() == "park"
    for value in ("off", "gate", "park", " Gate "):
        monkeypatch.setenv("EXO_MTP_ORNITH_GATE", value)
        assert gate_mode() == value.strip().lower()
    monkeypatch.setenv("EXO_MTP_ORNITH_GATE", "on")
    with pytest.raises(ValueError):
        gate_mode()


def test_a_single_draft_gate_never_chains(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mtp_speculative, "_ADAPTIVE", True)
    gate = mtp_speculative.DraftGate()
    # nothing measured: a confident head chains when it may, and only sends when not
    assert gate.first(0, 0.95) == (True, True)
    assert gate.first(0, 0.95, chainable=False) == (True, False)
    assert gate.first(0, 0.05, chainable=False) == (False, False)
    monkeypatch.setattr(mtp_speculative, "_ADAPTIVE", False)
    assert gate.first(0, 0.95, chainable=False) == (True, False)
    assert gate.first(0, 0.5, chainable=False) == (False, False)


def _measured(head_ms: float, one_row: float, two_rows: float) -> OrnithDraftPolicy:
    """A policy that has timed 1- and 2-row rounds (head included) in band 0, long
    enough for the costs to converge from the gate's guesses."""
    policy = OrnithDraftPolicy()
    for _ in range(200):
        policy.record_round(0, 1, one_row, 0.0, 0, head_ms)
        policy.record_round(0, 2, two_rows, 0.95, 1, head_ms)
    return policy


def test_the_gate_sends_what_pays_for_its_round(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(mtp_speculative, "_ADAPTIVE", True)
    # the issue's numbers: a 2-row round 51.5 ms, a 1-row round with the head ~38 ms
    policy = _measured(head_ms=4.0, one_row=38.0, two_rows=51.5)
    assert policy.decide("gate", 0, 0.95)
    assert not policy.decide("gate", 0, 0.05)
    assert not policy.park.parked  # the gate alone never parks


def test_a_losing_head_parks_and_parked_rounds_measure_plain_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(mtp_speculative, "_ADAPTIVE", True)
    policy = _measured(head_ms=6.0, one_row=40.0, two_rows=60.0)
    assert policy.plain_cost(0) == pytest.approx(34.0)  # a 1-row round minus the head
    # unlikely drafts: every round skips, so each pays the head for nothing
    for _ in range(DraftPark.CLEAR_STREAK - 1):
        assert not policy.decide("park", 0, 0.02)
        assert policy.parked_rounds("park") == 0
    policy.decide("park", 0, 0.02)
    assert policy.parked_rounds("park") == DraftPark.FIRST_COOLDOWN
    assert policy.parked_rounds("gate") == 0
    policy.record_parked(0, 33.0)
    assert policy.plain_cost(0) == 33.0
    assert policy.parked_rounds("park") == DraftPark.FIRST_COOLDOWN - 1


def test_an_inflated_plain_step_still_lets_unlikely_drafts_park(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(mtp_speculative, "_ADAPTIVE", True)
    policy = _measured(head_ms=6.0, one_row=40.0, two_rows=60.0)
    # a noisy park measured plain decode far slower than a 1-row round with the head
    policy.record_parked(0, 400.0)
    policy.start_request()
    # a skipped round is a plain step plus a head call, so it never beats plain decode
    for _ in range(DraftPark.LOSING_STREAK):
        assert not policy.decide("park", 0, 0.02)
    assert policy.parked_rounds("park") == DraftPark.FIRST_COOLDOWN


def test_likely_drafts_keep_drafting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mtp_speculative, "_ADAPTIVE", True)
    policy = _measured(head_ms=4.0, one_row=38.0, two_rows=51.5)
    for _ in range(200):
        assert policy.decide("park", 0, 0.95)
    assert not policy.park.parked


def test_no_park_decision_before_anything_is_measured() -> None:
    policy = OrnithDraftPolicy()
    for _ in range(50):
        policy.decide("park", 0, 0.01)
    assert policy.park.decisions == 0 and not policy.park.parked


# ---- the decode loop on a tiny Qwen3.5 --------------------------------------


def _args() -> TextModelArgs:
    return TextModelArgs.from_dict(
        {
            "model_type": "qwen3_5",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "vocab_size": 64,
            "linear_num_value_heads": 4,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "full_attention_interval": 2,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": False,
        }
    )


def _tiny(draft_tokens: int = 1) -> tuple[TextModel, MtpRuntime]:
    mx.random.seed(3)
    args = _args()
    model = TextModel(args)
    head = Qwen35MtpHead(args)
    model.eval()
    head.eval()
    mx.eval(model.parameters(), head.parameters())
    rt = MtpRuntime(
        draft_tokens=draft_tokens,
        inner=model.model,
        lm_head=model.lm_head,
        gdn=install_gdn_capture(list(model.layers)),
        group=None,
        is_drafting_rank=True,
        head=head,
    )
    return model, rt


class _Detokenizer:
    def __init__(self) -> None:
        self.last_segment = ""

    def reset(self) -> None:
        self.last_segment = ""

    def add_token(self, token: int) -> None:
        self.last_segment = f"<{token}>"

    def finalize(self) -> None:
        self.last_segment = ""


class _Tokenizer:
    eos_token_ids: Sequence[int] = ()

    def __init__(self) -> None:
        self.detokenizer = _Detokenizer()


def _greedy(logprobs: mx.array) -> mx.array:
    return mx.argmax(logprobs, axis=-1)


def _prompt() -> list[int]:
    return [int(t) for t in np.random.default_rng(5).integers(0, 64, size=24)]


def _plain(
    model: TextModel, prompt: list[int], count: int
) -> tuple[list[int], list[object]]:
    cache = model.make_cache()
    model(mx.array([prompt[:-2]]), cache=cache)
    model(mx.array([[prompt[-2]]]), cache=cache)
    out: list[int] = []
    token = prompt[-1]
    while len(out) < count:
        logits = model(mx.array([[token]]), cache=cache)
        token = int(_greedy(logits[:, -1]).item())
        out.append(token)
    cache_list = cast(list[object], cache)
    return out, cache_list


class _Speculative(NamedTuple):
    tokens: list[int]
    cache: list[object]
    head_cache: KVCache
    stats: decode.MtpStats


def _speculative(
    monkeypatch: pytest.MonkeyPatch,
    model: TextModel,
    rt: MtpRuntime,
    prompt: list[int],
    count: int,
) -> _Speculative:
    cache = model.make_cache()
    head = rt.head
    assert head is not None
    head_cache = head.make_cache()
    with decode.prime_during_prefill(rt, mx.array(prompt), head_cache):
        model(mx.array([prompt[:-2]]), cache=cache)
    stats = decode.MtpStats()
    monkeypatch.setattr(decode, "MtpStats", lambda: stats)
    tokens = [
        out.token
        for out in mtp_stream_generate(
            model=cast(Model, cast(object, model)),
            tokenizer=cast(TokenizerWrapper, cast(object, _Tokenizer())),
            rt=rt,
            last_tokens=mx.array(prompt[-2:]),
            max_tokens=count,
            sampler=cast(Callable[[mx.array], mx.array], _greedy),
            logits_processors=[],
            cache=cast(KVCacheType, cache),
            head_cache=head_cache,
            prompt_tokens_total=len(prompt),
        )
    ]
    return _Speculative(tokens, cast(list[object], cache), head_cache, stats)


def _close(a: mx.array, b: mx.array) -> bool:
    """Equal up to float rounding (the GDN rollback test's tolerance)."""
    return a.shape == b.shape and bool(mx.allclose(a, b, atol=1e-5, rtol=1e-4).item())


def _same_caches(a: list[object], b: list[object]) -> None:
    assert len(a) == len(b)
    for x, y in zip(a, b, strict=True):
        if isinstance(x, KVCache):
            assert isinstance(y, KVCache) and x.offset == y.offset
            kx, vx = x.keys_and_values()
            ky, vy = y.keys_and_values()
            assert (
                kx is not None and ky is not None and vx is not None and vy is not None
            )
            assert _close(kx, ky) and _close(vx, vy)
        else:
            assert isinstance(x, ArraysCache) and isinstance(y, ArraysCache)
            for i in range(2):
                sx, sy = cast(mx.array, x[i]), cast(mx.array, y[i])
                assert _close(sx, sy), i


def _deciding(choose: Callable[[], bool]) -> Callable[[GateMode, int, float], bool]:
    """A stand-in for ``OrnithDraftPolicy.decide``."""

    def decide(mode: GateMode, band: int, p1: float) -> bool:
        return choose()

    return decide


@pytest.fixture
def fresh_policy(monkeypatch: pytest.MonkeyPatch) -> OrnithDraftPolicy:
    policy = OrnithDraftPolicy()
    monkeypatch.setattr(decode, "_DRAFT_POLICY", policy)
    return policy


def test_skipped_rounds_are_plain_decode_steps(
    monkeypatch: pytest.MonkeyPatch, fresh_policy: OrnithDraftPolicy
) -> None:
    """A gate that never sends: every round is a one-token step, which leaves the trunk's
    KV and GDN caches exactly as plain decoding does, and emits the same tokens."""
    monkeypatch.setenv("EXO_MTP_ORNITH_GATE", "gate")
    monkeypatch.setattr(fresh_policy, "decide", _deciding(lambda: False))
    model, rt = _tiny()
    count = 20
    plain, plain_cache = _plain(model, _prompt(), count)
    run = _speculative(monkeypatch, model, rt, _prompt(), count)
    assert run.tokens == plain
    # both fed t1 and every emitted token but the last, one token per step
    _same_caches(run.cache, plain_cache)
    assert run.stats.drafted == 0 and run.stats.skipped == run.stats.rounds == count


@pytest.mark.parametrize("mode", ["off", "gate", "park"])
def test_greedy_tokens_are_the_plain_ones_in_every_mode(
    monkeypatch: pytest.MonkeyPatch, fresh_policy: OrnithDraftPolicy, mode: str
) -> None:
    monkeypatch.setenv("EXO_MTP_ORNITH_GATE", mode)
    rng = np.random.default_rng(11)
    monkeypatch.setattr(
        fresh_policy, "decide", _deciding(lambda: bool(rng.random() < 0.5))
    )
    model, rt = _tiny()
    count = 40
    plain, _ = _plain(model, _prompt(), count)
    run = _speculative(monkeypatch, model, rt, _prompt(), count)
    assert run.tokens == plain
    if mode == "off":
        assert run.stats.skipped == 0 and run.stats.drafted == run.stats.rounds
    else:
        assert 0 < run.stats.skipped < run.stats.rounds


def test_a_park_runs_without_the_head_and_it_catches_up_after(
    monkeypatch: pytest.MonkeyPatch, fresh_policy: OrnithDraftPolicy
) -> None:
    """Parked rounds skip the head; the next round feeds it every skipped position in
    chunks, after which it drafts in step with the trunk, and the tokens stay plain."""
    monkeypatch.setenv("EXO_MTP_ORNITH_GATE", "park")
    monkeypatch.setattr(decode, "HEAD_CHUNK", 4)  # catch up in several calls
    decisions = 0

    def park_after_the_first_round() -> bool:
        nonlocal decisions
        decisions += 1
        if decisions == 1:
            fresh_policy.park.remaining = 10
        return True

    monkeypatch.setattr(fresh_policy, "decide", _deciding(park_after_the_first_round))
    model, rt = _tiny()
    count = 30
    plain, _ = _plain(model, _prompt(), count)
    run = _speculative(monkeypatch, model, rt, _prompt(), count)
    assert run.tokens == plain
    assert run.stats.parked == 10 and not fresh_policy.park.parked
    assert run.stats.drafted == run.stats.rounds - 10
    assert fresh_policy.plain_ms  # parked rounds timed
    # the head caught up: it has seen every position but the last round's
    trunk = next(c for c in run.cache if isinstance(c, KVCache)).offset
    assert trunk - 2 <= run.head_cache.offset <= trunk - 1


def test_a_request_after_a_parked_one_starts_unparked(
    monkeypatch: pytest.MonkeyPatch, fresh_policy: OrnithDraftPolicy
) -> None:
    """A park left over from an earlier request, with a grown cooldown, does not carry
    into the next one: it drafts from its first round, and the next park is the first
    cooldown again. What was timed stays."""
    monkeypatch.setenv("EXO_MTP_ORNITH_GATE", "park")
    monkeypatch.setattr(fresh_policy, "decide", _deciding(lambda: True))
    fresh_policy.park.remaining = 500
    fresh_policy.park.cooldown = 1024
    fresh_policy.plain_ms[0] = 33.0
    model, rt = _tiny()
    count = 12
    plain, _ = _plain(model, _prompt(), count)
    run = _speculative(monkeypatch, model, rt, _prompt(), count)
    assert run.tokens == plain
    assert run.stats.parked == 0 and run.stats.skipped == 0
    assert run.stats.drafted == run.stats.rounds
    assert not fresh_policy.park.parked
    assert fresh_policy.park.cooldown == DraftPark.FIRST_COOLDOWN
    assert fresh_policy.plain_ms[0] == 33.0


def test_two_drafts_per_round_ignore_the_gate(
    monkeypatch: pytest.MonkeyPatch, fresh_policy: OrnithDraftPolicy
) -> None:
    monkeypatch.setenv("EXO_MTP_ORNITH_GATE", "park")
    monkeypatch.setattr(fresh_policy, "decide", _deciding(lambda: False))
    model, rt = _tiny(draft_tokens=2)
    count = 20
    plain, _ = _plain(model, _prompt(), count)
    run = _speculative(monkeypatch, model, rt, _prompt(), count)
    assert run.tokens == plain
    assert run.stats.skipped == 0 and run.stats.drafted == 2 * run.stats.rounds
