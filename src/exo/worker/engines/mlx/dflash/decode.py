"""DFlash draft / verify / commit decode loop for exo's pipeline (or single) runner.

Round structure (block T = 1 anchor + T-1 drafts, batch size 1), identical
control flow on every rank:

  1. draft   - the drafting rank (last pipeline stage) runs ONE draft forward
               over ``[anchor, MASK x (T-1)]`` conditioned on the context
               features of every committed position (cached; only the positions
               the last round committed are new). Draft ids are broadcast with
               an all_sum, as for MTP.
  2. verify  - ONE trunk forward over ``[anchor, d_1 .. d_{T-1}]`` with the GDN
               capture and the DFlash taps armed. Position j is sampled with the
               task's real sampler (seeded identically on every rank); draft j+1
               is accepted iff the sample equals it. Same exactness argument as
               MTP: every emitted token is a sample of the trunk's own logits.
  3. commit  - KV layers trim the rejected tail, GDN layers roll back to the
               accepted prefix. Each rank's tap partial (``taps.py``) for the
               accepted positions is all_summed; the drafting rank keeps it as
               the next round's new context.

Prefill: every rank records its tap partials for the positions the capped draft
context will keep (``sink`` first positions + the trailing ``window``), with no
collective inside the pipelined prefill; one all_sum after prefill primes the
drafting rank's context caches.

Verify width T (``EXO_DFLASH_BLOCK``, default 8) is a cost decision, not the
draft's training block (16): on M4 with Qwen3.6's GQA 16/2 and head dim 256,
MLX runs T in 5..8 on the split SDPA kernel (KV read once) and T > 8 unfused.
See reports/dflash-phase0-verify-cost-2026-12-04.md in exo-cluster-ops.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass, field
from typing import cast

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.generate import GenerationResponse, generation_stream, wired_limit
from mlx_lm.models.cache import KVCache, RotatingKVCache
from mlx_lm.models.qwen3_5 import Qwen3_5TextModel
from mlx_lm.tokenizer_utils import StreamingDetokenizer, TokenizerWrapper

from exo.worker.engines.mlx.dflash.draft import DraftModel
from exo.worker.engines.mlx.dflash.taps import TapSink
from exo.worker.engines.mlx.mtp.decode import broadcast_drafts
from exo.worker.engines.mlx.mtp.gdn_rollback import GdnCaptureSet
from exo.worker.engines.mlx.types import KVCacheType, Model
from exo.worker.runner.bootstrap import logger

LogitsProcessor = Callable[[mx.array, mx.array], mx.array]
Sampler = Callable[[mx.array], mx.array]


@dataclass
class DflashRuntime:
    """Per-runner DFlash state, attached to the loaded model at load time."""

    block: int  # verify width T (anchor + T-1 drafts)
    window: int
    sink: int
    inner: Qwen3_5TextModel
    lm_head: Callable[[mx.array], mx.array]
    gdn: GdnCaptureSet
    taps: TapSink
    group: mx.distributed.Group | None
    is_drafting_rank: bool
    draft: DraftModel | None  # only on the drafting rank
    log_every: int = 0

    def __post_init__(self) -> None:
        if self.is_drafting_rank and self.draft is None:
            raise ValueError("drafting rank needs a DFlash draft")
        if self.block < 2:
            raise ValueError(f"DFlash block must be >= 2, got {self.block}")


def get_dflash_runtime(model: nn.Module) -> DflashRuntime | None:
    attrs = cast(dict[str, object], getattr(model, "__dict__", {}))
    return cast(DflashRuntime | None, attrs.get("_exo_dflash_runtime"))


def attach_dflash_runtime(model: nn.Module, rt: DflashRuntime) -> None:
    setattr(model, "_exo_dflash_runtime", rt)  # noqa: B010


def _all_sum_cpu(x: mx.array, group: mx.distributed.Group | None) -> mx.array:
    if group is None:
        return x
    mx.eval(x)
    out = mx.distributed.all_sum(x, group=group, stream=mx.default_stream(mx.Device(mx.cpu)))
    mx.eval(out)
    return out


class PrefillTapRecorder:
    """Keeps this rank's tap partials for absolute positions in
    ``[0, sink) U [tail_start, limit)`` as prefill produces them."""

    def __init__(self, rt: DflashRuntime, start_pos: int, limit: int):
        self._rt = rt
        self.start_pos = start_pos
        self.limit = limit  # absolute: positions [.., limit) end up in the trunk cache
        self.tail_start = max(rt.sink, limit - rt.window)
        self.offset = start_pos
        self.ignored_chunks = 0
        self._sink_parts: list[mx.array] = []
        self._tail_parts: list[mx.array] = []
        self.sink_start = start_pos  # first position actually recorded in the sink range

    def on_chunk(self, partial: mx.array) -> None:
        t = partial.shape[1]
        lo, hi = self.offset, self.offset + t
        if hi > self.limit:
            # prefill's trailing re-feeds of the last token (trimmed afterwards)
            self.ignored_chunks += 1
            return
        if lo < self._rt.sink:
            a, b = lo, min(hi, self._rt.sink)
            self._sink_parts.append(partial[:, a - lo : b - lo])
        if hi > self.tail_start:
            a = max(lo, self.tail_start)
            self._tail_parts.append(partial[:, a - lo :])
        kept = [p for p in (self._sink_parts[-1:] + self._tail_parts[-1:])]
        if kept:
            mx.eval(*kept)
        self.offset = hi

    def segments(self) -> list[tuple[int, int]]:
        """(start, length) of the kept ranges, in position order, identical on
        every rank (pure arithmetic on start_pos/limit/sink/window)."""
        segs: list[tuple[int, int]] = []
        s0 = self.start_pos
        if s0 < self._rt.sink:
            segs.append((s0, min(self._rt.sink, self.limit) - s0))
        t0 = max(self.tail_start, s0)
        if self.limit > t0:
            if segs and segs[0][0] + segs[0][1] == t0:
                segs[0] = (segs[0][0], segs[0][1] + self.limit - t0)
            else:
                segs.append((t0, self.limit - t0))
        return [s for s in segs if s[1] > 0]

    def gathered(self) -> mx.array | None:
        parts = self._sink_parts + self._tail_parts
        if not parts:
            return None
        return mx.concatenate(parts, axis=1)


@contextlib.contextmanager
def record_during_prefill(
    rt: DflashRuntime | None, start_pos: int, n_prompt_total: int
) -> Iterator[PrefillTapRecorder | None]:
    """Context for exo's prefill. ``start_pos`` = prefix-cache hit length,
    ``n_prompt_total`` = full prompt length; prefill leaves positions
    ``[0, n_prompt_total - 2)`` in the trunk cache."""
    if rt is None:
        yield None
        return
    rec = PrefillTapRecorder(rt, start_pos, max(0, n_prompt_total - 2))
    rt.taps.on_complete = rec.on_chunk
    rt.taps.begin()
    try:
        yield rec
    finally:
        rt.taps.end()
        rt.taps.on_complete = None


@dataclass
class DflashStats:
    rounds: int = 0
    drafted: int = 0
    accepted: int = 0
    emitted: int = 0
    primed: int = 0
    draft_time: float = 0.0
    verify_time: float = 0.0
    commit_time: float = 0.0
    accepted_hist: list[int] = field(default_factory=list)

    @property
    def acceptance(self) -> float:
        return self.accepted / self.drafted if self.drafted else 0.0

    def summary(self) -> str:
        tpr = self.emitted / self.rounds if self.rounds else 0.0
        hist = [self.accepted_hist.count(i) for i in range(max(self.accepted_hist, default=0) + 1)]
        return (
            f"DFlash stats: rounds={self.rounds} emitted={self.emitted} drafted={self.drafted} "
            f"accepted={self.accepted} acceptance={self.acceptance:.3f} tokens/round={tpr:.3f} "
            f"draft={self.draft_time:.2f}s verify={self.verify_time:.2f}s commit={self.commit_time:.2f}s "
            f"primed={self.primed} hist={hist}"
        )


def _prime(
    rt: DflashRuntime,
    rec: PrefillTapRecorder | None,
    caches: list[RotatingKVCache] | None,
    stats: DflashStats,
) -> None:
    """One all_sum of the recorded prefill partials; the drafting rank appends
    them to its context caches. Every rank must call this (collective)."""
    if rec is None:
        return
    segs = rec.segments()
    n = sum(length for _, length in segs)
    if n == 0:
        return
    local = rec.gathered()
    if local is None or local.shape[1] != n:
        if rt.taps.n_local == 0:
            local = mx.zeros((1, n, rt.taps.hidden_size), dtype=mx.float32)
        else:
            got = 0 if local is None else local.shape[1]
            raise RuntimeError(f"DFlash prefill recorded {got} positions, expected {n}")
    total = _all_sum_cpu(local, rt.group)
    if rt.is_drafting_rank:
        assert rt.draft is not None and caches is not None
        h_all = rt.draft.context(total.astype(mx.bfloat16))
        i = 0
        for start, length in segs:
            rt.draft.prime(h_all[:, i : i + length], start, caches)
            i += length
    stats.primed = n


def dflash_stream_generate(
    model: Model,
    tokenizer: TokenizerWrapper,
    rt: DflashRuntime,
    last_tokens: mx.array,
    max_tokens: int,
    sampler: Sampler,
    logits_processors: list[LogitsProcessor],
    cache: KVCacheType,
    recorder: PrefillTapRecorder | None,
    prompt_tokens_total: int,
) -> Generator[GenerationResponse, None, None]:
    """Drop-in for ``stream_generate(model, tokenizer, prompt=last_tokens, ...)``
    after exo's prefill. ``last_tokens`` are the final two prompt tokens."""
    if last_tokens.shape[0] != 2:
        raise ValueError("dflash_stream_generate expects the last two prompt tokens")
    eos_ids = set(cast(set[int], tokenizer.eos_token_ids))
    detokenizer: StreamingDetokenizer = tokenizer.detokenizer
    detokenizer.reset()  # pyright: ignore[reportUnknownMemberType]
    kv_caches = [c for c in cache if isinstance(c, KVCache)]
    stats = DflashStats()

    def response(token: int, logprobs: mx.array, n: int, tic: float, finish: str | None) -> GenerationResponse:
        return GenerationResponse(
            text=detokenizer.last_segment,
            token=token,
            logprobs=logprobs,
            from_draft=False,
            prompt_tokens=int(last_tokens.shape[0]),
            prompt_tps=0.0,
            generation_tokens=n,
            generation_tps=n / max(time.perf_counter() - tic, 1e-9),
            peak_memory=mx.get_peak_memory() / 1e9,
            finish_reason=finish,
        )

    try:
        yield from _dflash_rounds(
            model, rt, last_tokens, max_tokens, sampler, logits_processors, cache,
            kv_caches, eos_ids, detokenizer, stats, response, recorder, prompt_tokens_total,
        )
    finally:
        rt.gdn.clear()
        rt.taps.end()
        logger.info(stats.summary())


def _dflash_rounds(
    model: Model,
    rt: DflashRuntime,
    last_tokens: mx.array,
    max_tokens: int,
    sampler: Sampler,
    logits_processors: list[LogitsProcessor],
    cache: KVCacheType,
    kv_caches: list[KVCache],
    eos_ids: set[int],
    detokenizer: StreamingDetokenizer,
    stats: DflashStats,
    response: Callable[[int, mx.array, int, float, str | None], GenerationResponse],
    recorder: PrefillTapRecorder | None,
    prompt_tokens_total: int,
) -> Generator[GenerationResponse, None, None]:
    k = rt.block - 1
    draft = rt.draft
    mask_id = draft.cfg.mask_token_id if draft is not None else 0
    caches = draft.make_cache(rt.window, rt.sink) if draft is not None else None

    with wired_limit(model, [generation_stream]), mx.stream(generation_stream):
        _prime(rt, recorder, caches, stats)
        t0 = int(last_tokens[0].item())
        t1 = int(last_tokens[1].item())
        # Feed t0 (position N-2) for its taps; its logits predict t1, which we know.
        rt.taps.begin()
        model(mx.array([t0])[None], cache=cache)
        part = rt.taps.take(1)
        rt.taps.end()
        ctx_new = _all_sum_cpu(part, rt.group)
        ctx_pos = prompt_tokens_total - 2
        last_token = t1
        fed: list[int] = []
        n_emitted = 0
        tic = time.perf_counter()
        finished = False

        while not finished:
            # ---- 1. draft -------------------------------------------------
            td = time.perf_counter()
            if draft is not None:
                assert caches is not None
                block_ids = mx.array([[last_token] + [mask_id] * k])
                h_ctx = draft.context(ctx_new.astype(mx.bfloat16))
                ids = draft.propose(block_ids, h_ctx, ctx_pos, caches, rt.inner.embed_tokens, rt.lm_head)
                local = cast(list[int], ids[0].tolist())
            else:
                local = [0] * k
            drafts = broadcast_drafts(local, draft is not None, k, rt.group)
            ctx_pos += ctx_new.shape[1]
            stats.draft_time += time.perf_counter() - td

            # ---- 2. verify ------------------------------------------------
            tv = time.perf_counter()
            inputs = [last_token] + drafts
            rt.gdn.arm()
            rt.taps.begin()
            logits_all: mx.array = model(mx.array(inputs)[None], cache=cache)
            rt.gdn.disarm()
            part = rt.taps.take(k + 1)
            rt.taps.end()
            rows: list[mx.array] = []
            for j in range(k + 1):
                logits = logits_all[:, j, :]
                if logits_processors:
                    history = mx.array(fed + inputs[: j + 1])
                    for proc in logits_processors:
                        logits = proc(history, logits)
                rows.append(logits)
            logits_rows = mx.concatenate(rows, axis=0)
            logprobs_rows = logits_rows - mx.logsumexp(logits_rows, axis=-1, keepdims=True)
            ys = cast(list[int], sampler(logprobs_rows).tolist())
            committed: list[tuple[int, mx.array]] = []
            n_acc = 0
            for j in range(k + 1):
                committed.append((ys[j], logprobs_rows[j]))
                if j < k and ys[j] == drafts[j]:
                    n_acc += 1
                    continue
                break
            stats.verify_time += time.perf_counter() - tv

            # ---- 3. commit / roll back ---------------------------------
            tc = time.perf_counter()
            n_consumed = n_acc + 1
            if n_consumed < k + 1:
                for c in kv_caches:
                    c.trim(k + 1 - n_consumed)
                rt.gdn.rollback(n_consumed)
            else:
                rt.gdn.clear()
            ctx_new = _all_sum_cpu(part[:, :n_consumed], rt.group)
            fed = fed + inputs[:n_consumed]
            last_token = committed[-1][0]
            stats.commit_time += time.perf_counter() - tc
            stats.rounds += 1
            stats.drafted += k
            stats.accepted += n_acc
            stats.accepted_hist.append(n_acc)

            # ---- 4. emit --------------------------------------------------
            for token, logprobs in committed:
                if token in eos_ids:
                    detokenizer.finalize()
                    yield response(token, logprobs, n_emitted + 1, tic, "stop")
                    finished = True
                    break
                detokenizer.add_token(token)
                n_emitted += 1
                stats.emitted += 1
                if n_emitted >= max_tokens:
                    detokenizer.finalize()
                    yield response(token, logprobs, n_emitted, tic, "length")
                    finished = True
                    break
                yield response(token, logprobs, n_emitted, tic, None)
            if rt.log_every and stats.rounds % rt.log_every == 0:
                logger.info(stats.summary())
