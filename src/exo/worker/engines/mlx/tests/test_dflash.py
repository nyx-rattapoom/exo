"""DFlash pieces that can be checked in ONE process (no distributed group).

* the per-rank fc column slices sum to the draft's real fc over the concat;
* the prefill recorder keeps exactly the sink + window positions;
* the draft model loads (bf16 and 4-bit) and proposes T-1 ids;
* the decode loop is exact: with an oracle draft that is right except for one
  corrupted position per round (so every accepted-prefix length 0..T-1 occurs),
  greedy DFlash output equals plain greedy decoding, token for token. That
  exercises KV trim + GDN rollback + the context bookkeeping end to end.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten
from mlx_lm.models.qwen3_5 import TextModel, TextModelArgs
from mlx_lm.tokenizer_utils import TokenizerWrapper

from exo.worker.engines.mlx.dflash.decode import (
    DflashRuntime,
    PrefillTapRecorder,
    dflash_stream_generate,
    record_during_prefill,
)
from exo.worker.engines.mlx.dflash.draft import CtxCache, DraftConfig, DraftModel, load_draft
from exo.worker.engines.mlx.dflash.taps import install_taps
from exo.worker.engines.mlx.mtp.gdn_rollback import install_gdn_capture
from exo.worker.engines.mlx.types import Model

H = 64
VOCAB = 100
MASK = 99
TAPS = (1, 3, 5, 6)


def _target(seed: int) -> TextModel:
    mx.random.seed(seed)
    args = TextModelArgs.from_dict(
        {
            "model_type": "qwen3_5",
            "hidden_size": H,
            "intermediate_size": 128,
            "num_hidden_layers": 8,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "vocab_size": VOCAB,
            "linear_num_value_heads": 4,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "full_attention_interval": 4,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": False,
        }
    )
    model = TextModel(args)
    model.eval()
    mx.eval(model.parameters())
    return model


def _draft_cfg(block: int = 4) -> DraftConfig:
    return DraftConfig(
        hidden_size=H,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        intermediate_size=128,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        rope_scaling=None,
        max_position_embeddings=4096,
        block_size=block,
        target_layer_ids=TAPS,
        mask_token_id=MASK,
        layer_types=("sliding_attention", "full_attention"),
        sliding_window=16,
        is_causal=None,
    )


def _draft(seed: int) -> DraftModel:
    mx.random.seed(seed)
    d = DraftModel(_draft_cfg())
    d.eval()
    mx.eval(d.parameters())
    return d


def _layer_outputs(model: TextModel, tokens: mx.array) -> list[mx.array]:
    inner = model.model
    cache = model.make_cache()
    h = inner.embed_tokens(tokens)
    outs: list[mx.array] = []
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask

    fa_mask = create_attention_mask(h, cache[inner.fa_idx])
    ssm_mask = create_ssm_mask(h, cache[inner.ssm_idx])
    for layer, c in zip(inner.layers, cache, strict=True):
        mask = ssm_mask if layer.is_linear else fa_mask
        h = layer(h, mask=cast(mx.array | None, mask), cache=c)
        outs.append(h)
    return outs


def test_split_tap_partials_sum_to_fc() -> None:
    model = _target(0)
    draft = _draft(1)
    layers = cast(list[nn.Module], model.layers)
    lo = install_taps(layers[:4], 0, TAPS, draft.fc.weight, H)
    hi = install_taps(layers[4:], 4, TAPS, draft.fc.weight, H)
    assert (lo.n_local, hi.n_local) == (2, 2)
    tokens = mx.array([[3, 14, 15, 92, 65, 35, 89, 79]])
    lo.begin()
    hi.begin()
    model(tokens, cache=model.make_cache())
    got = lo.take(8) + hi.take(8)
    lo.end()
    hi.end()
    outs = _layer_outputs(model, tokens)
    want = draft.fc(mx.concatenate([outs[i] for i in TAPS], axis=-1)).astype(mx.float32)
    assert mx.allclose(got, want, atol=2e-2, rtol=2e-2).item()


def _rt_for_recorder(sink: int, window: int) -> DflashRuntime:
    return cast(DflashRuntime, cast(object, type("R", (), {"sink": sink, "window": window})()))


@pytest.mark.parametrize(
    ("start", "n_total", "sink", "window", "want"),
    [
        (0, 102, 4, 10, [(0, 4), (90, 10)]),
        (0, 12, 4, 10, [(0, 10)]),  # sink and tail touch -> one segment
        (50, 102, 4, 10, [(90, 10)]),  # prefix hit past the sink
        (95, 102, 4, 10, [(95, 5)]),  # prefix hit inside the tail
        (2, 102, 4, 10, [(2, 2), (90, 10)]),
        (0, 2, 4, 10, []),
    ],
)
def test_recorder_segments(
    start: int, n_total: int, sink: int, window: int, want: list[tuple[int, int]]
) -> None:
    rec = PrefillTapRecorder(_rt_for_recorder(sink, window), start, max(0, n_total - 2))
    assert rec.segments() == want
    # feed chunks covering [start, n_total-2) then two trailing re-feeds
    pos = start
    while pos < n_total - 2:
        t = min(7, n_total - 2 - pos)
        rec.on_chunk(mx.arange(pos, pos + t, dtype=mx.float32).reshape(1, t, 1))
        pos += t
    rec.on_chunk(mx.zeros((1, 1, 1)))
    rec.on_chunk(mx.zeros((1, 1, 1)))
    got = rec.gathered()
    expect = [p for s, n in want for p in range(s, s + n)]
    if not expect:
        assert got is None
    else:
        assert got is not None
        assert cast(list[float], got.reshape(-1).tolist()) == [float(p) for p in expect]


@pytest.mark.parametrize("bits", [0, 4])
def test_draft_loads_and_proposes(tmp_path: Path, bits: int) -> None:
    src = _draft(2)
    cfg = {
        "architectures": ["DFlashDraftModel"],
        "hidden_size": H,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "intermediate_size": 128,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "max_position_embeddings": 4096,
        "layer_types": ["sliding_attention", "full_attention"],
        "sliding_window": 16,
        "dflash_config": {"block_size": 16, "mask_token_id": MASK, "target_layer_ids": list(TAPS)},
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    flat = dict(cast(list[tuple[str, mx.array]], tree_flatten(src.parameters())))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), flat)  # pyright: ignore[reportUnknownMemberType]
    d = load_draft(tmp_path, bits=bits, group_size=32)
    target = _target(3)
    caches = d.make_cache(window=8, sink=2)
    assert [c.cap for c in caches] == [7, 10]
    d.prime(d.context(mx.random.normal((1, 12, H)).astype(mx.bfloat16)), 0, caches)
    ids = d.propose(
        mx.array([[5, MASK, MASK, MASK]]),
        d.context(mx.random.normal((1, 1, H)).astype(mx.bfloat16)),
        12,
        caches,
        target.model.embed_tokens,
        target.lm_head,
    )
    assert ids.shape == (1, 3)
    assert all(isinstance(c, CtxCache) for c in caches)


class _Detok:
    def __init__(self) -> None:
        self.tokens: list[int] = []
        self.last_segment = ""

    def reset(self) -> None:
        self.tokens = []

    def add_token(self, t: int) -> None:
        self.tokens.append(t)

    def finalize(self) -> None:
        pass


class _Tok:
    eos_token_ids: set[int] = set()

    def __init__(self) -> None:
        self.detokenizer = _Detok()


class _OracleDraft(DraftModel):
    """Proposes the true greedy continuation except one corrupted slot per round."""

    def __init__(self, cfg: DraftConfig, ref: list[int]):
        super().__init__(cfg)
        self.ref = ref
        self.round = 0

    def propose(self, block_ids, h_ctx, ctx_pos, caches, embed, lm_head):  # type: ignore[override]
        super().propose(block_ids, h_ctx, ctx_pos, caches, embed, lm_head)  # keep cache bookkeeping real
        anchor_pos = ctx_pos + h_ctx.shape[1]
        k = block_ids.shape[1] - 1
        out = [self.ref[anchor_pos + 1 + j] if anchor_pos + 1 + j < len(self.ref) else 0 for j in range(k)]
        bad = self.round % (k + 1)  # k+1 -> no corruption (full accept)
        if bad < k:
            out[bad] = (out[bad] + 1) % (VOCAB - 1)
        self.round += 1
        return mx.array([out])


def _greedy(model: TextModel, prompt: list[int], n: int) -> list[int]:
    cache = model.make_cache()
    logits = model(mx.array(prompt)[None], cache=cache)
    out: list[int] = []
    for _ in range(n):
        t = int(mx.argmax(logits[0, -1]).item())
        out.append(t)
        logits = model(mx.array([[t]]), cache=cache)
    return out


@pytest.mark.parametrize("block", [2, 4, 8])
def test_greedy_dflash_matches_plain_decode(block: int) -> None:
    model = _target(7)
    prompt = cast(list[int], mx.random.randint(0, VOCAB - 1, (37,)).tolist())
    n_new = 40
    ref = prompt + _greedy(model, prompt, n_new + block)
    cfg = _draft_cfg(block)
    mx.random.seed(11)
    draft = _OracleDraft(cfg, ref)
    draft.eval()
    mx.eval(draft.parameters())

    layers = cast(list[nn.Module], model.layers)
    gdn = install_gdn_capture(layers)
    taps = install_taps(layers, 0, TAPS, draft.fc.weight, H)
    rt = DflashRuntime(
        block=block, window=8, sink=2, inner=model.model, lm_head=model.lm_head,
        gdn=gdn, taps=taps, group=None, is_drafting_rank=True, draft=draft,
    )
    cache = model.make_cache()
    n = len(prompt)
    with record_during_prefill(rt, 0, n) as rec:
        for a in range(0, n - 2, 10):  # exo-style chunks over [0, N-2)
            model(mx.array(prompt[a : min(a + 10, n - 2)])[None], cache=cache)

    got: list[int] = []
    for resp in dflash_stream_generate(
        model=cast(Model, cast(object, model)),
        tokenizer=cast(TokenizerWrapper, cast(object, _Tok())),
        rt=rt,
        last_tokens=mx.array(prompt[-2:]),
        max_tokens=n_new,
        sampler=lambda lp: mx.argmax(lp, axis=-1),
        logits_processors=[],
        cache=cache,
        recorder=rec,
        prompt_tokens_total=n,
    ):
        got.append(resp.token)
    assert got == ref[n : n + n_new]
    assert draft.round > 0


def _rows(start: int, n: int) -> mx.array:
    # [1, 1, n, 2] whose rows encode their absolute position
    return mx.broadcast_to(mx.arange(start, start + n, dtype=mx.float32)[None, None, :, None], (1, 1, n, 2))


def test_ctx_cache_keeps_head_and_recent_tail() -> None:
    c = CtxCache(head=3, tail=5, slack=4)
    pos = 0
    for t in [2, 1, 3, 4, 1, 2, 5, 1, 1, 3]:
        c.append(_rows(pos, t), _rows(pos, t))
        pos += t
        keys, values, n_ctx = c.with_block(_rows(1000, 2), _rows(1000, 2))
        got = cast(list[float], keys[0, 0, :, 0].tolist())
        ctx = got[:n_ctx]
        # head rows first, then a contiguous run ending at the newest position
        if pos <= 3:
            assert ctx == [float(p) for p in range(pos)]
        else:
            assert ctx[:3] == [0.0, 1.0, 2.0]
            run = ctx[3:]
            assert run == [float(p) for p in range(pos - len(run), pos)]
            assert len(run) >= min(5, pos - 3)
        assert got[n_ctx:] == [1000.0, 1001.0]  # uncommitted block right after the context
        assert cast(list[float], values[0, 0, :, 1].tolist()) == got
    assert c.n <= c.cap + c.slack


def test_sliding_ctx_cache_sees_exactly_the_window() -> None:
    c = CtxCache(head=0, tail=5, slack=4)
    c.append(_rows(0, 40), _rows(0, 40))  # long prime keeps only what is attendable
    pos = 40
    for t in [0, 1, 3, 2, 4, 1, 1, 6, 2]:
        if t:
            c.append(_rows(pos, t), _rows(pos, t))
            pos += t
        keys, _, n_ctx = c.with_block(_rows(1000, 2), _rows(1000, 2))
        got = cast(list[float], keys[0, 0, :, 0].tolist())
        assert got[:n_ctx] == [float(p) for p in range(pos - 5, pos)]
        assert got[n_ctx:] == [1000.0, 1001.0]


def test_sliding_ctx_cache_segmented_prime() -> None:
    """Prime as _prime does it: a short sink segment, then a tail segment
    longer than the window (regression: the regrown buffer was too short)."""
    c = CtxCache(head=0, tail=5, slack=4)
    c.append(_rows(0, 2), _rows(0, 2))
    c.append(_rows(30, 12), _rows(30, 12))
    keys, _, n_ctx = c.with_block(_rows(1000, 3), _rows(1000, 3))
    got = cast(list[float], keys[0, 0, :, 0].tolist())
    assert got == [37.0, 38.0, 39.0, 40.0, 41.0, 1000.0, 1001.0, 1002.0]
    assert n_ctx == 5
    full = CtxCache(head=2, tail=5, slack=4)
    full.append(_rows(0, 2), _rows(0, 2))
    full.append(_rows(30, 12), _rows(30, 12))
    keys, _, n_ctx = full.with_block(_rows(1000, 1), _rows(1000, 1))
    got = cast(list[float], keys[0, 0, :, 0].tolist())
    assert got[:2] == [0.0, 1.0] and got[-6:] == [37.0, 38.0, 39.0, 40.0, 41.0, 1000.0]


def _ref_block_hidden(
    d: DraftModel,
    block_ids: mx.array,
    ctx_all: mx.array,
    embed: nn.Module,
) -> mx.array:
    """Straight transcription of z-lab's DFlashAttention semantics with an
    unbounded context: context rows at absolute positions 0..P-1, block at
    P..P+L-1; sliding layers see context keys with query - key < window,
    full layers see all context; block keys causal iff is_causal."""
    p = ctx_all.shape[1]
    rope = d._rope  # pyright: ignore[reportPrivateUsage]
    h = embed(block_ids)
    length = h.shape[1]
    for layer in d.layers:
        a = layer.self_attn
        x = layer.input_layernorm(h)
        q = a.q_norm(a.q_proj(x).reshape(1, length, a.n_heads, -1)).transpose(0, 2, 1, 3)
        q = rope(q, offset=p)
        ck = a.k_norm(a.k_proj(ctx_all).reshape(1, p, a.n_kv_heads, -1)).transpose(0, 2, 1, 3)
        cv = a.v_proj(ctx_all).reshape(1, p, a.n_kv_heads, -1).transpose(0, 2, 1, 3)
        bk = a.k_norm(a.k_proj(x).reshape(1, length, a.n_kv_heads, -1)).transpose(0, 2, 1, 3)
        bv = a.v_proj(x).reshape(1, length, a.n_kv_heads, -1).transpose(0, 2, 1, 3)
        keys = mx.concatenate([rope(ck, offset=0), rope(bk, offset=p)], axis=2)
        values = mx.concatenate([cv, bv], axis=2)
        qpos = p + mx.arange(length)[:, None]
        kpos = mx.arange(p + length)[None]
        ctx = kpos < p
        if a.is_sliding:
            ctx = ctx & (qpos - kpos < d.cfg.sliding_window)
        blk = kpos >= p
        if a.is_causal:
            blk = blk & (kpos <= qpos)
        out = mx.fast.scaled_dot_product_attention(q, keys, values, scale=a.scale, mask=ctx | blk)
        h = h + a.o_proj(out.transpose(0, 2, 1, 3).reshape(1, length, -1))
        h = h + layer.mlp(layer.post_attention_layernorm(h))
    return d.norm(h[:, 1:, :])


def test_draft_matches_reference_over_long_context() -> None:
    """Prime far beyond the sliding window (16), then several rounds: the
    capped caches must give the same hidden as the unbounded reference."""
    d = _draft(4)
    target = _target(5)
    embed = target.model.embed_tokens
    mx.random.seed(6)
    caches = d.make_cache(window=1000, sink=4)
    ctx_all = d.context(mx.random.normal((1, 40, H)))
    d.prime(ctx_all, 0, caches)
    for r, n_new in enumerate([1, 3, 2, 5, 1, 4]):
        new = d.context(mx.random.normal((1, n_new, H)))
        ctx_pos = ctx_all.shape[1]
        ctx_all = mx.concatenate([ctx_all, new], axis=1)
        ids = mx.array([[7 + r, MASK, MASK, MASK, MASK]])
        got = d.block_hidden(ids, new, ctx_pos, caches, embed)
        want = _ref_block_hidden(d, ids, ctx_all, embed)
        assert mx.allclose(got, want, atol=1e-4, rtol=1e-4), f"round {r}: max diff {mx.abs(got - want).max().item()}"
