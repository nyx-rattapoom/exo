"""DFlash block-diffusion draft model (z-lab ``DFlashDraftModel``) for MLX.

The draft is a small Qwen3-style stack (6 layers for Qwen3.6-35B-A3B) that
proposes a whole block in ONE forward: its input is ``[anchor, MASK x (T-1)]``
and every block position cross-attends to *context features* - the target's
hidden states at a few fixed layers (``target_layer_ids``), concatenated and
projected by ``fc`` then ``hidden_norm``. The draft has no embedding or LM head
of its own; it borrows the target's ``embed_tokens`` and ``lm_head``.

Context features are cached per draft layer as projected K/V (only committed
positions are ever appended; block K/V are concatenated per call and never
cached), so a decode round only feeds the features of the positions the last
verify committed.

Differences from the reference implementation (z-lab/dflash ``model_mlx.py``,
MIT), all deliberate:
  * explicit absolute positions instead of cache offsets, because the context
    cache is capped (sliding layers keep ``window - 1`` positions, the
    full-attention layer keeps ``sink`` + ``window`` positions) so 128k prompts
    stay flat in memory;
  * the context part of the attention mask is all-visible (the reference masks
    the oldest <= T-1 of 4095 keys in sliding layers, by ring index, not by
    position);
  * ``fc`` is applied by the caller in per-rank column slices (see ``taps.py``):
    under pipeline parallelism each rank owns half of the tapped layers.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.qwen3 import MLP
from mlx_lm.models.rope_utils import initialize_rope


@dataclass(frozen=True)
class DraftConfig:
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    rms_norm_eps: float
    rope_theta: float
    rope_scaling: dict[str, object] | None
    max_position_embeddings: int
    block_size: int
    target_layer_ids: tuple[int, ...]
    mask_token_id: int
    layer_types: tuple[str, ...]
    sliding_window: int
    is_causal: bool | None

    @staticmethod
    def from_dir(path: Path) -> DraftConfig:
        with open(path / "config.json") as f:
            cfg = cast(dict[str, object], json.load(f))
        dflash = cast(dict[str, object], cfg.get("dflash_config") or {})
        rope = cast(
            dict[str, object] | None, cfg.get("rope_parameters") or cfg.get("rope_scaling")
        )
        n_layers = int(cast(int, cfg["num_hidden_layers"]))
        layer_types = tuple(
            cast(list[str], cfg.get("layer_types") or ["full_attention"] * n_layers)
        )
        if len(layer_types) != n_layers:
            raise ValueError("draft layer_types length must match num_hidden_layers")
        unknown = set(layer_types) - {"full_attention", "sliding_attention"}
        if unknown:
            raise ValueError(f"unsupported draft layer types {sorted(unknown)}")
        archs = cast(list[str], cfg.get("architectures") or [])
        if "DFlashDraftModel" not in archs:
            raise ValueError(f"not a DFlash (v1) draft: architectures={archs}")
        rope_theta = cfg.get("rope_theta")
        if rope_theta is None and rope is not None:
            rope_theta = rope.get("rope_theta")
        return DraftConfig(
            hidden_size=int(cast(int, cfg["hidden_size"])),
            num_hidden_layers=n_layers,
            num_attention_heads=int(cast(int, cfg["num_attention_heads"])),
            num_key_value_heads=int(cast(int, cfg["num_key_value_heads"])),
            head_dim=int(cast(int, cfg["head_dim"])),
            intermediate_size=int(cast(int, cfg["intermediate_size"])),
            rms_norm_eps=float(cast(float, cfg["rms_norm_eps"])),
            rope_theta=float(cast(float, rope_theta if rope_theta is not None else 10000.0)),
            rope_scaling=rope,
            max_position_embeddings=int(cast(int, cfg["max_position_embeddings"])),
            block_size=int(cast(int, dflash.get("block_size", cfg.get("block_size", 16)))),
            target_layer_ids=tuple(int(i) for i in cast(list[int], dflash["target_layer_ids"])),
            mask_token_id=int(cast(int, dflash["mask_token_id"])),
            layer_types=layer_types,
            sliding_window=int(cast(int, cfg.get("sliding_window") or 0)),
            is_causal=cast(bool | None, cfg.get("is_causal")),
        )


RopeFn = Callable[..., mx.array]


class CtxCache:
    """Context K/V of one draft layer in a preallocated buffer.

    Committed context rows are appended in place; a draft call writes its block
    K/V right after them WITHOUT committing, so attention reads one slice and
    nothing is concatenated per round. The cap (``head`` first rows + ``tail``
    most recent rows) is enforced by compacting only when the buffer is full,
    i.e. once per ``slack`` appended rows, so the per-round cost does not grow
    with context length. Rows keep the RoPE of their absolute position.

    ``head == 0`` is a sliding cache: attention sees EXACTLY the newest
    ``tail`` rows (the trained window), never the up-to-``slack`` extra rows
    that wait for compaction, and a long ``append`` (prime) stores only the
    rows that can still be attended. With ``head > 0`` (full attention) the
    rows awaiting compaction stay visible, which only adds context.
    """

    def __init__(self, head: int, tail: int, slack: int = 256):
        self.head = head
        self.tail = tail
        self.slack = slack
        self.keys: mx.array | None = None
        self.values: mx.array | None = None
        self.n = 0

    @property
    def cap(self) -> int:
        return self.head + self.tail

    def _reserve(self, extra: int, k: mx.array, v: mx.array) -> tuple[mx.array, mx.array]:
        if self.keys is None or self.values is None:
            b, h, _, dk = k.shape
            dv = v.shape[-1]
            alloc = self.n + extra + self.slack
            self.keys = mx.zeros((b, h, alloc, dk), dtype=k.dtype)
            self.values = mx.zeros((b, h, alloc, dv), dtype=v.dtype)
            return self.keys, self.values
        keys, values = self.keys, self.values
        if self.n + extra > keys.shape[2]:
            if self.n > self.cap:
                lo, hi = self.n - self.tail, self.n
                keys = mx.concatenate([keys[..., : self.head, :], keys[..., lo:hi, :]], axis=2)
                values = mx.concatenate([values[..., : self.head, :], values[..., lo:hi, :]], axis=2)
                self.n = self.cap
            need = self.n + extra + self.slack
            if need > keys.shape[2]:
                # keep the n live rows, then zeros up to ``need`` (n can be
                # below the buffer length, e.g. after a long sliding append)
                pad_k = mx.zeros((*keys.shape[:2], need - self.n, keys.shape[3]), dtype=keys.dtype)
                pad_v = mx.zeros((*values.shape[:2], need - self.n, values.shape[3]), dtype=values.dtype)
                keys = mx.concatenate([keys[..., : self.n, :], pad_k], axis=2)
                values = mx.concatenate([values[..., : self.n, :], pad_v], axis=2)
            self.keys, self.values = keys, values
        return keys, values

    def _view_start(self) -> int:
        return max(0, self.n - self.tail) if self.head == 0 else 0

    def append(self, k: mx.array, v: mx.array) -> None:
        t = k.shape[2]
        if self.head == 0 and t >= self.tail:
            # everything older than the newest ``tail`` rows is out of window
            k, v = k[..., t - self.tail :, :], v[..., t - self.tail :, :]
            t = self.tail
            self.n = 0
        keys, values = self._reserve(t, k, v)
        keys[..., self.n : self.n + t, :] = k
        values[..., self.n : self.n + t, :] = v
        self.n += t

    def with_block(self, k: mx.array, v: mx.array) -> tuple[mx.array, mx.array, int]:
        """Write the (uncommitted) block after the context; return the views
        over context + block and the number of context rows."""
        t = k.shape[2]
        keys, values = self._reserve(t, k, v)
        keys[..., self.n : self.n + t, :] = k
        values[..., self.n : self.n + t, :] = v
        lo = self._view_start()
        return keys[..., lo : self.n + t, :], values[..., lo : self.n + t, :], self.n - lo


class DraftAttention(nn.Module):
    def __init__(self, cfg: DraftConfig, layer_idx: int):
        super().__init__()
        d = cfg.hidden_size
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.scale: float = 1.0 / math.sqrt(cfg.head_dim)
        self.is_sliding = cfg.layer_types[layer_idx] == "sliding_attention"
        self.is_causal = self.is_sliding if cfg.is_causal is None else cfg.is_causal
        self.sliding_window: int | None = cfg.sliding_window if self.is_sliding and cfg.sliding_window else None
        self.q_proj = nn.Linear(d, self.n_heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(d, self.n_kv_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(d, self.n_kv_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * cfg.head_dim, d, bias=False)
        self.q_norm = nn.RMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = nn.RMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)

    def _kv(self, x: mx.array, rope: RopeFn, pos: int) -> tuple[mx.array, mx.array]:
        b, n, _ = x.shape
        k = self.k_norm(self.k_proj(x).reshape(b, n, self.n_kv_heads, -1)).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, n, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
        return rope(k, offset=pos), v

    def append_context(self, h_ctx: mx.array, ctx_pos: int, rope: RopeFn, cache: CtxCache) -> None:
        k, v = self._kv(h_ctx, rope, ctx_pos)
        cache.append(k, v)

    def __call__(
        self,
        x: mx.array,
        h_ctx: mx.array,
        ctx_pos: int,
        block_pos: int,
        rope: RopeFn,
        cache: CtxCache,
    ) -> mx.array:
        b, length, _ = x.shape
        self.append_context(h_ctx, ctx_pos, rope, cache)
        q = self.q_norm(self.q_proj(x).reshape(b, length, self.n_heads, -1)).transpose(0, 2, 1, 3)
        q = rope(q, offset=block_pos)
        blk_k, blk_v = self._kv(x, rope, block_pos)
        keys, values, n_ctx = cache.with_block(blk_k, blk_v)
        mask: mx.array | None = None
        if self.sliding_window is not None or (self.is_causal and length > 1):
            # matches the reference: block query i sits at view position
            # n_ctx + i; a sliding layer sees context keys with
            # query - key < sliding_window; block keys are causal if is_causal
            qi = mx.arange(length)[:, None]
            kj = mx.arange(n_ctx + length)[None]
            ctx = kj < n_ctx
            if self.sliding_window is not None:
                ctx = ctx & (n_ctx + qi - kj < self.sliding_window)
            blk = kj >= n_ctx
            if self.is_causal:
                blk = blk & (kj - n_ctx <= qi)
            mask = ctx | blk
        out = mx.fast.scaled_dot_product_attention(q, keys, values, scale=self.scale, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(b, length, -1))


class DraftLayer(nn.Module):
    def __init__(self, cfg: DraftConfig, layer_idx: int):
        super().__init__()
        self.self_attn = DraftAttention(cfg, layer_idx)
        self.mlp = MLP(cfg.hidden_size, cfg.intermediate_size)
        self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def __call__(
        self,
        x: mx.array,
        h_ctx: mx.array,
        ctx_pos: int,
        block_pos: int,
        rope: RopeFn,
        cache: CtxCache,
    ) -> mx.array:
        h = x + self.self_attn(self.input_layernorm(x), h_ctx, ctx_pos, block_pos, rope, cache)
        return h + self.mlp(self.post_attention_layernorm(h))


class DraftModel(nn.Module):
    def __init__(self, cfg: DraftConfig):
        super().__init__()
        self.cfg = cfg
        concat_dim = len(cfg.target_layer_ids) * cfg.hidden_size
        self.fc = nn.Linear(concat_dim, cfg.hidden_size, bias=False)
        self.hidden_norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.layers = [DraftLayer(cfg, i) for i in range(cfg.num_hidden_layers)]
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self._rope = cast(
            RopeFn,
            initialize_rope(
                dims=cfg.head_dim,
                base=cfg.rope_theta,
                traditional=False,
                scaling_config=cfg.rope_scaling,
                max_position_embeddings=cfg.max_position_embeddings,
            ),
        )

    def make_cache(self, window: int, sink: int) -> list[CtxCache]:
        """Capped context caches: sliding layers keep ``min(window,
        sliding_window) - 1`` positions, full-attention layers ``sink`` +
        ``window``."""
        caches: list[CtxCache] = []
        for t in self.cfg.layer_types:
            if t == "sliding_attention":
                w = min(window, self.cfg.sliding_window) if self.cfg.sliding_window else window
                caches.append(CtxCache(0, max(1, w - 1)))
            else:
                caches.append(CtxCache(sink, window))
        return caches

    def context(self, fc_out: mx.array) -> mx.array:
        """``hidden_norm`` over the summed per-rank ``fc`` partials."""
        return self.hidden_norm(fc_out)

    def prime(self, h_ctx: mx.array, ctx_pos: int, caches: list[CtxCache]) -> None:
        """Append context features for positions ``[ctx_pos, ctx_pos + n)``
        without drafting (used once after prefill)."""
        for layer, c in zip(self.layers, caches, strict=True):
            layer.self_attn.append_context(h_ctx, ctx_pos, self._rope, c)
            assert c.keys is not None and c.values is not None
            mx.eval(c.keys, c.values)

    def propose(
        self,
        block_ids: mx.array,
        h_ctx: mx.array,
        ctx_pos: int,
        caches: list[CtxCache],
        embed: Callable[[mx.array], mx.array],
        lm_head: Callable[[mx.array], mx.array],
    ) -> mx.array:
        """One draft forward. ``block_ids`` = ``[[anchor, MASK, ...]]`` sits at
        absolute positions ``ctx_pos + n_ctx ...``; ``h_ctx`` [1, n_ctx, H] are
        the (normed) features of the newly committed positions starting at
        ``ctx_pos``. Returns argmax ids for block positions 1..T-1, [1, T-1]."""
        h = self.block_hidden(block_ids, h_ctx, ctx_pos, caches, embed)
        return mx.argmax(lm_head(h), axis=-1)

    def block_hidden(
        self,
        block_ids: mx.array,
        h_ctx: mx.array,
        ctx_pos: int,
        caches: list[CtxCache],
        embed: Callable[[mx.array], mx.array],
    ) -> mx.array:
        """Final-normed hidden of block positions 1..T-1 (commits ``h_ctx``)."""
        block_pos = ctx_pos + h_ctx.shape[1]
        h = embed(block_ids)
        for layer, c in zip(self.layers, caches, strict=True):
            h = layer(h, h_ctx, ctx_pos, block_pos, self._rope, c)
        return self.norm(h[:, 1:, :])


def load_draft(path: Path, bits: int, group_size: int = 64) -> DraftModel:
    """Load the draft from a directory with ``config.json`` + ``*.safetensors``.
    ``bits`` in {0, 4, 8}: 0 keeps bf16. ``fc`` is never quantised (the caller
    slices its columns per tapped layer)."""
    cfg = DraftConfig.from_dir(path)
    model = DraftModel(cfg)
    weights: dict[str, mx.array] = {}
    for f in sorted(path.glob("*.safetensors")):
        weights.update(cast(dict[str, mx.array], mx.load(str(f))))
    model.load_weights(list(weights.items()), strict=True)
    if bits:

        def predicate(p: str, m: nn.Module) -> bool:
            return isinstance(m, nn.Linear) and p != "fc"

        nn.quantize(model, group_size=group_size, bits=bits, class_predicate=predicate)
    model.eval()
    mx.eval(model.parameters())
    return model
