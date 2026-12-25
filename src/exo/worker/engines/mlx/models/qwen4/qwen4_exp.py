"""Qwen3.8-Flash-Next (config model_type ``qwen4_exp``) and Qwen4 MoE (``qwen4_moe``, e.g.
Qwen4-35B-A3B: the same architecture), text only: MLX model definition.

Provenance:
- Ported from ``mlx_lm/models/qwen4_exp.py`` in rltakashige/mlx-lm at commit
  ca64b72634fe4862a041878a6a16d353bf86f7cf
  (https://github.com/rltakashige/mlx-lm/blob/ca64b72634fe4862a041878a6a16d353bf86f7cf/mlx_lm/models/qwen4_exp.py),
  MIT licence, Copyright (c) 2026 Apple Inc. Copied 2026-10-30. Upstream ml-explore/mlx-lm has
  no qwen4_exp model.
- The arithmetic follows Hugging Face transformers' ``qwen4_exp`` model
  (src/transformers/models/qwen4_exp/modeling_qwen4_exp.py at v5.22.0, Apache-2.0,
  Copyright 2026 The Qwen Team and The HuggingFace Inc. team), the reference this port is
  checked against.

What the model adds to Qwen3.5 / Qwen3-Next:
- Four residual streams mixed by gated hyper-connections; no layer norms and no final norm
  (a final mixer takes its place).
- A hashed n-gram embedding (PLE) at one linear-attention layer. Its table (51B parameters)
  stays in the checkpoint files: rows are read through memory maps on the host.
- Qwen Sparse Attention on the full-attention layers: an indexer picks 512 blocks of 4 keys
  per query, applied as a boolean mask on dense attention. While a query sees no more than
  512 complete blocks (2048 tokens) every key is picked and attention is plain causal.
- A sigmoid (not SiLU) output gate in the Gated DeltaNet layers.
- Zero-centred norm gains, applied as ``norm(x) * (1 + w)`` (in float32, as the reference).

Local changes against the fork's file:
- Plain MLX ops instead of the fork's Metal kernels and fusions (fused_ops, hc_small,
  qmv_small, moe_small, the atomic MoE sum, fused q/k/v, z/b/a and gate/up projections,
  hyper-connection injection rows fused into the mix projection, the deferred block
  combine). Projections keep the checkpoint's names and shapes, so tensor parallelism shards
  them like Qwen3.5's.
- The Gated DeltaNet, MoE experts and shared expert are upstream mlx-lm's qwen3_5 / qwen3_next
  modules. The router takes its softmax and top-k in float32, as the reference. At decode
  the top-k and its renormalisation run in one launch per row (moe_router.py, the same
  bits; EXO_MOE_FUSED_ROUTER=0 runs the composed ops).
- Norm gains, the group norms and the indexer pooling are computed in float32 as the
  reference does, then cast back.
- The n-gram table reader handles 2/4/8-bit affine tables (mlx-community layout,
  ``ngram_embedding.shards.N``; oMLX's oQ conversions add a ``weight_scale`` of 1),
  unquantised ones (the official layout, ``ngram_embedding.shard_N``) and an MTPLX pack's
  separate ``ngram-table.safetensors``. The table is attached after loading
  (``Model.attach_ngram_table``) instead of through a model_path config field.
- The hash multipliers, prime table sizes and offsets are checked against the buffers the
  checkpoint stores.
- No row cache: the page cache keeps the table warm (a cache in process memory was tried
  and lost: its memory came out of the page cache). With EXO_NGRAM_PACKED=1 the rows are
  read from a row-interleaved copy (scripts/pack_ngram_table.py), one page a row instead
  of three; without a valid copy they are read from the checkpoint's files, with a
  warning. The pages of a call's rows are read ahead, many at a time, before the rows are
  read (_PageReader; EXO_NGRAM_READAHEAD=0 turns it off). While the GPU works on a prefill
  chunk, a helper thread reads the next chunk's rows (_RowsAhead; EXO_NGRAM_PREFETCH=0
  turns it off). EXO_NGRAM_STATS=1 logs the read time of each long chunk.
- The checkpoint's MTP head is not part of this model: qwen4_exp_mtp.py loads it, when
  converted, for speculative decoding. Model.spec_* are the hooks it uses: verify steps of
  a few rows that also keep the recurrent states after each row, and their rollback.
- Caches are mlx-lm's ArraysCache (the PLE layer's has four entries: the Gated DeltaNet's
  two, the PLE conv state and the n-gram context) and a KVCache that also keeps the
  indexer's keys.
- Prefill attends in slices of query rows (EXO_ATTN_SLICE_BYTES), so that the dense
  scores and masks of a long prompt fit in GPU memory. From 4,096 keys, on
  the GPUs whose dense kernel qsa_exact.py copies, a Metal kernel reads only the selected
  keys and gives the same bits (EXO_QSA_EXACT=0 turns it off). At long context
  (EXO_QSA_SPARSE_PREFILL_FROM keys) each row instead attends to its selected keys,
  gathered in parts (EXO_QSA_SPARSE_PREFILL, EXO_QSA_SPARSE_PREFILL_BYTES), or read in place
  with the same bits on the GPUs qsa_in_place.py serves; so does decode.
- oMLX oQh v2 checkpoints (``omlx_oqh.version`` 2): their trellis-coded projections and
  experts run in oMLX's trellis kernels (trellis.py, exo.worker.engines.mlx.trellis);
  Model.sanitize swaps the modules in. Pipeline parallel only.
- Hyper-connection calls of at most 4 rows (decode, MTP verify and draft) run compiled
  (mx.compile), traced at load (precompile_hyper_connections); EXO_QWEN4_HC_COMPILE=0
  runs them as plain ops.
- With an oQh v2 checkpoint, decode steps of one, two and three rows give a token the same
  bits (row_exact.py; EXO_ROW_EXACT=0 turns it off).
- Strict typing.
"""

import functools
import hashlib
import json
import math
import os
import re
import struct
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Self, cast, final

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import numpy.typing as npt
from mlx_lm.models.base import (
    BaseModelArgs,
    create_attention_mask,
    create_ssm_mask,
    scaled_dot_product_attention,
)
from mlx_lm.models.cache import ArraysCache, KVCache, QuantizedKVCache
from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk
from mlx_lm.models.qwen3_5 import GatedDeltaNet as Qwen3_5GatedDeltaNet
from mlx_lm.models.qwen3_5 import TextModelArgs as Qwen3_5TextModelArgs
from mlx_lm.models.qwen3_next import Qwen3NextMLP, Qwen3NextRMSNormGated
from mlx_lm.models.switch_layers import SwitchGLU

from exo.worker.engines.mlx.models.qwen4.qsa_exact import (
    TILE_BLOCKS,
    attend_exact,
    serves,
)
from exo.worker.engines.mlx.models.qwen4.qsa_in_place import (
    attend_picked,
    serves_in_place,
)
from exo.worker.engines.mlx.models.qwen4.row_exact import row_as_in_longer_steps
from exo.worker.engines.mlx.models.qwen4.trellis import (
    has_trellis_tensors,
    swap_trellis_modules,
    trellis_version,
)
from exo.worker.engines.mlx.moe_router import route_top_k

if TYPE_CHECKING:
    from exo.worker.engines.mlx.models.qwen4.qwen4_exp_mtp import MTPTracker

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float32]
AttentionMask = mx.array | Literal["causal"] | None

# Speculative decoding (qwen4_exp_mtp.py) verifies the last token and up to two drafts in one
# forward. While such a verify step runs (Model.spec_begin_verify .. spec_end_verify), the
# layers with recurrent state (Gated DeltaNet, the PLE conv and n-gram context) also keep
# their state after each of the step's rows but the last in ``cache.spec_undo``
# ({cache slot: [state after row 0, after row 1, ...]}), so that Model.spec_rollback can
# drop rejected drafts. The KV caches only need a trim.
SPEC_MAX_ROWS = 3
_spec_verify = False
# Sparse decode attention (EXO_QSA_SPARSE, on unless "0"): decode and verify steps attend
# only to the keys the indexer selects, gathered, instead of a mask over every key, and the
# indexer keeps the pooled keys of complete blocks instead of pooling every block again on
# every call. The selection is bitwise the same; attention sums the same terms in another
# order. "0" restores the dense path.
_QSA_SPARSE = os.environ.get("EXO_QSA_SPARSE", "1").strip() != "0"
# Sparse prefill attention (EXO_QSA_SPARSE_PREFILL, on unless "0"): once a prefill chunk's
# keys (cached plus new) reach EXO_QSA_SPARSE_PREFILL_FROM, each of its query rows attends to
# the keys the indexer selects for it, gathered (its 512 blocks of 4 and the keys of its own
# incomplete block: 2,051 at most, however long the context), instead of a mask over every
# key. Gathering copies those keys and values for every row, so it pays only at long
# context; below the threshold prefill keeps the dense masked path. On an M4 (Qwen4-35B-A3B,
# one layer, a chunk of 2,048 rows) the gathered path takes 0.60-0.94 s from 4k to 160k keys,
# the dense one 0.12 s at 4k, 0.57 s at 32k, 1.55 s at 64k and 5.1 s at 160k: they cross at
# about 36k. The rows gather in parts of about EXO_QSA_SPARSE_PREFILL_BYTES (256 MiB: at
# 160k on a 24 GB M4 the time is the same from 32 to 128 rows a part, and every 0.4 GiB
# of peak counts). The selection is the same; attention sums the same terms in another
# order. "0" restores the dense path. After strata-mlx's attention.py (yibie/strata-mlx,
# MIT), which gathers from 12k cached tokens in 512 MiB parts (on an M4 Max).
_QSA_SPARSE_PREFILL = os.environ.get("EXO_QSA_SPARSE_PREFILL", "1").strip() != "0"
_QSA_SPARSE_PREFILL_FROM = int(os.environ.get("EXO_QSA_SPARSE_PREFILL_FROM", "36864"))
_QSA_SPARSE_PREFILL_BYTES = int(
    os.environ.get("EXO_QSA_SPARSE_PREFILL_BYTES", str(1 << 28))
)
# Exact sparse prefill (EXO_QSA_EXACT, on unless "0"): from _QSA_EXACT_FROM keys (cached
# plus new) until prefill gathers, a chunk attends to its selected keys where they lie in the
# cache, with a Metal kernel that repeats the dense kernel's arithmetic (qsa_exact.py): the
# same bits, without the scores of the keys that are masked anyway. On an M4 (Qwen4-35B-A3B,
# one layer, a chunk of 2,048 rows of real text) 0.08 s instead of 0.10 at 4k keys, 0.13
# instead of 0.29 at 16k and 0.16 instead of 0.56 at 31k. "0" restores the dense path.
# Prefill that gathers and decode round differently, so they have a kernel of their own
# (qsa_in_place.py): it repeats the arithmetic on the gathered keys without gathering them.
# "0" makes them gather again.
_QSA_EXACT = os.environ.get("EXO_QSA_EXACT", "1").strip() != "0"
_QSA_EXACT_FROM = 4096
# Query heads per thread group of the in-place kernel. Only speed depends on it: on an M4 a
# chunk of 2,048 rows at 65k keys takes 0.68, 0.40, 0.28 or 0.40 s with 1, 2, 4 or 8
# heads a group
_SHARED_HEADS = 4


@dataclass(frozen=True)
class SpecSnapshot:
    """This stage's layer caches before a whole step (Model.spec_snapshot): per layer, a KV
    cache's length, or a recurrent cache's states and what it kept to roll back the step
    before (``spec_undo``). The states are the arrays themselves: steps replace them and
    never write into them. The indexer's pooled keys need nothing: pooled_keys pools every
    block that reaches past the trimmed length again."""

    layers: tuple[
        int | tuple[tuple[mx.array | None, ...], dict[int, list[mx.array]] | None], ...
    ]


def _spec_undo(cache: object, length: int) -> dict[int, list[mx.array]] | None:
    """The cache's undo slots during a verify step of ``length`` rows, else None."""
    if not _spec_verify or cache is None or not 2 <= length <= SPEC_MAX_ROWS:
        return None
    return cast(dict[int, list[mx.array]] | None, getattr(cache, "spec_undo", None))


@dataclass
class TextArgs(BaseModelArgs):
    model_type: str = "qwen4_exp_text"
    hidden_size: int = 2560
    num_hidden_layers: int = 48
    num_attention_heads: int = 24
    num_key_value_heads: int = 2
    head_dim: int = 256
    vocab_size: int = 248320
    rms_norm_eps: float = 1e-6
    layer_types: list[str] = field(default_factory=list[str])
    full_attention_interval: int = 4
    tie_word_embeddings: bool = False
    max_position_embeddings: int = 262144
    # MoE
    num_experts: int = 512
    num_experts_per_tok: int = 10
    moe_intermediate_size: int = 640
    shared_expert_intermediate_size: int = 640
    norm_topk_prob: bool = True
    # Gated DeltaNet
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 48
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    output_gate_type: str = "sigmoid"
    # Hyper-connections
    hc_count: int = 4
    hc_lowrank: int = 320
    # Qwen Sparse Attention
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 128
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4
    # Hashed n-gram embedding (PLE). ple_layer_ids are one-indexed.
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 20_000_000
    make_ngram_vocab_size_divisible_by: int = 128
    ple_embed_dim: int | None = None
    ple_layer_ids: list[int] = field(default_factory=lambda: [2])
    ple_conv_kernel_size: int = 4
    # Not in the released config.json: the reference's default
    seed: int = 1234
    eos_token_id: int | list[int] = 248044
    # RoPE
    rope_parameters: dict[str, object] | None = None
    rope_theta: float = 10_000_000.0
    partial_rotary_factor: float = 0.25

    def __post_init__(self) -> None:
        rope = self.rope_parameters or {}
        theta = rope.get("rope_theta", self.rope_theta)
        partial = rope.get("partial_rotary_factor", self.partial_rotary_factor)
        assert isinstance(theta, (int, float)) and isinstance(partial, (int, float))
        self.rope_theta = float(theta)
        self.partial_rotary_factor = float(partial)
        rope_type = rope.get("rope_type", rope.get("type", "default"))
        if rope_type != "default":
            raise ValueError(f"qwen4_exp: unsupported rope_type {rope_type!r}")
        if self.ple_embed_dim is None:
            self.ple_embed_dim = self.hidden_size
        if not self.layer_types:
            interval = self.full_attention_interval
            self.layer_types = [
                "full_attention" if (i + 1) % interval == 0 else "linear_attention"
                for i in range(self.num_hidden_layers)
            ]
        # transformers saves the QSA layers as "indexed_attention" (Qwen4 MoE configs)
        self.layer_types = [
            "full_attention" if kind == "indexed_attention" else kind
            for kind in self.layer_types
        ]
        # A truncated config keeps the first num_hidden_layers entries
        self.layer_types = self.layer_types[: self.num_hidden_layers]
        self.ple_layer_ids = sorted(set(self.ple_layer_ids))
        for layer_id in self.ple_layer_ids:
            if layer_id <= self.num_hidden_layers and (
                self.layer_types[layer_id - 1] != "linear_attention"
            ):
                raise ValueError(
                    "qwen4_exp: PLE layers must be linear-attention layers"
                )

    @classmethod
    def from_dict(cls, params: dict[str, object]) -> Self:
        return cast(Self, super().from_dict(params))  # pyright: ignore[reportUnknownMemberType]

    @property
    def eos_id(self) -> int:
        eos = self.eos_token_id
        return eos[0] if isinstance(eos, list) else eos

    @property
    def ple_dim(self) -> int:
        assert self.ple_embed_dim is not None
        return self.ple_embed_dim

    def gated_delta_net_args(self) -> Qwen3_5TextModelArgs:
        """The fields mlx-lm's Qwen3.5 GatedDeltaNet reads."""
        return Qwen3_5TextModelArgs.from_dict(
            {
                "model_type": "qwen3_5_text",
                "hidden_size": self.hidden_size,
                "intermediate_size": 0,
                "num_hidden_layers": self.num_hidden_layers,
                "num_attention_heads": self.num_attention_heads,
                "rms_norm_eps": self.rms_norm_eps,
                "vocab_size": self.vocab_size,
                "num_key_value_heads": self.num_key_value_heads,
                "max_position_embeddings": self.max_position_embeddings,
                "linear_num_value_heads": self.linear_num_value_heads,
                "linear_num_key_heads": self.linear_num_key_heads,
                "linear_key_head_dim": self.linear_key_head_dim,
                "linear_value_head_dim": self.linear_value_head_dim,
                "linear_conv_kernel_dim": self.linear_conv_kernel_dim,
                "head_dim": self.head_dim,
            }
        )


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str
    text_config: dict[str, object]
    # oMLX's oQh format section (config.json ``omlx_oqh``): version 2 stores trellis
    # codes (trellis.py); None for every other checkpoint
    omlx_oqh: dict[str, object] | None = None

    @classmethod
    def from_dict(cls, params: dict[str, object]) -> Self:
        if "text_config" not in params:
            params = {**params, "text_config": params}
        return cast(Self, super().from_dict(params))  # pyright: ignore[reportUnknownMemberType]


# ----------------------------------------------------------------------------- norms


class ZeroCenteredRMSNorm(nn.Module):
    """RMSNorm with a zero-centred gain: ``norm(x) * (1 + weight)``, in float32.

    With ``group_size`` the statistic is taken over each group of the last axis (one per
    hyper-connection stream); the gain spans the whole axis.
    """

    def __init__(self, dims: int, eps: float, group_size: int | None = None):
        super().__init__()
        self.weight = mx.zeros((dims,))
        self.eps = eps
        self.group_size = group_size

    def __call__(self, x: mx.array) -> mx.array:
        y = x.astype(mx.float32)
        if self.group_size is not None:
            y = y.reshape(*x.shape[:-1], -1, self.group_size)
        y = mx.fast.rms_norm(y, None, self.eps).reshape(*x.shape)
        return (y * (1.0 + self.weight.astype(mx.float32))).astype(x.dtype)


class SigmoidGatedRMSNorm(Qwen3NextRMSNormGated):
    """The Gated DeltaNet output norm with a sigmoid gate (Qwen3.5's is SiLU):
    ``norm(x) * weight * sigmoid(gate)``. The gain is conventional (not zero-centred)."""

    def __call__(
        self, hidden_states: mx.array, gate: mx.array | None = None
    ) -> mx.array:
        y = mx.fast.rms_norm(hidden_states, self.weight, self.eps)
        if gate is None:
            return y
        gated = mx.sigmoid(gate.astype(mx.float32)) * y.astype(mx.float32)
        return gated.astype(hidden_states.dtype)


# ------------------------------------------------------------------ hyper-connections

# Decode-sized hyper-connection calls (at most HC_COMPILE_MAX_ROWS rows: a decode step, an
# MTP verify or draft) run as one mx.compile graph each instead of a launch per op, the
# same bits; longer calls (prefill) keep the plain ops. EXO_QWEN4_HC_COMPILE=0 (or off,
# false, no) runs the plain ops everywhere.
HC_COMPILE_MAX_ROWS = 4
HC_COMPILE = os.environ.get("EXO_QWEN4_HC_COMPILE", "1").strip().lower() not in (
    "0",
    "off",
    "false",
    "no",
)


def hc_compiles(hyper: mx.array) -> bool:
    """Whether the hyper-connection calls on the streams ``hyper`` run compiled."""
    return HC_COMPILE and math.prod(hyper.shape[:-1]) <= HC_COMPILE_MAX_ROWS


class GatedResidual(nn.Module):
    """Mixes the ``hc_count`` residual streams into one block input and, with
    ``use_combine``, gives the weights that add the block's output back to each stream."""

    def __init__(self, args: TextArgs, use_combine: bool = True):
        super().__init__()
        self.hc_count = args.hc_count
        self.hidden_size = args.hidden_size
        hc_dims = self.hc_count * self.hidden_size
        self.hc_norm = ZeroCenteredRMSNorm(
            hc_dims, args.rms_norm_eps, group_size=self.hidden_size
        )
        self.input_mix_weight_down = nn.Linear(hc_dims, args.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(args.hc_lowrank, hc_dims, bias=False)
        self.block_inject_weight: nn.Linear | None = (
            nn.Linear(hc_dims, self.hc_count, bias=False) if use_combine else None
        )
        # row_exact.use_exact_rows, before the first call: it is part of the trace
        self.row_exact = False

        # Traced on the first decode-sized call of each row count (precompile_hyper_connections
        # does it at load). The module's arrays are inputs, not constants of the trace, so a
        # later weight update (sharding, a reload) is seen.
        self._compiled_mix = mx.compile(self._mix_outputs, inputs=self)

    def mix(self, hyper: mx.array) -> tuple[mx.array, mx.array | None]:
        """(block input, injection weights or None) for the streams ``hyper``."""
        if not hc_compiles(hyper):
            return self.mix_plain(hyper)
        outputs = self._compiled_mix(hyper)
        return outputs[0], (outputs[1] if len(outputs) > 1 else None)

    def _mix_outputs(self, hyper: mx.array) -> tuple[mx.array, ...]:
        # A compiled function returns arrays only: the injection weights are left out, not None
        mixed, inject = self.mix_plain(hyper)
        return (mixed,) if inject is None else (mixed, inject)

    def mix_plain(self, hyper: mx.array) -> tuple[mx.array, mx.array | None]:
        """``mix`` as separate ops, never compiled."""
        normed = self.hc_norm(hyper)
        weights = nn.silu(
            self._linear(self.input_mix_weight_down, normed) / self.hc_count
        )
        weights = mx.sigmoid(self._linear(self.input_mix_weight_up, weights))
        streams_shape = (*hyper.shape[:-1], self.hc_count, self.hidden_size)
        mixed = (weights.reshape(*streams_shape) * normed.reshape(*streams_shape)).mean(
            axis=-2
        )
        if self.block_inject_weight is None:
            return mixed, None
        inject = 2 * mx.sigmoid(
            self._linear(self.block_inject_weight, normed) / self.hc_count
        )
        return mixed, inject

    def _linear(self, layer: nn.Linear, x: mx.array) -> mx.array:
        return row_as_in_longer_steps(layer, x) if self.row_exact else layer(x)


def add_to_streams(hyper: mx.array, block_out: mx.array, inject: mx.array) -> mx.array:
    """streams + block output scaled per stream by the injection weights."""
    if hc_compiles(hyper):
        return _add_to_streams_compiled(hyper, block_out, inject)
    return add_to_streams_plain(hyper, block_out, inject)


def add_to_streams_plain(
    hyper: mx.array, block_out: mx.array, inject: mx.array
) -> mx.array:
    """``add_to_streams`` as separate ops, never compiled."""
    injection = block_out[..., None, :] * inject[..., None]
    return hyper + injection.reshape(*hyper.shape)


_add_to_streams_compiled = mx.compile(add_to_streams_plain)


def precompile_hyper_connections(modules: Sequence[nn.Module], dtype: mx.Dtype) -> int:
    """Trace the compiled hyper-connection calls of every decode-sized row count now, in
    the streams' runtime dtype, so that no request (and no MTP DraftGate cost sample)
    pays the tracing. Returns the number of GatedResidual modules traced: 0 with
    EXO_QWEN4_HC_COMPILE=0."""
    if not HC_COMPILE:
        return 0
    traced: set[int] = set()
    for root in modules:
        for module in cast(
            list[nn.Module],
            root.modules(),  # pyright: ignore[reportUnknownMemberType]
        ):
            if not isinstance(module, GatedResidual) or id(module) in traced:
                continue
            traced.add(id(module))
            width = module.hc_count * module.hidden_size
            outputs: list[mx.array] = []
            for rows in range(1, HC_COMPILE_MAX_ROWS + 1):
                hyper = mx.zeros((1, rows, width), dtype=dtype)
                mixed, inject = module.mix(hyper)
                outputs.append(mixed)
                if inject is not None:
                    block_out = mx.zeros((1, rows, module.hidden_size), dtype=dtype)
                    outputs.append(add_to_streams(hyper, block_out, inject))
            mx.eval(*outputs)
    return len(traced)


# -------------------------------------------------------------- hashed n-gram (PLE)

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def layer_multipliers(
    vocab_size: int, ngram_size: int, ple_layer_index: int, seed: int
) -> list[int]:
    """The odd hash multipliers of one PLE layer, derived as the reference does."""
    half_bound = max(1, (((1 << 63) - 1) // max(vocab_size, 1)) // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    return [
        2
        * (_splitmix64((base_seed + _SPLITMIX_GAMMA * (i + 1)) & _MASK64) % half_bound)
        + 1
        for i in range(ngram_size)
    ]


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    return all(value % d for d in range(3, math.isqrt(value) + 1, 2))


def _nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


class NGramHasher:
    """Row ids of the n-gram table for a token history, computed on the host as the
    reference computes them (int64 arithmetic that wraps, history reset at EOS)."""

    def __init__(self, args: TextArgs, ple_layer_index: int):
        self.ngram_size = args.ngram_size
        self.context_len = args.ngram_size - 1
        self.heads_per_ngram = args.heads_per_ngram
        self.ngram_heads = self.context_len * args.heads_per_ngram
        self.eos = args.eos_id
        sizes: list[int] = []
        offsets: list[int] = []
        total = 0
        for head in range(self.ngram_heads):
            global_head = ple_layer_index * self.ngram_heads + head
            size = _nth_prime_after(args.ngram_vocab_size_base - 1, global_head + 1)
            sizes.append(size)
            offsets.append(total)
            total += size
        divisor = args.make_ngram_vocab_size_divisible_by
        self.rows = -(-total // divisor) * divisor
        self.sizes: IntArray = np.array(sizes, dtype=np.int64)
        self.offsets: IntArray = np.array(offsets, dtype=np.int64)
        self.multipliers = layer_multipliers(
            args.vocab_size, args.ngram_size, ple_layer_index, args.seed
        )

    def check_buffers(
        self,
        multipliers: Sequence[int],
        vocab_sizes: Sequence[int],
        offsets: Sequence[int],
    ) -> None:
        """Raise if the checkpoint's stored hash buffers differ from the derived ones (a
        wrong seed or table layout gives plausible but wrong embeddings)."""
        if (
            list(multipliers) != self.multipliers
            or list(vocab_sizes) != self.sizes.tolist()
            or list(offsets) != self.offsets.tolist()
        ):
            raise ValueError(
                "qwen4_exp: the checkpoint's n-gram hash buffers do not match the ones "
                "derived from the config (seed, vocabulary sizes)"
            )

    def _shift(self, ids: IntArray, shift: int) -> IntArray:
        """Shift right by ``shift`` without reaching back past an EOS."""
        if shift == 0:
            return ids
        batch, length = np.size(ids, 0), np.size(ids, 1)
        positions = np.arange(length, dtype=np.int64)
        eos_positions = np.where(np.equal(ids, self.eos), positions[None], -1)
        previous_eos = np.concatenate(
            [
                np.full((batch, 1), -1, dtype=np.int64),
                np.maximum.accumulate(eos_positions, axis=1)[:, :-1],
            ],
            axis=1,
        )
        in_segment = positions[None] - (previous_eos + 1)
        source = positions - shift
        gather = np.broadcast_to(np.maximum(source, 0)[None], (batch, length))
        shifted = np.take_along_axis(ids, gather, axis=1)
        valid = (in_segment >= shift) & (source[None] >= 0)
        return np.where(valid, shifted, np.int64(self.eos))

    def __call__(self, history: IntArray) -> IntArray:
        """(B, T) token history -> (B, T, ngram_heads) row ids."""
        shifted = [self._shift(history, s) for s in range(self.ngram_size)]
        blocks: list[IntArray] = []
        with np.errstate(over="ignore"):
            for ngram in range(2, self.ngram_size + 1):
                lo = (ngram - 2) * self.heads_per_ngram
                hi = lo + self.heads_per_ngram
                mixed: IntArray = shifted[0] * np.int64(self.multipliers[0])
                for position in range(1, ngram):
                    term: IntArray = shifted[position] * np.int64(
                        self.multipliers[position]
                    )
                    mixed = np.bitwise_xor(mixed, term)
                row_ids: IntArray = (
                    np.expand_dims(mixed, -1) % self.sizes[lo:hi] + self.offsets[lo:hi]
                )
                blocks.append(row_ids)
        return np.concatenate(blocks, axis=-1)


_SHARD_KEY = re.compile(
    r"^(?P<prefix>.*\.ple\.ple_embedding\.ngram_embedding)\.(?:shards\.|shard_)?"
    r"(?P<shard>\d+)\.(?P<name>weight|scales|biases)$"
)
_FLOAT_DTYPES: dict[str, np.dtype[np.generic]] = {
    "BF16": np.dtype("<u2"),
    "F16": np.dtype("<f2"),
    "F32": np.dtype("<f4"),
}


def _to_float32(raw: npt.NDArray[np.generic], dtype: str) -> FloatArray:
    if dtype == "BF16":
        bits = raw.astype(np.uint32) << np.uint32(16)
        return bits.view(np.float32)
    return raw.astype(np.float32)


# MTPLX packs (e.g. Youssofal/Qwen4-35B-A3B-MTPLX-*) keep the whole table out of the index,
# in this file, as one quantised tensor ``ngram.{weight,scales,biases}`` (rows of all heads,
# in head order, the layout the shards concatenate to)
_NGRAM_FILE = "ngram-table.safetensors"


def _ngram_tensors(model_path: Path) -> tuple[dict[str, str], dict[str, str]]:
    """The checkpoint's tensors by key (key -> file), with an MTPLX pack's separate n-gram
    file listed under the key layout of the model's one PLE layer; and, for those keys,
    the tensor's name inside its file (key -> stored name)."""
    weight_map = dict(
        cast(
            dict[str, str],
            json.loads((model_path / "model.safetensors.index.json").read_text())[
                "weight_map"
            ],
        )
    )
    stored_names: dict[str, str] = {}
    if (model_path / _NGRAM_FILE).exists() and not any(
        _SHARD_KEY.match(key) for key in weight_map
    ):
        config = cast(
            dict[str, object], json.loads((model_path / "config.json").read_text())
        )
        text = cast(dict[str, object], config.get("text_config", config))
        layer_ids = cast(list[int], text.get("ple_layer_ids", []))
        if len(layer_ids) != 1:
            raise ValueError(
                f"qwen4_exp: {_NGRAM_FILE} holds one table but the model has "
                f"{len(layer_ids)} PLE layers"
            )
        prefix = (
            f"language_model.model.layers.{layer_ids[0] - 1}"
            ".ple.ple_embedding.ngram_embedding"
        )
        for name in ("weight", "scales", "biases"):
            weight_map[f"{prefix}.0.{name}"] = _NGRAM_FILE
            stored_names[f"{prefix}.0.{name}"] = f"ngram.{name}"
    return weight_map, stored_names


def ngram_table_prefixes(model_path: Path) -> list[str]:
    """The key prefix of each n-gram table in the checkpoint at ``model_path``."""
    return sorted(
        {
            match["prefix"]
            for key in _ngram_tensors(model_path)[0]
            if (match := _SHARD_KEY.match(key)) is not None
            and not key.startswith("mtp.")
        }
    )


# Read-ahead of the n-gram rows' pages (EXO_NGRAM_READAHEAD, on unless 0). Read through the
# memory map, a row that is not in the page cache is a page fault, and the faults come one
# after another: a 2,048-token prefill chunk reads some 25,000 rows from all over the table.
# On the PLE rank, next to the model, the page cache holds a small part of the 23 GB oQ8e
# table (about 15 %), so that took about 2 s a chunk. Reading the rows' pages first, one
# byte of each from many threads, keeps many reads in flight: about 0.2 s. The rows are
# then read from the map as before, so they are the same bytes (after strata-mlx's
# PleTable._ahead). _READAHEAD_FROM: the fewest unique row ids in one call that are read
# ahead. It takes in decode, whose step reads 16 ids a token (48 for an MTP verify): on
# node 1, cold random rows of the packed oQ8e table took 4.0 ms (16) and 12.2 ms (48)
# read one fault after another, against 0.45 ms and 0.85 ms read ahead first. Rows
# already in the page cache pay the read-ahead for nothing: 0.17 ms and 0.36 ms, against
# 0.02-0.03 ms without it. With the default prewarm, a node whose page cache holds the
# whole table pays that on every decode step, not only on an immediate repeat; that is
# taken against the 4-11 ms a cold step saves. Reading a page's byte brings in
# that page only (no read-around for these scattered reads), so the page cache holds
# what the rows' own reads would have brought in. _READAHEAD_THREADS: the reads in
# flight.
_READAHEAD_FROM = 16
_READAHEAD_THREADS = 32
_PAGE_BYTES = os.sysconf("SC_PAGE_SIZE")


class _PageReader:
    """Brings the pages holding given rows of memory-mapped arrays into the page cache,
    many reads at a time, so that reading the rows through the maps doesn't fault on
    them one by one. Reads only: the arrays' bytes are untouched."""

    def __init__(self, threads: int):
        self._threads = max(1, threads)
        self._pool: ThreadPoolExecutor | None = None
        self._fds: dict[str, int] = {}
        # A chunk's rows are read by _RowsAhead's thread, others by the caller's
        self._opening = threading.Lock()

    def _fd(self, file_name: str) -> int:
        with self._opening:
            fd = self._fds.get(file_name)
            if fd is None:
                fd = os.open(file_name, os.O_RDONLY)
                self._fds[file_name] = fd
            return fd

    def __call__(
        self, parts: Sequence[tuple[npt.NDArray[np.generic], IntArray]]
    ) -> None:
        """Read the pages of rows ``rows`` (row indices) of each memory-mapped array of
        ``parts`` (C-contiguous along the rows)."""
        reads: list[tuple[int, int]] = []
        for array, rows in parts:
            if not isinstance(array, np.memmap) or not len(rows):
                continue
            stride = int(array.strides[0])
            start: IntArray = np.int64(array.offset) + rows * np.int64(stride)
            first = start // _PAGE_BYTES
            last = (start + stride - 1) // _PAGE_BYTES
            # every page a row spans: its first and last, and any between
            span = np.arange((stride - 1) // _PAGE_BYTES + 2, dtype=np.int64)
            pages = np.unique(np.minimum(first[:, None] + span[None], last[:, None]))
            fd = self._fd(cast(str, array.filename))
            reads.extend(
                (fd, offset)
                for offset in cast(list[int], (pages * _PAGE_BYTES).tolist())
            )
        if not reads:
            return
        # the arrays of one file (a shard's weight, scales and biases) can share pages
        reads = list(dict.fromkeys(reads))
        with self._opening:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(
                    self._threads, thread_name_prefix="ngram-readahead"
                )
            pool = self._pool

        def read(some: list[tuple[int, int]]) -> None:
            for fd, offset in some:
                os.pread(fd, 1, offset)

        workers = min(self._threads, len(reads))
        list(pool.map(read, [reads[i::workers] for i in range(workers)]))

    def __del__(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False)
        for fd in self._fds.values():
            os.close(fd)


@dataclass(frozen=True)
class _TableShard:
    weight: npt.NDArray[np.generic]
    weight_dtype: str
    scales: npt.NDArray[np.generic] | None
    biases: npt.NDArray[np.generic] | None
    scale_dtype: str


class NGramTable:
    """The n-gram table, left in the checkpoint's safetensors files and read row by row
    through memory maps. Takes 2/4/8-bit affine shards (with scales and biases) or
    unquantised BF16/F16/F32 shards."""

    def __init__(self, model_path: Path, prefix: str, width: int):
        self.width = width
        weight_map, stored_names = _ngram_tensors(model_path)
        found: dict[int, dict[str, str]] = {}
        for key in weight_map:
            match = _SHARD_KEY.match(key)
            if match is not None and match["prefix"] == prefix:
                found.setdefault(int(match["shard"]), {})[match["name"]] = key
        if not found or sorted(found) != list(range(len(found))):
            raise ValueError(f"qwen4_exp: no complete n-gram table under {prefix}")
        headers: dict[str, tuple[int, dict[str, dict[str, object]]]] = {}

        def memmap(key: str) -> tuple[npt.NDArray[np.generic], str]:
            file_name = weight_map[key]
            if file_name not in headers:
                with open(model_path / file_name, "rb") as fh:
                    length = cast(int, struct.unpack("<Q", fh.read(8))[0])
                    header = cast(
                        dict[str, dict[str, object]], json.loads(fh.read(length))
                    )
                headers[file_name] = (8 + length, header)
            base, header = headers[file_name]
            info = header[stored_names.get(key, key)]
            dtype_name = cast(str, info["dtype"])
            if dtype_name == "U32":
                dtype = np.dtype("<u4")
            elif dtype_name in _FLOAT_DTYPES:
                dtype = _FLOAT_DTYPES[dtype_name]
            else:
                raise ValueError(
                    f"qwen4_exp: n-gram tensor {key} has dtype {dtype_name}"
                )
            start = cast(list[int], info["data_offsets"])[0]
            shape = tuple(cast(list[int], info["shape"]))
            array = cast(
                npt.NDArray[np.generic],
                np.memmap(
                    model_path / file_name,
                    dtype=dtype,
                    mode="r",
                    offset=base + start,
                    shape=shape,
                ),
            )
            return array, dtype_name

        self.shards: list[_TableShard] = []
        starts = [0]
        for shard in range(len(found)):
            names = found[shard]
            weight, weight_dtype = memmap(names["weight"])
            scales = biases = None
            scale_dtype = ""
            if weight_dtype == "U32":
                if "scales" not in names or "biases" not in names:
                    raise ValueError("qwen4_exp: quantised n-gram shards need biases")
                scales, scale_dtype = memmap(names["scales"])
                biases, _ = memmap(names["biases"])
            self.shards.append(
                _TableShard(weight, weight_dtype, scales, biases, scale_dtype)
            )
            starts.append(starts[-1] + int(np.size(weight, 0)))
        if f"{prefix}.weight_scale" in weight_map:
            # oMLX's oQ conversions store a scalar multiplier for the whole table; only
            # a scale of exactly 1 (what they write) leaves the rows as they are
            raw, dtype_name = memmap(f"{prefix}.weight_scale")
            if dtype_name not in _FLOAT_DTYPES or not np.array_equal(
                _to_float32(raw, dtype_name), np.ones(np.shape(raw), np.float32)
            ):
                raise ValueError(
                    "qwen4_exp: an n-gram weight_scale other than 1 is not supported"
                )
        self.starts: IntArray = np.array(starts, dtype=np.int64)
        self.rows = starts[-1]
        first = self.shards[0]
        if first.weight_dtype == "U32":
            assert first.scales is not None
            self.bits = int(np.size(first.weight, 1)) * 32 // width
            self.group_size = width // int(np.size(first.scales, 1))
            if self.bits not in (2, 4, 8) or width % self.group_size:
                raise ValueError(
                    f"qwen4_exp: unsupported n-gram quantisation ({self.bits} bits)"
                )
        else:
            self.bits = 0
            self.group_size = 0
            if np.size(first.weight, 1) != width:
                raise ValueError("qwen4_exp: the n-gram table width does not match")
        self.files = sorted(
            {
                model_path / weight_map[key]
                for names in found.values()
                for key in names.values()
            }
        )
        self._packed: npt.NDArray[np.uint8] | None = None
        self._words = 0
        self._groups = 0
        self._scale_numpy: np.dtype[np.generic] = np.dtype("<u2")
        self._stats = os.environ.get("EXO_NGRAM_STATS", "0") == "1"
        self._readahead = (
            _PageReader(_READAHEAD_THREADS)
            if os.environ.get("EXO_NGRAM_READAHEAD", "1").strip() != "0"
            else None
        )
        if self.bits:
            self._words = int(np.size(first.weight, 1))
            self._groups = width // self.group_size
            self._scale_numpy = cast(npt.NDArray[np.generic], first.scales).dtype
            if _env_flag("EXO_NGRAM_PACKED"):
                self._packed = self._open_packed(packed_table_path(model_path, prefix))
                if self._packed is not None:
                    self.files = [packed_table_path(model_path, prefix)]

    @property
    def row_bytes(self) -> int:
        """Bytes of one quantised row in the packed layout: its weight words, then its
        scales, then its biases."""
        return 4 * self._words + 2 * self._groups * self._scale_numpy.itemsize

    def _open_packed(self, path: Path) -> npt.NDArray[np.uint8] | None:
        """The packed copy at ``path``, or None (with a warning: the rows are then read
        from the checkpoint's files) when it is missing or doesn't fit these files."""
        meta_path = path.with_suffix(".json")
        if not path.exists() or not meta_path.exists():
            _warn_unpacked(path, "it is missing")
            return None
        meta = cast(dict[str, object], json.loads(meta_path.read_text()))
        expected = {
            "rows": self.rows,
            "row_bytes": self.row_bytes,
            "starts": cast(list[int], self.starts.tolist()),
        }
        if any(meta.get(key) != value for key, value in expected.items()):
            _warn_unpacked(path, "it does not match this checkpoint")
            return None
        if meta.get("sources") != _source_fingerprint(self.files):
            _warn_unpacked(
                path,
                "it was packed from other checkpoint files (changed, replaced or "
                "re-downloaded since)",
            )
            return None
        if path.stat().st_size != self.rows * self.row_bytes:
            _warn_unpacked(path, "it is truncated")
            return None
        return cast(
            npt.NDArray[np.uint8],
            np.memmap(
                path, dtype=np.uint8, mode="r", shape=(self.rows, self.row_bytes)
            ),
        )

    def prewarm(self) -> None:
        """Read the table's files once so that row reads hit the page cache (a cold row
        is a random disk read)."""
        buffer = bytearray(64 << 20)
        for file in self.files:
            with open(file, "rb", buffering=0) as fh:
                while fh.readinto(buffer):
                    pass

    def _row_parts(
        self, rows: IntArray
    ) -> list[tuple[npt.NDArray[np.generic], IntArray]]:
        """The mapped arrays holding the sorted global row ids ``rows``, each with the
        rows of it they are."""
        if self._packed is not None:
            return [(self._packed, rows)]
        parts: list[tuple[npt.NDArray[np.generic], IntArray]] = []
        shard_of = np.searchsorted(self.starts, rows, side="right") - 1
        starts = cast(list[int], self.starts.tolist())
        for shard in cast(list[int], np.unique(shard_of).tolist()):
            local: IntArray = rows[np.equal(shard_of, shard)] - np.int64(starts[shard])
            table = self.shards[shard]
            parts.extend(
                (array, local)
                for array in (table.weight, table.scales, table.biases)
                if array is not None
            )
        return parts

    def read_ahead(self, rows: IntArray) -> None:
        """Bring the pages of the sorted global row ids ``rows`` into the page cache, many
        at a time (see _PageReader): unless read-ahead is off or the rows are too few."""
        if self._readahead is None or len(rows) < _READAHEAD_FROM:
            return
        self._readahead(self._row_parts(rows))

    def read_raw(
        self, rows: IntArray
    ) -> tuple[
        npt.NDArray[np.uint32], npt.NDArray[np.generic], npt.NDArray[np.generic]
    ]:
        """The quantised rows ``rows`` (sorted global row ids) as stored: weight words,
        scales and biases, from the packed copy when it is open."""
        if self._packed is not None:
            block = np.asarray(self._packed[rows])
            w_end = 4 * self._words
            s_end = w_end + self._groups * self._scale_numpy.itemsize
            weight = np.ascontiguousarray(block[:, :w_end]).view(np.uint32)
            scales = np.ascontiguousarray(block[:, w_end:s_end]).view(self._scale_numpy)
            biases = np.ascontiguousarray(block[:, s_end:]).view(self._scale_numpy)
            return weight, scales, biases
        weight = np.empty((len(rows), self._words), dtype=np.uint32)
        scales = np.empty((len(rows), self._groups), dtype=self._scale_numpy)
        biases = np.empty((len(rows), self._groups), dtype=self._scale_numpy)
        shard_of = np.searchsorted(self.starts, rows, side="right") - 1
        starts = cast(list[int], self.starts.tolist())
        for shard in cast(list[int], np.unique(shard_of).tolist()):
            selected = np.flatnonzero(np.equal(shard_of, shard))
            local: IntArray = np.take(rows, selected) - np.int64(starts[shard])
            table = self.shards[shard]
            assert table.scales is not None and table.biases is not None
            weight[selected] = table.weight[local]
            scales[selected] = table.scales[local]
            biases[selected] = table.biases[local]
        return weight, scales, biases

    def _dequantize_raw(
        self,
        weight: npt.NDArray[np.uint32],
        scales: npt.NDArray[np.generic],
        biases: npt.NDArray[np.generic],
    ) -> FloatArray:
        scale_dtype = self.shards[0].scale_dtype
        per_word = 32 // self.bits
        shifts = (self.bits * np.arange(per_word, dtype=np.uint32))[None, None]
        mask = np.uint32((1 << self.bits) - 1)
        values = (weight.astype(np.uint32)[..., None] >> shifts) & mask
        values = values.reshape(len(weight), -1, self.group_size).astype(np.float32)
        scale = _to_float32(scales, scale_dtype)
        bias = _to_float32(biases, scale_dtype)
        return (values * scale[..., None] + bias[..., None]).reshape(len(weight), -1)

    def _dequantize(self, shard: _TableShard, rows: IntArray) -> FloatArray:
        weight = np.asarray(shard.weight[rows])
        if shard.weight_dtype != "U32":
            return _to_float32(weight, shard.weight_dtype)
        assert shard.scales is not None and shard.biases is not None
        return self._dequantize_raw(
            cast(npt.NDArray[np.uint32], weight),
            np.asarray(shard.scales[rows]),
            np.asarray(shard.biases[rows]),
        )

    def __call__(self, ids: IntArray) -> FloatArray:
        """Rows (n, width) in float32 of the row ids ``ids`` (n,)."""
        began = time.perf_counter()
        unique, inverse = np.unique(ids, return_inverse=True)
        self.read_ahead(unique)
        ahead = time.perf_counter()
        if not self.bits:
            out = np.empty((len(unique), self.width), dtype=np.float32)
            shard_of = np.searchsorted(self.starts, unique, side="right") - 1
            starts = cast(list[int], self.starts.tolist())
            for shard in cast(list[int], np.unique(shard_of).tolist()):
                selected = np.flatnonzero(np.equal(shard_of, shard))
                local: IntArray = np.take(unique, selected) - np.int64(starts[shard])
                out[selected] = self._dequantize(self.shards[shard], local)
            return out[inverse]
        raw = self.read_raw(unique)
        read = time.perf_counter()
        out = self._dequantize_raw(*raw)
        if self._stats and len(ids) >= 256:
            from exo.worker.runner.bootstrap import logger

            logger.info(
                f"n-gram rows: {len(ids)} ids, {len(unique)} unique, read "
                f"{1000 * (read - began):.1f} ms (ahead {1000 * (ahead - began):.1f} "
                f"ms), total "
                f"{1000 * (time.perf_counter() - began):.1f} ms"
            )
        return out[inverse]


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in ("1", "true", "yes")


_PACKED_ROOT = Path.home() / ".exo" / "ngram"


def _warn_unpacked(path: Path, why: str) -> None:
    """EXO_NGRAM_PACKED is set but the packed copy at ``path`` can't be used: the rows
    are read from the checkpoint's files (correct, a few percent slower prefill)."""
    from exo.worker.runner.bootstrap import logger

    logger.warning(
        f"qwen4_exp: EXO_NGRAM_PACKED is set but {path} can't be used ({why}): reading "
        "the n-gram table from the checkpoint's files; scripts/pack_ngram_table.py "
        "writes the packed copy"
    )


def packed_table_path(model_path: Path, prefix: str) -> Path:
    """Where scripts/pack_ngram_table.py writes the row-interleaved copy of the table under
    ``prefix`` of the checkpoint at ``model_path``."""
    layer = re.search(r"layers\.(\d+)\.", prefix)
    return _PACKED_ROOT / model_path.name / f"layer{layer[1] if layer else 0}.packed"


def _source_fingerprint(files: Sequence[Path]) -> list[dict[str, object]]:
    """Name, size and modification time (whole seconds, which copies keep) of the
    checkpoint files a packed table was made from: a packed copy of files that have
    changed since must not be read in their place."""
    return [
        {"name": file.name, "size": stat.st_size, "mtime": int(stat.st_mtime)}
        for file in sorted(files)
        for stat in [file.stat()]
    ]


def write_packed_table(
    table: "NGramTable", path: Path, chunk_rows: int = 1 << 20
) -> None:
    """Write ``table``'s quantised rows interleaved (weight words, scales, biases of each
    row together, NGramTable.row_bytes a row) to ``path``, with its metadata next to it,
    so that a row read touches one page instead of three."""
    if not table.bits:
        raise ValueError("qwen4_exp: only quantised n-gram tables are packed")
    if table._packed is not None:  # pyright: ignore[reportPrivateUsage]
        raise ValueError(
            "qwen4_exp: pack from the checkpoint's tensors, not a packed copy"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    digest = hashlib.sha256()
    with open(partial, "wb") as fh:
        for start in range(0, table.rows, chunk_rows):
            rows: IntArray = np.arange(
                start, min(start + chunk_rows, table.rows), dtype=np.int64
            )
            weight, scales, biases = table.read_raw(rows)
            block = np.concatenate(
                [
                    weight.view(np.uint8).reshape(len(rows), -1),
                    np.ascontiguousarray(scales).view(np.uint8).reshape(len(rows), -1),
                    np.ascontiguousarray(biases).view(np.uint8).reshape(len(rows), -1),
                ],
                axis=1,
            )
            data = block.tobytes()
            digest.update(data)
            fh.write(data)
    meta = {
        "rows": table.rows,
        "row_bytes": table.row_bytes,
        "starts": cast(list[int], table.starts.tolist()),
        "sources": _source_fingerprint(table.files),
        "sha256": digest.hexdigest(),  # of the packed file, for an offline check
    }
    path.with_suffix(".json").write_text(json.dumps(meta))
    partial.rename(path)


class NGramEmbedding(nn.Module):
    """The hashed n-gram embedding: row ids from the hasher, rows from the table."""

    def __init__(self, args: TextArgs, ple_layer_index: int):
        super().__init__()
        self.ple_layer_index = ple_layer_index
        self.hasher = NGramHasher(args, ple_layer_index)
        self.width = args.ple_dim // self.hasher.ngram_heads
        self._table: NGramTable | None = None

    @property
    def table(self) -> NGramTable | None:
        return self._table

    def attach(self, table: NGramTable) -> None:
        # The table's rows are the heads' tables back to back, padded to a multiple of
        # make_ngram_vocab_size_divisible_by (the official and Qwen3.8 mlx-community
        # layouts) or not (mlx-community's Qwen4 MoE conversions: one shard per head, of
        # exactly its size). Row ids never reach the padding.
        unpadded = cast(int, self.hasher.sizes.sum())
        if table.rows not in (self.hasher.rows, unpadded) or table.width != self.width:
            raise ValueError(
                f"qwen4_exp: the n-gram table has {table.rows} rows of width "
                f"{table.width}, the config gives {self.hasher.rows} of {self.width}"
            )
        if table.rows == unpadded and table.starts[:-1].tolist() != (
            self.hasher.offsets.tolist()
        ):
            # One shard per head: each must start at its head's offset
            raise ValueError(
                f"qwen4_exp: the n-gram table's shards start at "
                f"{table.starts[:-1].tolist()}, the heads at "
                f"{self.hasher.offsets.tolist()}"
            )
        self._table = table

    def rows(
        self, ids: IntArray, dtype: mx.Dtype, read: FloatArray | None = None
    ) -> mx.array:
        """Embeddings (..., ple_embed_dim) of row ids (..., ngram_heads). ``read``: the
        table's rows of these ids, when they have been read already."""
        if self._table is None:
            raise RuntimeError(
                "qwen4_exp: the n-gram table is not attached "
                "(Model.attach_ngram_table after loading)"
            )
        rows = self._table(ids.reshape(-1)) if read is None else read
        shape = [np.size(ids, axis) for axis in range(ids.ndim)]
        shape[-1] *= self.width
        return mx.array(rows).reshape(*shape).astype(dtype)


def _log_failed_read(read: "Future[FloatArray]") -> None:
    """Log the error of a read whose rows nobody asked for."""
    if not read.cancelled() and (error := read.exception()) is not None:
        from exo.worker.runner.bootstrap import logger

        logger.opt(exception=error).warning(
            "Reading the n-gram rows of a prefill chunk that was not used failed"
        )


@final
class _RowsAhead:
    """Reads the table rows of a prompt's next prefill chunk on a helper thread, while the
    GPU works on the chunk before it (EXO_NGRAM_PREFETCH, on unless 0). Without it the GPU
    of the PLE stage has nothing to do while they are read: 0.12 s a chunk of 2,048 tokens
    on code and 0.20 s on prose (Qwen4-35B-A3B, packed oQ8e table, M4).

    The rows are used only for a call that asks for the same row ids (or for the first of
    them, when a chunk ends early at a checkpoint); any other call reads its own. One chunk
    at most is read ahead, so at most one chunk's rows are held. An error of the read is
    raised by the call that needs the rows."""

    def __init__(
        self,
        embedding: NGramEmbedding,
        reader: ThreadPoolExecutor,
        tokens: IntArray,
        chunk: int,
    ):
        self._hasher = embedding.hasher
        self._table = embedding.table
        self._reader = reader
        self._tokens = tokens
        self._chunk = chunk
        self._position = 0
        self._pending: tuple[IntArray, Future[FloatArray]] | None = None

    def take(self, row_ids: IntArray) -> FloatArray | None:
        """The rows of ``row_ids`` (1, L, heads) if they are what was read ahead (waiting
        for the rest of the read), else None."""
        if self._pending is None:
            return None
        ahead, read = self._pending
        if not np.array_equal(ahead[:, : np.size(row_ids, 1)], row_ids):
            self.drop()
            return None
        self._pending = None
        return read.result()[: np.size(row_ids)]

    def read_next(self, ids: IntArray, context: IntArray) -> None:
        """Start reading the rows of the chunk after the tokens ``ids`` (1, L), which the
        model is running now; ``context`` (1, context_len) are the tokens that end there."""
        end = self._position + np.size(ids)
        if not np.array_equal(self._tokens[self._position : end], ids.reshape(-1)):
            return  # not the prompt's next tokens: leave the reading to the calls
        self._position = end
        upcoming = self._tokens[end : end + self._chunk]
        if self._table is None or not len(upcoming):
            return
        history = np.concatenate([context, upcoming[None]], axis=1)
        row_ids = self._hasher(history)[:, -len(upcoming) :]
        self.drop()
        self._pending = (
            row_ids,
            self._reader.submit(self._table, row_ids.reshape(-1)),
        )

    def drop(self) -> None:
        """Forget what was read ahead, without waiting for a read under way."""
        if self._pending is not None:
            _, read = self._pending
            self._pending = None
            if not read.cancel():
                read.add_done_callback(_log_failed_read)


# The PLE layer's cache entries, after the Gated DeltaNet's (0: conv state, 1: state)
_PLE_CONV = 2
_PLE_CONTEXT = 3


class PLELayer(nn.Module):
    """Adds the hashed n-gram features of each token to the residual streams."""

    def __init__(self, args: TextArgs, ple_layer_index: int):
        super().__init__()
        self.hidden_size = args.hidden_size
        self.hc_count = args.hc_count
        hc_dims = self.hidden_size * self.hc_count
        self.ple_embedding = NGramEmbedding(args, ple_layer_index)
        self.state_len = (args.ple_conv_kernel_size - 1) * args.ngram_size
        self.key_proj = nn.Linear(args.ple_dim, hc_dims, bias=False)
        self.value_proj = nn.Linear(args.ple_dim, self.hidden_size, bias=False)
        eps = args.rms_norm_eps
        self.norm_key = ZeroCenteredRMSNorm(hc_dims, eps, group_size=self.hidden_size)
        self.norm_query = ZeroCenteredRMSNorm(hc_dims, eps, group_size=self.hidden_size)
        self.norm_conv = ZeroCenteredRMSNorm(hc_dims, eps, group_size=self.hidden_size)
        self.conv1d = nn.Conv1d(
            hc_dims,
            hc_dims,
            kernel_size=args.ple_conv_kernel_size,
            dilation=args.ngram_size,
            groups=hc_dims,
            bias=False,
        )
        self._ahead: _RowsAhead | None = None
        # One thread: a read left over from a cancelled prompt ends before the next starts
        self._ahead_reader: ThreadPoolExecutor | None = None

    def announce_prompt(self, tokens: IntArray, chunk: int) -> None:
        """Prefill is about to read ``tokens`` in chunks of up to ``chunk`` tokens: from
        the second chunk on, their rows are read ahead (_RowsAhead)."""
        self.forget_prompt()
        if self._ahead_reader is None:
            self._ahead_reader = ThreadPoolExecutor(
                1, thread_name_prefix="ngram-prefetch"
            )
        self._ahead = _RowsAhead(self.ple_embedding, self._ahead_reader, tokens, chunk)

    def forget_prompt(self) -> None:
        """The announced prompt has been read, or won't be."""
        if self._ahead is not None:
            self._ahead.drop()
            self._ahead = None

    def _ngram_ids(self, ids: IntArray, cache: ArraysCache | None) -> IntArray:
        """Row ids (B, L, heads) of the tokens ``ids`` (B, L), after the cached context."""
        hasher = self.ple_embedding.hasher
        batch = int(np.size(ids, 0))
        context = (
            cast(mx.array | None, cache[_PLE_CONTEXT]) if cache is not None else None
        )
        if context is not None:
            previous = np.array(context, dtype=np.int64)
        else:
            previous = np.full((batch, hasher.context_len), hasher.eos, dtype=np.int64)
        history = np.concatenate([previous, ids], axis=1)
        if cache is not None:
            cache[_PLE_CONTEXT] = mx.array(history[:, -hasher.context_len :])
            rows = int(np.size(ids, 1))
            undo = _spec_undo(cache, rows)
            if undo is not None:  # the context after each row but the last
                end = int(np.size(history, 1)) - rows
                undo[_PLE_CONTEXT] = [
                    mx.array(history[:, : end + i + 1][:, -hasher.context_len :])
                    for i in range(rows - 1)
                ]
        return hasher(history)[:, -ids.shape[1] :]

    def _short_conv(self, x: mx.array, cache: ArraysCache | None) -> mx.array:
        state = cast(mx.array | None, cache[_PLE_CONV]) if cache is not None else None
        if state is None:
            state = mx.zeros((x.shape[0], self.state_len, x.shape[-1]), dtype=x.dtype)
        conv_input = mx.concatenate([state, x], axis=1)
        if cache is not None:
            cache[_PLE_CONV] = mx.contiguous(conv_input[:, -self.state_len :])
            rows = int(x.shape[1])
            undo = _spec_undo(cache, rows)
            if undo is not None:  # the conv state after each row but the last
                undo[_PLE_CONV] = [
                    mx.contiguous(conv_input[:, i + 1 : i + 1 + self.state_len])
                    for i in range(rows - 1)
                ]
        return nn.silu(self.conv1d(conv_input))

    def __call__(
        self, hyper: mx.array, ids: IntArray, cache: ArraysCache | None
    ) -> mx.array:
        batch, length, _ = hyper.shape
        streams = (batch, length, self.hc_count, self.hidden_size)
        row_ids = self._ngram_ids(ids, cache)
        ahead = self._ahead if cache is not None else None
        embedding = self.ple_embedding.rows(
            row_ids, hyper.dtype, None if ahead is None else ahead.take(row_ids)
        )
        if ahead is not None and cache is not None:
            ahead.read_next(ids, np.array(cache[_PLE_CONTEXT], dtype=np.int64))
        key = self.norm_key(self.key_proj(embedding)).reshape(*streams)
        value = self.value_proj(embedding)
        query = self.norm_query(hyper).reshape(*streams)
        gate = (key * query).sum(axis=-1, keepdims=True) / math.sqrt(self.hidden_size)
        gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
        gated = (mx.sigmoid(gate) * value[..., None, :]).reshape(*hyper.shape)
        return gated + self._short_conv(self.norm_conv(gated), cache)


# -------------------------------------------------------------------------- attention

# MLX has no fused attention kernel for head_dim 256 with a mask and more than two queries,
# so prefill materializes (heads x new tokens x keys) scores, plus the indexer's scores and
# masks of the same shape. At long context that is many GB per layer: a 2048-token chunk
# over 67K keys exhausted the GPU of a 48 GB Mac holding 21 layers. Prefill therefore attends
# in slices of query rows sized to about EXO_ATTN_SLICE_BYTES (see attention_slices), for
# the peak memory and a little time: at 90K keys, 2.65 s per layer with 256 MiB slices,
# 1.32 s with 1 GiB, 0.87 s with 2 GiB, against peaks of 0.94 / 1.04 / 1.42 GiB.
# At 32K keys on an M4 (Qwen4-35B-A3B): 0.61 s with 1 GiB, 0.55 s with 2 GiB, 0.53 s with
# 4 GiB, against peaks of 0.21 / 0.31 / 0.51 GB above the cache.
_ATTN_SLICE_BYTES = int(os.environ.get("EXO_ATTN_SLICE_BYTES", str(1 << 31)))
# Bytes per (query, key) pair: bf16 scores and the float32 softmax over 24 heads, the
# indexer's float32 block scores, and the boolean masks.
_BYTES_PER_QUERY_KEY = 160
# MLX (0.33.0) attends with its vector kernels for up to this many query rows, and those keep
# partial sums in the queries' 16 bits; more rows get the matrix kernel, with 32-bit sums.
_VECTOR_KERNEL_ROWS = 8
# The slices whose last few rows get the vector kernel, whatever EXO_ATTN_SLICE_BYTES is
_REFERENCE_SLICE_BYTES = 1 << 30


def attention_rows(length: int, kv_len: int, slice_bytes: int | None = None) -> int:
    """Query rows per attention slice for ``length`` new tokens against ``kv_len`` keys."""
    budget = _ATTN_SLICE_BYTES if slice_bytes is None else slice_bytes
    return max(16, min(length, budget // (_BYTES_PER_QUERY_KEY * kv_len)))


def attention_slices(length: int, kv_len: int) -> list[tuple[int, int]]:
    """The query rows [start, stop) of each attention slice for ``length`` new tokens
    against ``kv_len`` keys: slices of attention_rows, the last with what is left.

    MLX rounds a slice of up to _VECTOR_KERNEL_ROWS rows differently, so which rows end up
    in one must not depend on the slice size, or it would change the model's answers: they
    are always those that 1 GiB slices leave over (_REFERENCE_SLICE_BYTES), in a slice of
    their own. Other short leftovers join the slice before them."""
    left = length % attention_rows(length, kv_len, _REFERENCE_SLICE_BYTES)
    end = length - left if left <= _VECTOR_KERNEL_ROWS else length
    starts = list(range(0, end, attention_rows(length, kv_len)))
    if len(starts) > 1 and end - starts[-1] <= _VECTOR_KERNEL_ROWS:
        starts.pop()
    if end < length:
        starts.append(end)
    return list(zip(starts, [*starts[1:], length], strict=True))


# Sparse prefill, per query row: bytes per pooled block of the indexer's selection (float32
# scores of its heads and their sum, the visibility mask, the top-k partition), and copies
# of its gathered keys and values. Measured on an M4 (Qwen4-35B-A3B, 128k and 160k keys), a
# part's peak above the cache is about twice its gathered keys and values plus the
# selection (9.5-9.8 MB a row, against 4.2 MB of gathered keys and values)
_BYTES_PER_QUERY_BLOCK = 48
_GATHERED_COPIES = 2


def gathered_rows(
    length: int,
    n_blocks: int,
    row_keys: int,
    kv_heads: int,
    head_dim: int,
    itemsize: int,
    copies: int = _GATHERED_COPIES,
) -> int:
    """Query rows per part of sparse prefill (see _QSA_SPARSE_PREFILL) for ``length`` new
    tokens whose indexer scores ``n_blocks`` blocks and that attend to ``row_keys`` gathered
    keys each: the peak of a part (the indexer's selection and the copies of the gathered
    keys and values) comes to about EXO_QSA_SPARSE_PREFILL_BYTES. ``copies`` is 0 when the
    keys are read in place. The size of a part doesn't change its rows' selection."""
    per_row = (
        copies * 2 * kv_heads * row_keys * head_dim * itemsize
        + n_blocks * _BYTES_PER_QUERY_BLOCK
    )
    return max(1, min(length, _QSA_SPARSE_PREFILL_BYTES // per_row))


@functools.cache
def _log_sparse_prefill_once() -> None:
    from exo.worker.runner.bootstrap import logger

    logger.info(
        f"qwen4_exp: sparse prefill attention from {_QSA_SPARSE_PREFILL_FROM} keys, "
        f"in parts of {_QSA_SPARSE_PREFILL_BYTES / (1 << 20):.0f} MiB"
    )


@functools.cache
def _log_in_place_once() -> None:
    from exo.worker.runner.bootstrap import logger

    logger.info("qwen4_exp: sparse attention reads the selected keys in place")


@functools.cache
def _log_exact_prefill_once() -> None:
    from exo.worker.runner.bootstrap import logger

    logger.info(
        f"qwen4_exp: exact sparse prefill attention from {_QSA_EXACT_FROM} keys"
    )


class QSAKVCache(KVCache):
    """A KVCache that also keeps the indexer's raw keys (B, L, index_head_dim)."""

    def __init__(self) -> None:
        super().__init__()
        self.index_keys: mx.array | None = None
        # QSAIndexer.pooled_keys: the pooled, normed and rotated keys of complete blocks,
        # derived from index_keys, in float32 (what the indexer scores them in). A buffer
        # grown ``step`` blocks at a time, as the keys are: its first ``pooled_blocks``
        # blocks are set. ``pooled_from`` is the index_keys array they came from: if
        # index_keys is replaced from outside (a prefix-cache restore), they are rebuilt.
        self.pooled: mx.array | None = None
        self.pooled_blocks = 0
        self.pooled_from: mx.array | None = None

    def update_index(self, keys: mx.array) -> mx.array:
        """Store ``keys`` (B, S, D) at the current offset (the attention keys of the same
        tokens are stored after) and return the keys of every token so far."""
        previous, length = self.offset, keys.shape[1]
        step = self.step
        if self.index_keys is None or previous + length > self.index_keys.shape[1]:
            batch, _, dims = keys.shape
            grow = ((step + length - 1) // step) * step
            new = mx.zeros((batch, grow, dims), keys.dtype)
            if self.index_keys is not None:
                kept = self.index_keys[:, :previous]
                new = mx.concatenate([kept, new], axis=1)
            grown = self.pooled_from is not None and self.pooled_from is self.index_keys
            self.index_keys = new
            if grown:  # the same keys up to ``previous``: the pooled blocks still hold
                self.pooled_from = new
        self.index_keys[:, previous : previous + length] = keys
        return self.index_keys[:, : previous + length]

    def store_pooled(self, first: int, blocks: mx.array) -> mx.array:
        """Store ``blocks`` (B, n, D), the pooled keys of blocks ``first .. first + n - 1``,
        in the pooled buffer as float32 (exact for the indexer's bfloat16 keys), and
        return the pooled keys of blocks 0 .. first + n - 1. The blocks before ``first``
        must be set. They are written into the buffer rather than concatenated to its
        blocks, so a step that completes a block copies that block, not every block."""
        batch, count, dims = blocks.shape
        last = first + count
        pooled = self.pooled
        if pooled is None or last > pooled.shape[1]:
            step = self.step
            new = mx.zeros(
                (batch, ((step + count - 1) // step) * step, dims), mx.float32
            )
            if pooled is not None and first > 0:
                new = mx.concatenate([pooled[:, :first], new], axis=1)
            self.pooled = pooled = new
        pooled[:, first:last] = blocks.astype(mx.float32)
        self.pooled_blocks = last
        return pooled[:, :last]

    @property
    def nbytes(self) -> int:
        extra = 0 if self.index_keys is None else self.index_keys.nbytes
        extra += 0 if self.pooled is None else self.pooled.nbytes
        return super().nbytes + extra

    def to_quantized(self, group_size: int = 64, bits: int = 4) -> QuantizedKVCache:
        # A quantized cache would drop the indexer's keys and silently attend densely
        raise ValueError("Qwen Sparse Attention does not support a quantized KV cache")


class QSAIndexer(nn.Module):
    """Picks, per query, ``indexer_budget / compress_ratio`` blocks of
    ``compress_ratio`` keys. Returns the boolean mask of the keys each query attends to,
    or None while every query sees no more complete blocks than that (dense causal
    attention is then exact)."""

    def __init__(self, args: TextArgs, rotary_dims: int):
        super().__init__()
        self.n_heads = args.indexer_n_heads
        self.head_dim = args.indexer_head_dim
        self.ratio = args.indexer_compress_ratio
        self.block_topk = args.indexer_budget // self.ratio
        self.rotary_dims = rotary_dims
        self.rope_theta = args.rope_theta
        self.index_qk_proj = nn.Linear(
            args.hidden_size,
            (self.n_heads + args.indexer_kv_heads) * self.head_dim,
            bias=False,
        )
        self.q_layernorm = ZeroCenteredRMSNorm(self.head_dim, args.rms_norm_eps)
        self.k_layernorm = ZeroCenteredRMSNorm(self.head_dim, args.rms_norm_eps)

    def _rope(self, x: mx.array, offset: int = 0, scale: float = 1.0) -> mx.array:
        return mx.fast.rope(
            x,
            self.rotary_dims,
            traditional=False,
            base=self.rope_theta,
            scale=scale,
            offset=offset,
        )

    def _pool(self, raw_keys: mx.array, first: int, last: int) -> mx.array:
        """Blocks ``first .. last - 1`` of ``raw_keys``: mean-pooled in float32, normed,
        and rotated to the position of their first token (block i starts at i * ratio).
        (B, last - first, D)."""
        batch = raw_keys.shape[0]
        blocks = raw_keys[:, first * self.ratio : last * self.ratio].reshape(
            batch, last - first, self.ratio, self.head_dim
        )
        pooled = blocks.astype(mx.float32).mean(axis=2).astype(raw_keys.dtype)
        return self._rope(
            self.k_layernorm(pooled)[:, None], offset=first, scale=float(self.ratio)
        )[:, 0]

    def pooled_keys(
        self, raw_keys: mx.array, cache: QSAKVCache | None, offset: int
    ) -> mx.array:
        """The pooled keys of every complete block of ``raw_keys`` (B, n_blocks, D), in
        float32. With a cache, blocks pooled by earlier calls are kept and only new ones
        pooled: a block depends only on its own keys and index, so this equals pooling
        them all. Blocks that reach position ``offset`` or later (written by this call)
        are pooled again."""
        n_blocks = raw_keys.shape[1] // self.ratio
        if cache is None:
            return self._pool(raw_keys, 0, n_blocks).astype(mx.float32)
        if cache.pooled_from is not cache.index_keys:
            cache.pooled_blocks = 0
        cache.pooled_from = cache.index_keys
        keep = min(cache.pooled_blocks, offset // self.ratio, n_blocks)
        if cache.pooled is not None and keep == n_blocks:
            cache.pooled_blocks = n_blocks
            return cache.pooled[:, :n_blocks]
        return cache.store_pooled(keep, self._pool(raw_keys, keep, n_blocks))

    def _queries_and_keys(
        self, x: mx.array, cache: QSAKVCache | None
    ) -> tuple[mx.array, mx.array, int]:
        """(indexer queries (B, L, heads, D), every raw key so far (B, offset + L, D),
        offset), storing the new keys in the cache."""
        batch, length, _ = x.shape
        qk = self.index_qk_proj(x)
        split = self.n_heads * self.head_dim
        queries = qk[..., :split].reshape(batch, length, self.n_heads, self.head_dim)
        raw_keys = qk[..., split:].reshape(batch, length, self.head_dim)
        offset = 0
        if cache is not None:
            offset = cache.offset
            raw_keys = cache.update_index(raw_keys)
        return queries, raw_keys, offset

    def _block_scores(
        self, queries: mx.array, pooled: mx.array, offset: int
    ) -> mx.array:
        """Each query's score for every block (B, L, n_blocks), for queries (B, L, heads,
        D) at positions offset, offset + 1, ..."""
        queries = self.q_layernorm(queries).transpose(0, 2, 1, 3)
        queries = self._rope(queries, offset=offset)
        # pooled_keys gives float32 pooled keys, for which the cast is a no-op
        scores = queries.astype(mx.float32) @ pooled[:, None].astype(
            mx.float32
        ).swapaxes(-1, -2)
        return mx.maximum(scores, 0).sum(axis=1) / math.sqrt(self.head_dim)

    def _top_blocks(
        self, queries: mx.array, pooled: mx.array, offset: int
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        """(each query's top block indices, which of them it can see, its complete blocks,
        its position) for queries at positions offset, offset + 1, ..."""
        length = queries.shape[1]
        n_blocks = pooled.shape[1]
        scores = self._block_scores(queries, pooled, offset)

        # A query can pick the complete blocks that end at or before it
        positions = offset + mx.arange(length)
        complete = (positions + 1) // self.ratio
        visible = mx.arange(n_blocks)[None, None] < complete[None, :, None]
        visible = mx.broadcast_to(visible, scores.shape)
        scores = mx.where(visible, scores, -mx.inf)
        top = mx.argpartition(-scores, self.block_topk - 1, axis=-1)[
            ..., : self.block_topk
        ]
        picked = mx.take_along_axis(visible, top, axis=-1)
        return top, picked, complete, positions

    def select(self, x: mx.array, cache: QSAKVCache | None) -> mx.array | None:
        batch, length, _ = x.shape
        queries, raw_keys, offset = self._queries_and_keys(x, cache)
        kv_len = raw_keys.shape[1]
        n_blocks = kv_len // self.ratio
        if n_blocks <= self.block_topk:
            return None

        pooled = self.pooled_keys(raw_keys, cache, offset)
        top, picked, complete, positions = self._top_blocks(queries, pooled, offset)
        # Unpicked slots scatter to an extra column that is dropped
        keep = mx.put_along_axis(
            mx.zeros((batch, length, n_blocks + 1), dtype=mx.bool_),
            mx.where(picked, top, n_blocks),
            mx.array(True),
            axis=-1,
        )[..., :n_blocks]
        keep = mx.repeat(keep, self.ratio, axis=-1)
        rest = kv_len - n_blocks * self.ratio
        if rest:
            keep = mx.concatenate(
                [keep, mx.zeros((batch, length, rest), dtype=mx.bool_)], axis=-1
            )
        # The query's own incomplete block (up to and including itself) is always kept
        tokens = mx.arange(kv_len)
        own = (tokens[None] >= (complete * self.ratio)[:, None]) & (
            tokens[None] <= positions[:, None]
        )
        return (keep | own[None])[:, None]

    def select_rows(
        self, queries: mx.array, pooled: mx.array, start: int, kv_len: int
    ) -> mx.array | None:
        """The mask (B, 1, rows, kv_len) for the indexer queries ``queries`` (B, rows,
        heads, dim, not yet normed) at positions ``start ...``, over the first ``kv_len``
        keys (those the rows can see; later keys are masked for them anyway), given the
        pooled keys of at least the complete blocks among them. None while every row sees
        no more complete blocks than the budget (dense causal attention is then exact)."""
        batch, length = queries.shape[:2]
        n_blocks = kv_len // self.ratio
        if n_blocks <= self.block_topk:
            return None
        top, picked, complete, positions = self._top_blocks(
            queries, pooled[:, :n_blocks], start
        )
        keep = mx.put_along_axis(
            mx.zeros((batch, length, n_blocks + 1), dtype=mx.bool_),
            mx.where(picked, top, n_blocks),
            mx.array(True),
            axis=-1,
        )[..., :n_blocks]
        keep = mx.repeat(keep, self.ratio, axis=-1)
        rest = kv_len - n_blocks * self.ratio
        if rest:
            keep = mx.concatenate(
                [keep, mx.zeros((batch, length, rest), dtype=mx.bool_)], axis=-1
            )
        tokens = mx.arange(kv_len)
        own = (tokens[None] >= (complete * self.ratio)[:, None]) & (
            tokens[None] <= positions[:, None]
        )
        return (keep | own[None])[:, None]

    def select_tiles(
        self, queries: mx.array, pooled: mx.array, start: int, kv_len: int
    ) -> mx.array:
        """The blocks select_rows marks, as bits: (rows, tiles) uint8 over tiles of
        TILE_BLOCKS blocks, bit b for a tile's block b. Not the row's own incomplete block,
        which attend_exact adds itself. The arguments are those of select_cells."""
        length = queries.shape[1]
        n_blocks = kv_len // self.ratio
        assert queries.shape[0] == 1 and n_blocks > self.block_topk
        top, picked, _, _ = self._top_blocks(queries, pooled[:, :n_blocks], start)
        n_tiles = math.ceil(kv_len / (TILE_BLOCKS * self.ratio))
        # Unpicked slots scatter to an extra column that is dropped
        keep = mx.put_along_axis(
            mx.zeros((length, n_tiles * TILE_BLOCKS + 1), dtype=mx.bool_),
            mx.where(picked[0], top[0], n_tiles * TILE_BLOCKS),
            mx.array(True),
            axis=-1,
        )[:, :-1].reshape(length, n_tiles, TILE_BLOCKS)
        bits = mx.array([1 << block for block in range(TILE_BLOCKS)], dtype=mx.uint8)
        return (keep.astype(mx.uint8) * bits).sum(axis=-1).astype(mx.uint8)

    @property
    def row_keys(self) -> int:
        """Key slots of a row in select_cells: its blocks' keys and the keys before it in
        its own incomplete block (at most ratio - 1)."""
        return self.block_topk * self.ratio + self.ratio - 1

    def select_cells(
        self, queries: mx.array, pooled: mx.array, start: int, kv_len: int
    ) -> tuple[mx.array, mx.array]:
        """The keys select_rows marks, as positions: for the indexer queries ``queries``
        (1, rows, heads, dim, not yet normed) at positions ``start ...`` over the first
        ``kv_len`` keys, given the pooled keys of at least their complete blocks,
        (positions (rows, row_keys) int32, which of them are attended (rows, row_keys)).
        The positions are those of the picked blocks' keys, then of the row's own
        incomplete block; slots that are not attended hold a valid position below
        ``kv_len``. Needs more than block_topk complete blocks in ``kv_len``."""
        length = queries.shape[1]
        n_blocks = kv_len // self.ratio
        assert queries.shape[0] == 1 and n_blocks > self.block_topk
        top, picked, complete, positions = self._top_blocks(
            queries, pooled[:, :n_blocks], start
        )
        within = mx.arange(self.ratio, dtype=mx.int32)
        chosen = (top[0].astype(mx.int32)[..., None] * self.ratio + within).reshape(
            length, -1
        )
        chosen_attended = mx.repeat(picked[0], self.ratio, axis=-1)
        # The row's own incomplete block: from its first key up to the row itself
        own = (complete * self.ratio)[:, None] + within[None, : self.ratio - 1]
        own_attended = own <= positions[:, None]
        cells = mx.concatenate([chosen, mx.minimum(own, kv_len - 1)], axis=-1)
        attended = mx.concatenate([chosen_attended, own_attended], axis=-1)
        return cells, attended

    def select_keys(self, x: mx.array, cache: QSAKVCache) -> list[mx.array | None]:
        """For each of a few new tokens of one sequence (decode, a verify step): the
        positions of the keys it attends to, sorted (1-D), exactly the ones ``select``
        marks for it; None for a token whose attention is still dense (every key up to
        itself). Stores the new keys in the cache."""
        queries, raw_keys, offset = self._queries_and_keys(x, cache)
        length = int(queries.shape[1])
        kv_len = int(raw_keys.shape[1])
        if kv_len // self.ratio <= self.block_topk:
            return [None] * length
        pooled = self.pooled_keys(raw_keys, cache, offset)
        # Every row's top blocks at once, as select picks them: a row's scores for the
        # blocks it cannot see yet (completed by later rows) are -inf
        top, _, _, _ = self._top_blocks(queries, pooled, offset)
        ratio = mx.arange(self.ratio)
        rows: list[mx.array | None] = []
        for i in range(length):
            row_len = offset + i + 1
            n_blocks = row_len // self.ratio
            if n_blocks <= self.block_topk:
                rows.append(None)
                continue
            # The row sees more blocks than it picks, so every block in its top is
            # visible; its own incomplete block is the keys from n_blocks * ratio up to
            # itself
            picked = (top[0, i][:, None] * self.ratio + ratio[None]).reshape(-1)
            own = mx.arange(n_blocks * self.ratio, row_len)
            rows.append(
                mx.sort(mx.concatenate([picked.astype(mx.int32), own.astype(mx.int32)]))
            )
        return rows

    def select_slots(self, x: mx.array, cache: QSAKVCache) -> mx.array:
        """select_keys for new tokens that all see more than block_topk complete blocks, as
        one array (rows, row_keys) int32: each row's positions in the same order, then -1."""
        queries, raw_keys, offset = self._queries_and_keys(x, cache)
        length = int(queries.shape[1])
        assert queries.shape[0] == 1 and (offset + 1) // self.ratio > self.block_topk
        pooled = self.pooled_keys(raw_keys, cache, offset)
        top, _, _, _ = self._top_blocks(queries, pooled, offset)
        # A row's own incomplete block lies behind every block it can pick
        blocks = mx.sort(top[0].astype(mx.int32), axis=-1)
        picked = blocks[..., None] * self.ratio + mx.arange(self.ratio, dtype=mx.int32)
        own: list[list[int]] = []
        for position in range(offset, offset + length):
            first = (position + 1) // self.ratio * self.ratio
            own.append(
                [
                    key if key <= position else -1
                    for key in range(first, first + self.ratio - 1)
                ]
            )
        return mx.concatenate(
            [picked.reshape(length, -1), mx.array(own, dtype=mx.int32)], axis=-1
        )


class Attention(nn.Module):
    """Gated full attention (as Qwen3.5's) with the Qwen Sparse Attention indexer."""

    def __init__(self, args: TextArgs):
        super().__init__()
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.rotary_dims = int(self.head_dim * args.partial_rotary_factor)
        self.rope_theta = args.rope_theta
        dims = args.hidden_size
        # The query projection carries each head's output gate after its query
        self.q_proj = nn.Linear(dims, 2 * self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dims, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dims, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, dims, bias=False)
        self.q_norm = ZeroCenteredRMSNorm(self.head_dim, args.rms_norm_eps)
        self.k_norm = ZeroCenteredRMSNorm(self.head_dim, args.rms_norm_eps)
        self.indexer = QSAIndexer(args, self.rotary_dims)

    def _rope(self, x: mx.array, offset: int) -> mx.array:
        return mx.fast.rope(
            x,
            self.rotary_dims,
            traditional=False,
            base=self.rope_theta,
            scale=1.0,
            offset=offset,
        )

    def _keys_and_values(self, x: mx.array, offset: int) -> tuple[mx.array, mx.array]:
        """The keys (rotated) and values of new tokens ``x`` at ``offset``."""
        batch, length, _ = x.shape
        keys = self.k_norm(
            self.k_proj(x).reshape(batch, length, self.n_kv_heads, -1)
        ).transpose(0, 2, 1, 3)
        values = (
            self.v_proj(x)
            .reshape(batch, length, self.n_kv_heads, -1)
            .transpose(0, 2, 1, 3)
        )
        return self._rope(keys, offset), values

    def _reads_in_place(self, dtype: mx.Dtype) -> bool:
        return _QSA_EXACT and serves_in_place(
            self.n_heads, self.n_kv_heads, self.head_dim, dtype
        )

    def remember(self, x: mx.array, cache: QSAKVCache) -> None:
        """Leave ``cache`` as __call__ on ``x`` would, without attending."""
        idx = self.indexer
        _, idx_keys, offset = idx._queries_and_keys(x, cache)  # pyright: ignore[reportPrivateUsage]
        if idx_keys.shape[1] // idx.ratio > idx.block_topk:
            idx.pooled_keys(idx_keys, cache, offset)
        cache.update_and_fetch(*self._keys_and_values(x, offset))

    def __call__(
        self, x: mx.array, mask: AttentionMask, cache: QSAKVCache | None
    ) -> mx.array:
        batch, length, _ = x.shape
        if batch == 1 and length > SPEC_MAX_ROWS:
            # Prefill of one sequence: attend in slices of query rows (see attention_slices)
            return self._prefill(x, mask, cache)
        # Decode and verify steps (up to SPEC_MAX_ROWS new tokens of one sequence) attend
        # each row to the keys the indexer selects for it, gathered; prefill takes the
        # selection as a mask over every key
        sparse = (
            _QSA_SPARSE
            and batch == 1
            and length <= SPEC_MAX_ROWS
            and isinstance(cache, QSAKVCache)
            and isinstance(mask, (str, type(None)))
        )
        selected: mx.array | None = None
        row_keys: list[mx.array | None] = []
        slots: mx.array | None = None
        if sparse:
            assert isinstance(cache, QSAKVCache)
            idx = self.indexer
            if (
                (cache.offset + 1) // idx.ratio > idx.block_topk
                and cache.keys is not None
                and self._reads_in_place(cache.keys.dtype)
            ):
                slots = idx.select_slots(x, cache)
            else:
                row_keys = idx.select_keys(x, cache)
        else:
            selected = self.indexer.select(x, cache)
        offset = cache.offset if cache is not None else 0

        queries, gate = mx.split(
            self.q_proj(x).reshape(batch, length, self.n_heads, -1), 2, axis=-1
        )
        gate = gate.reshape(batch, length, -1)
        queries = self.q_norm(queries).transpose(0, 2, 1, 3)
        queries = self._rope(queries, offset)
        keys, values = self._keys_and_values(x, offset)
        if cache is not None:
            keys, values = cache.update_and_fetch(keys, values)

        if slots is not None:
            _log_in_place_once()
            out = attend_picked(queries, keys, values, slots, self.scale, _SHARED_HEADS)
            out = out.transpose(0, 2, 1, 3).reshape(batch, length, -1)
            return self.o_proj(out * mx.sigmoid(gate))

        if sparse and any(positions is not None for positions in row_keys):
            out = mx.concatenate(
                [
                    self._attend_row(
                        queries[:, :, i : i + 1], keys, values, positions, offset + i
                    )
                    for i, positions in enumerate(row_keys)
                ],
                axis=2,
            )
            out = out.transpose(0, 2, 1, 3).reshape(batch, length, -1)
            return self.o_proj(out * mx.sigmoid(gate))

        attention_mask: mx.array | None
        if selected is not None:
            # The selection is causal by construction
            attention_mask = (
                selected if not isinstance(mask, mx.array) else mask & selected
            )
        elif isinstance(mask, str):
            attention_mask = cast(mx.array, cast(object, mask))
        else:
            attention_mask = mask
        if 2 < length <= SPEC_MAX_ROWS:
            # A verify step with two drafts, or the MTP head on three pairs. MLX's fused
            # attention takes at most two queries at this head_dim; three fall back to an
            # unfused path that was 5x slower at 25K keys and 12x at 110K (M5 Pro), so
            # the rows attend two and one at a time: the same terms per row.
            if selected is None and isinstance(mask, str):
                total = int(keys.shape[2])
                rows = total - length + mx.arange(length)
                attention_mask = (mx.arange(total)[None] <= rows[:, None])[None, None]
            out = mx.concatenate(
                [
                    scaled_dot_product_attention(
                        queries[:, :, i : i + 2],
                        keys,
                        values,
                        cache=cache,
                        scale=self.scale,
                        mask=None
                        if attention_mask is None
                        else attention_mask[..., i : i + 2, :],
                    )
                    for i in range(0, length, 2)
                ],
                axis=2,
            )
        else:
            out = scaled_dot_product_attention(
                queries,
                keys,
                values,
                cache=cache,
                scale=self.scale,
                mask=attention_mask,
            )
        out = out.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        return self.o_proj(out * mx.sigmoid(gate))

    def _prefill(
        self, x: mx.array, mask: AttentionMask, cache: QSAKVCache | None
    ) -> mx.array:
        """__call__ for several new tokens of one sequence, attending in slices of query rows
        (see attention_slices) so the dense scores and masks stay bounded at long context."""
        batch, length, _ = x.shape
        idx = self.indexer
        idx_queries, idx_keys, offset = idx._queries_and_keys(x, cache)  # pyright: ignore[reportPrivateUsage]
        pooled: mx.array | None = None
        if idx_keys.shape[1] // idx.ratio > idx.block_topk:
            pooled = idx.pooled_keys(idx_keys, cache, offset)

        queries, gate = mx.split(
            self.q_proj(x).reshape(batch, length, self.n_heads, -1), 2, axis=-1
        )
        gate = gate.reshape(batch, length, -1)
        queries = self.q_norm(queries).transpose(0, 2, 1, 3)
        queries = self._rope(queries, offset)
        keys, values = self._keys_and_values(x, offset)
        if cache is not None:
            keys, values = cache.update_and_fetch(keys, values)

        kv_len = int(keys.shape[2])
        gather = (
            _QSA_SPARSE_PREFILL
            and pooled is not None
            and not isinstance(mask, mx.array)
            and kv_len >= _QSA_SPARSE_PREFILL_FROM
        )
        in_place = gather and self._reads_in_place(keys.dtype)
        if gather:
            _log_sparse_prefill_once()
            if in_place:
                _log_in_place_once()
            rows = gathered_rows(
                length,
                kv_len // idx.ratio,
                idx.row_keys,
                self.n_kv_heads,
                self.head_dim,
                keys.dtype.size,
                copies=0 if in_place else _GATHERED_COPIES,
            )
            slices = [
                (start, min(length, start + rows)) for start in range(0, length, rows)
            ]
        else:
            slices = attention_slices(length, kv_len)
        exact = (
            _QSA_EXACT
            and not gather
            and pooled is not None
            and not isinstance(mask, mx.array)
            and kv_len >= _QSA_EXACT_FROM
            and serves(
                self.n_heads, self.n_kv_heads, self.head_dim, idx.ratio, keys.dtype
            )
        )
        if exact:
            _log_exact_prefill_once()
        outs: list[mx.array] = []
        for start, stop in slices:
            visible = (
                offset + stop
            )  # keys these rows can see; later ones are masked anyway
            if gather and visible // idx.ratio > idx.block_topk:
                assert pooled is not None
                # In place, a part's buffers are large. MLX reuses a freed one only for a
                # request of nearly the same size, so every part scores the same blocks
                # (those behind a row are masked): else each part allocates 256 MiB anew,
                # which took 13% longer on an M4 at 98k to 131k keys
                cells, attended = idx.select_cells(
                    idx_queries[:, start:stop],
                    pooled,
                    offset + start,
                    kv_len if in_place else visible,
                )
                if in_place:
                    out = attend_picked(
                        queries[:, :, start:stop],
                        keys,
                        values,
                        mx.where(attended, cells, -1),
                        self.scale,
                        _SHARED_HEADS,
                    )
                else:
                    out = self._attend_gathered(
                        queries[:, :, start:stop], keys, values, cells, attended
                    )
                if len(slices) > 1:
                    mx.eval(out)  # one part's selection and gathered keys at a time
                outs.append(out)
                continue
            if (
                exact
                and stop - start > _VECTOR_KERNEL_ROWS
                and visible // idx.ratio > idx.block_topk
            ):
                assert pooled is not None
                tiles = idx.select_tiles(
                    idx_queries[:, start:stop], pooled, offset + start, visible
                )
                out = attend_exact(
                    queries[:, :, start:stop],
                    keys,
                    values,
                    tiles,
                    offset + start,
                    self.scale,
                )
                if len(slices) > 1:
                    mx.eval(out)  # one slice's selection at a time
                outs.append(out)
                continue
            selected = (
                idx.select_rows(
                    idx_queries[:, start:stop], pooled, offset + start, visible
                )
                if pooled is not None
                else None
            )
            row_mask: mx.array | None = (
                mask[..., start:stop, :visible] if isinstance(mask, mx.array) else None
            )
            attention_mask: mx.array | None
            if selected is not None:
                attention_mask = selected if row_mask is None else row_mask & selected
            elif isinstance(mask, str):
                # "causal" aligns the rows to the last keys given, which is where they sit
                attention_mask = cast(mx.array, cast(object, mask))
            else:
                attention_mask = row_mask
            out = scaled_dot_product_attention(
                queries[:, :, start:stop],
                keys[:, :, :visible],
                values[:, :, :visible],
                cache=cache,
                scale=self.scale,
                mask=attention_mask,
            )
            if len(slices) > 1:
                mx.eval(out)  # one slice's scores at a time
            outs.append(out)
        out = outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=2)
        out = out.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        return self.o_proj(out * mx.sigmoid(gate))

    def _attend_gathered(
        self,
        queries: mx.array,
        keys: mx.array,
        values: mx.array,
        cells: mx.array,
        attended: mx.array,
    ) -> mx.array:
        """Query rows ``queries`` (1, heads, rows, head_dim) of one sequence, each attending
        to the keys at its own ``cells`` (rows, row_keys) where ``attended``, gathered from
        ``keys`` and ``values`` (1, kv_heads, kv_len, head_dim): the same softmax terms as a
        mask over every key, at the cost of the selection's size, not the context's.
        (1, heads, rows, head_dim)."""
        _, heads, rows, head_dim = queries.shape
        kv_heads = keys.shape[1]
        width = cells.shape[1]
        flat = cells.reshape(-1)
        # Each row is a batch entry with its own keys, and the query heads that share a
        # key head are that head's queries: no head is spread over the others' keys.
        # Taken from the cache's keys as they are (keys[0] would first copy all of them).
        row_keys = (
            mx.take(keys, flat, axis=2)
            .reshape(kv_heads, rows, width, head_dim)
            .transpose(1, 0, 2, 3)
        )
        row_values = (
            mx.take(values, flat, axis=2)
            .reshape(kv_heads, rows, width, head_dim)
            .transpose(1, 0, 2, 3)
        )
        grouped = (
            queries[0]
            .transpose(1, 0, 2)
            .reshape(rows, kv_heads, heads // kv_heads, head_dim)
        )
        out = mx.fast.scaled_dot_product_attention(
            grouped,
            row_keys,
            row_values,
            scale=self.scale,
            mask=attended[:, None, None, :],
        )
        return out.reshape(rows, heads, head_dim).transpose(1, 0, 2)[None]

    def _attend_row(
        self,
        query: mx.array,
        keys: mx.array,
        values: mx.array,
        positions: mx.array | None,
        position: int,
    ) -> mx.array:
        """One query at ``position``, attending to the keys at ``positions`` (gathered:
        the same softmax terms as a mask over every key, at the cost of the selection's
        size, not the context's), or to every key up to itself."""
        if positions is None:
            row_keys = keys[..., : position + 1, :]
            row_values = values[..., : position + 1, :]
        else:
            row_keys = mx.take(keys, positions, axis=2)
            row_values = mx.take(values, positions, axis=2)
        return mx.fast.scaled_dot_product_attention(
            query, row_keys, row_values, scale=self.scale
        )


# ------------------------------------------------------------------- Gated DeltaNet


class GatedDeltaNet(Qwen3_5GatedDeltaNet):
    """mlx-lm's Qwen3.5 Gated DeltaNet with a sigmoid output gate."""

    def __init__(self, args: TextArgs):
        super().__init__(args.gated_delta_net_args())
        if args.output_gate_type != "sigmoid":
            raise ValueError(
                f"qwen4_exp: unsupported output_gate_type {args.output_gate_type!r}"
            )
        self.norm = SigmoidGatedRMSNorm(self.head_v_dim, args.rms_norm_eps)
        self.row_exact = False  # row_exact.use_exact_rows

    def __call__(
        self,
        inputs: mx.array,
        mask: mx.array | None = None,
        cache: ArraysCache | None = None,
    ) -> mx.array:
        if mask is not None or cache is None:
            return super().__call__(inputs, mask, cache)
        length = int(inputs.shape[1])
        undo = _spec_undo(cache, length)
        if undo is None and not (self.row_exact and length <= SPEC_MAX_ROWS):
            return super().__call__(inputs, mask, cache)
        return self._few_rows(inputs, cache, undo)

    def _few_rows(
        self,
        inputs: mx.array,
        cache: ArraysCache,
        undo: dict[int, list[mx.array]] | None,
    ) -> mx.array:
        """mlx-lm's forward for a decode step (a few rows of one sequence), with the
        recurrence run a token at a time, so that a verify step can keep the state after
        each row (``undo``). The projections, the conv and the output norm still take all
        rows at once: the step reads the weights once."""
        if self.sharding_group is not None:
            raise ValueError("qwen4_exp: verify steps are not tensor parallel")
        batch, length, _ = inputs.shape
        qkv = self.in_proj_qkv(inputs)
        z = self.in_proj_z(inputs).reshape(batch, length, self.num_v_heads, -1)
        if self.row_exact:
            b = row_as_in_longer_steps(self.in_proj_b, inputs)
            a = row_as_in_longer_steps(self.in_proj_a, inputs)
        else:
            b, a = self.in_proj_b(inputs), self.in_proj_a(inputs)
        n_keep = self.conv_kernel_size - 1
        conv_state = cast(mx.array | None, cache[0])
        if conv_state is None:
            conv_state = mx.zeros((batch, n_keep, self.conv_dim), dtype=inputs.dtype)
        conv_input = mx.concatenate([conv_state, qkv], axis=1)
        cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])
        if undo is not None:
            undo[0] = [
                mx.contiguous(conv_input[:, i + 1 : i + 1 + n_keep, :])
                for i in range(length - 1)
            ]
        conv_out = nn.silu(self.conv1d(conv_input))
        q, k, v = [
            t.reshape(batch, length, heads, dims)
            for t, heads, dims in zip(
                mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
                [self.num_k_heads, self.num_k_heads, self.num_v_heads],
                [self.head_k_dim, self.head_k_dim, self.head_v_dim],
                strict=True,
            )
        ]
        q, k = normalize_qk(q, k, inv_scale=math.pow(self.head_k_dim, -0.5), eps=1e-6)
        state = cast(mx.array | None, cache[1])
        parts: list[mx.array] = []
        states: list[mx.array] = []
        for i in range(length):
            row = slice(i, i + 1)
            part, state = gated_delta_update(
                q[:, row],
                k[:, row],
                v[:, row],
                a[:, row],
                b[:, row],
                self.A_log,
                self.dt_bias,
                state,
                None,
                use_kernel=not cast(bool, self.training),
            )
            parts.append(part)
            if i < length - 1:
                states.append(state)
        if undo is not None:
            undo[1] = states
        cache[1] = state
        cache.advance(length)
        out = self.norm(mx.concatenate(parts, axis=1), z)
        return self.out_proj(out.reshape(batch, length, -1))


# --------------------------------------------------------------------------------- MoE


class SparseMoeBlock(nn.Module):
    """Top-k routed experts plus a sigmoid-gated shared expert (Qwen3-Next's), with the
    router's softmax, top-k and renormalisation in float32 as the reference."""

    def __init__(self, args: TextArgs):
        super().__init__()
        dims = args.hidden_size
        self.top_k = args.num_experts_per_tok
        self.norm_topk_prob = args.norm_topk_prob
        self.gate = nn.Linear(dims, args.num_experts, bias=False)
        self.switch_mlp = SwitchGLU(dims, args.moe_intermediate_size, args.num_experts)
        self.shared_expert = Qwen3NextMLP(dims, args.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(dims, 1, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        logits = self.gate(x)
        probs = mx.softmax(logits.astype(mx.float32), axis=-1)
        # The top-k of the float32 probabilities, renormalised in float32 and cast: one
        # launch per row at decode (moe_router.py), the composed ops otherwise
        indices, scores = route_top_k(
            probs,
            self.top_k,
            order="descending",
            normalize=self.norm_topk_prob,
            scores_dtype=logits.dtype,
        )
        routed = self.switch_mlp(x, indices)
        routed = (routed * scores[..., None]).sum(axis=-2)
        shared = mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
        return routed + shared


# ----------------------------------------------------------------------------- layers


class DecoderLayer(nn.Module):
    def __init__(self, args: TextArgs, layer_idx: int):
        super().__init__()
        self.is_linear = args.layer_types[layer_idx] == "linear_attention"
        if self.is_linear:
            self.linear_attn = GatedDeltaNet(args)
        else:
            self.self_attn = Attention(args)
        self.mlp: nn.Module = SparseMoeBlock(args)
        # ple_layer_ids are one-indexed
        self.ple: PLELayer | None = (
            PLELayer(args, args.ple_layer_ids.index(layer_idx + 1))
            if layer_idx + 1 in args.ple_layer_ids
            else None
        )
        self.attn_hyper_connection = GatedResidual(args)
        self.mlp_hyper_connection = GatedResidual(args)

    def __call__(
        self,
        h: mx.array,
        mask: AttentionMask = None,
        cache: ArraysCache | QSAKVCache | None = None,
        ids: IntArray | None = None,
    ) -> mx.array:
        if self.ple is not None:
            if ids is None:
                raise ValueError("qwen4_exp: the PLE layer needs the token ids")
            assert cache is None or isinstance(cache, ArraysCache)
            h = h + self.ple(h, ids, cache)

        x, inject = self.attn_hyper_connection.mix(h)
        assert inject is not None
        if self.is_linear:
            assert cache is None or isinstance(cache, ArraysCache)
            linear_mask = mask if isinstance(mask, mx.array) else None
            x = self.linear_attn(x, linear_mask, cache)
        else:
            assert cache is None or isinstance(cache, QSAKVCache)
            x = self.self_attn(x, mask, cache)
        h = add_to_streams(h, x, inject)

        x, inject = self.mlp_hyper_connection.mix(h)
        assert inject is not None
        return add_to_streams(h, self.mlp(x), inject)


class Qwen4ExpModel(nn.Module):
    keep_streams: bool
    last_streams: mx.array | None

    def __init__(self, args: TextArgs):
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [DecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        # The final mixer stands in for a final norm
        self.hyper_connection_mixer = GatedResidual(args, use_combine=False)
        self.fa_idx: int | None = next(
            (i for i, layer in enumerate(self.layers) if not layer.is_linear), None
        )
        self.ssm_idx: int | None = next(
            (i for i, layer in enumerate(self.layers) if layer.is_linear), None
        )
        # Set by tensor parallelism: the ranks meet after their host n-gram reads
        self.tensor_group: mx.distributed.Group | None = None
        # With the MTP head attached (on the stage that runs it), the streams before the
        # final mixer of the last forward: the head's input. Plain attributes, not
        # parameters.
        object.__setattr__(self, "keep_streams", False)
        object.__setattr__(self, "last_streams", None)

    def __call__(
        self,
        inputs: mx.array,
        cache: Sequence[ArraysCache | QSAKVCache | None] | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        h = self.embed_tokens(inputs) if input_embeddings is None else input_embeddings
        # The stage that runs the MTP head keeps the head's cache after its layers'
        layer_caches: Sequence[ArraysCache | QSAKVCache | None] = (
            cache[: len(self.layers)]
            if cache is not None
            else [None] * len(self.layers)
        )
        fa_mask: AttentionMask = None
        ssm_mask: AttentionMask = None
        if self.fa_idx is not None:
            fa_mask = create_attention_mask(h, layer_caches[self.fa_idx])
        if self.ssm_idx is not None:
            ssm_mask = create_ssm_mask(h, layer_caches[self.ssm_idx])
        # The n-gram hash runs on the host: it needs the token ids there
        ids: IntArray | None = None
        if any(layer.ple is not None for layer in self.layers):
            ids = np.array(inputs, dtype=np.int64).reshape(inputs.shape[0], -1)

        h = mx.tile(h, (1, 1, self.args.hc_count))
        for layer, layer_cache in zip(self.layers, layer_caches, strict=True):
            mask = ssm_mask if layer.is_linear else fa_mask
            h = layer(h, mask, layer_cache, ids)
        if self.tensor_group is not None and ids is not None:
            # The n-gram rows are read on the host while the graph is built, which can
            # take one rank much longer than the other (a cold page cache). Let every rank
            # finish before any starts the graph: a rank that starts early waits in the
            # first all-reduce on the GPU, where a long wait fails the command buffer.
            mx.eval(
                mx.distributed.all_sum(
                    mx.array(1.0),
                    group=self.tensor_group,
                    stream=mx.default_stream(mx.Device(mx.cpu)),
                )
            )
        if self.keep_streams:
            object.__setattr__(self, "last_streams", h)
        mixed, _ = self.hyper_connection_mixer.mix(h)
        return mixed


class TextModel(nn.Module):
    mtp: "MTPTracker | None"

    def __init__(self, args: TextArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = Qwen4ExpModel(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)
        # The MTP head (qwen4_exp_mtp.attach_mtp); a plain attribute, not a parameter
        object.__setattr__(self, "mtp", None)
        self.row_exact = False  # row_exact.use_exact_rows

    def __call__(
        self,
        inputs: mx.array,
        cache: Sequence[ArraysCache | QSAKVCache | None] | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        out = self.model(inputs, cache, input_embeddings)
        if self.args.tie_word_embeddings:
            logits = self.model.embed_tokens.as_linear(out)
        elif self.row_exact:
            logits = row_as_in_longer_steps(self.lm_head, out)
        else:
            logits = self.lm_head(out)
        streams = self.model.last_streams
        if self.mtp is not None and streams is not None and input_embeddings is None:
            # Prefill and plain decode steps: the head's cache follows the trunk's
            self.mtp.observe(self, inputs, streams, cache)
        return logits


def _rename(key: str) -> str:
    if key.startswith("model.language_model."):
        return "language_model.model." + key.removeprefix("model.language_model.")
    if key.startswith("lm_head."):
        return "language_model." + key
    if key.startswith("language_model."):
        return key
    return "language_model.model." + key.removeprefix("model.")


_DROPPED_PREFIXES = (
    "vision_tower.",
    "model.vision_tower.",
    "model.visual.",
    "visual.",
    "mtp.",
)
_PER_EXPERT_KEY = re.compile(
    r"^(?P<mlp>.*\.mlp)\.experts\.(?P<expert>\d+)\.(?P<proj>gate_proj|up_proj|down_proj)\.weight$"
)
_HASH_BUFFERS = ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")
# mlx-lm's qwen4_exp converter (ml-explore/mlx-lm#2141, used for mlx-community/Qwen4-35B-A3B-*)
# stores these zero-centred gains as ``1 + w`` and merges each block_inject_weight into the
# rows below input_mix_weight_down. Both are undone in Model.sanitize.
_FOLDED_NORMS = (
    "q_layernorm.weight",
    "k_layernorm.weight",
    "q_norm.weight",
    "k_norm.weight",
    "hc_norm.weight",
    "norm_key.weight",
    "norm_query.weight",
    "norm_conv.weight",
)
_FUSED_DOWN = re.compile(
    r"^(?P<prefix>.*_hyper_connection)\.input_mix_weight_down\.(?P<name>weight|scales|biases)$"
)


def _is_fused_layout(weights: dict[str, mx.array], lowrank: int, hc_count: int) -> bool:
    """Whether the checkpoint merges block_inject_weight into input_mix_weight_down (and so
    also folds the norm gains): its per-block down weights have ``lowrank + hc_count`` rows
    and no block_inject_weight is stored."""
    if any(".block_inject_weight." in key for key in weights):
        return False
    return any(
        (match := _FUSED_DOWN.match(key)) is not None
        and match["name"] == "weight"
        and value.shape[-2] == lowrank + hc_count
        for key, value in weights.items()
    )


def _unfuse(
    weights: dict[str, mx.array], lowrank: int, hc_count: int
) -> dict[str, mx.array]:
    """Split the merged hyper-connection rows back into input_mix_weight_down and
    block_inject_weight, and unfold the ``1 + w`` norm gains (exactly, in float32)."""
    out: dict[str, mx.array] = {}
    for key, value in weights.items():
        match = _FUSED_DOWN.match(key)
        if match is not None and value.shape[-2] == lowrank + hc_count:
            out[key] = value[..., :lowrank, :]
            out[f"{match['prefix']}.block_inject_weight.{match['name']}"] = value[
                ..., lowrank:, :
            ]
        elif key.endswith(_FOLDED_NORMS):
            out[key] = value.astype(mx.float32) - 1.0
        else:
            out[key] = value
    return out


def _has_folded_norms(weights: dict[str, mx.array]) -> bool:
    """Whether a checkpoint that keeps block_inject_weight apart still stores the
    zero-centred gains folded to ``1 + w`` (MTPLX packs, e.g. Youssofal's Qwen4, do). The
    two conventions differ by exactly 1: over Qwen4-35B-A3B's 124 such gains the median
    gain mean is 1.17 folded (mlx-community) and 0.17 as released, so the median is split
    at 2/3."""
    means = [
        float(value.astype(mx.float32).mean())
        for key, value in weights.items()
        if key.endswith(_FOLDED_NORMS) and not key.startswith(_DROPPED_PREFIXES)
    ]
    return bool(means) and float(np.median(means)) > 2 / 3


def is_folded_norm(key: str) -> bool:
    """Whether ``key`` is one of the zero-centred gains that conversions may store folded
    to ``1 + w`` (see _FOLDED_NORMS)."""
    return key.endswith(_FOLDED_NORMS)


def unfold_norms(weights: dict[str, mx.array]) -> dict[str, mx.array]:
    """Undo the ``1 + w`` folding of the zero-centred gains (exactly, in float32)."""
    return {
        key: value.astype(mx.float32) - 1.0 if is_folded_norm(key) else value
        for key, value in weights.items()
    }


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.language_model = TextModel(TextArgs.from_dict(args.text_config))

    def __call__(
        self,
        inputs: mx.array,
        cache: Sequence[ArraysCache | QSAKVCache | None] | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        return self.language_model(inputs, cache, input_embeddings)

    @property
    def model(self) -> Qwen4ExpModel:
        return self.language_model.model

    @property
    def layers(self) -> list[DecoderLayer]:
        return self.language_model.model.layers

    @property
    def steps_agree(self) -> bool:
        """Whether decode steps of one, two and three tokens give a token the same bits
        (row_exact.py). The generators then draw it with the same random numbers too."""
        return self.language_model.row_exact

    def make_cache(self) -> list[ArraysCache | QSAKVCache]:
        caches: list[ArraysCache | QSAKVCache] = []
        for layer in self.layers:
            if layer.ple is not None:
                caches.append(ArraysCache(size=4))
            elif layer.is_linear:
                caches.append(ArraysCache(size=2))
            else:
                caches.append(QSAKVCache())
        # The MTP head's KV cache last, so that the prefix cache keeps it with the trunk's
        if self.language_model.mtp is not None:
            caches.append(QSAKVCache())
        return caches

    def announce_prompt(self, tokens: mx.array, chunk: int) -> None:
        """Prefill is about to read ``tokens`` in chunks of up to ``chunk`` tokens: the
        stage with the PLE layer then reads each next chunk's n-gram rows while the GPU
        works on the chunk before it (_RowsAhead), unless EXO_NGRAM_PREFETCH is 0."""
        if len(tokens) <= chunk or (
            os.environ.get("EXO_NGRAM_PREFETCH", "1").strip() == "0"
        ):
            return
        for layer in self.layers:
            if layer.ple is not None:
                layer.ple.announce_prompt(np.array(tokens, dtype=np.int64), chunk)

    def forget_prompt(self) -> None:
        """The announced prompt has been read, or won't be."""
        for layer in self.layers:
            if layer.ple is not None:
                layer.ple.forget_prompt()

    # Speculative decoding with the MTP head (qwen4_exp_mtp.py; driven by
    # generator/mtp_speculative.py). Each step verifies [last token, drafts...] in one
    # forward on every pipeline stage; the stage with the head samples every row, keeps the
    # drafts its samples confirm, drafts the next ones, and shares the decision; every stage
    # then drops the rejected rows from its caches (spec_rollback).

    def spec_ready(self, caches: Sequence[object]) -> bool:
        """This rank can take part: not tensor parallel, and the stage that samples (the
        last) has the head, with its cache after the layers'. Every rank answers, and
        they agree before decoding (generator/mtp_speculative.py)."""
        if self.model.tensor_group is not None:
            return False
        if not self.spec_is_last_stage():
            return True
        layers = len(self.layers)
        return (
            self.language_model.mtp is not None
            and len(caches) > layers
            and isinstance(caches[layers], QSAKVCache)
        )

    def spec_is_last_stage(self) -> bool:
        last = self.layers[-1]
        rank, size = getattr(last, "r", None), getattr(last, "s", None)  # noqa: B009
        return rank is None or size is None or rank == size - 1

    def spec_begin_verify(self, caches: Sequence[object], rows: int) -> None:
        """Before a verify step of ``rows`` tokens (the last token and rows - 1 drafts)."""
        global _spec_verify
        if not 2 <= rows <= SPEC_MAX_ROWS:
            raise ValueError(
                f"qwen4_exp: a verify step has 2 to {SPEC_MAX_ROWS} rows, not {rows}"
            )
        for cache in caches[: len(self.layers)]:
            if isinstance(cache, ArraysCache):
                setattr(cache, "spec_undo", {})  # noqa: B010
        _spec_verify = True

    def spec_end_verify(self) -> None:
        global _spec_verify
        _spec_verify = False

    def spec_rollback(self, caches: Sequence[object], n: int) -> None:
        """Forget the last ``n`` rows of the last verify step (rejected drafts) in this
        stage's layer caches, and their streams."""
        if self.model.last_streams is not None:
            kept = self.model.last_streams[:, :-n]
            object.__setattr__(self.model, "last_streams", kept)
        for i, cache in enumerate(caches[: len(self.layers)]):
            if isinstance(cache, QSAKVCache):
                cache.trim(n)
            elif isinstance(cache, ArraysCache):
                undo = cast(
                    dict[int, list[mx.array]] | None, getattr(cache, "spec_undo", None)
                )
                if not undo:
                    raise RuntimeError(
                        f"qwen4_exp: layer {i} kept no state to roll back to"
                    )
                for slot, states in undo.items():
                    if not 1 <= n <= len(states):
                        raise RuntimeError(
                            f"qwen4_exp: layer {i} can roll back 1 to {len(states)} "
                            f"tokens, not {n}"
                        )
                    cache[slot] = states[len(states) - n]
                setattr(cache, "spec_undo", {})  # noqa: B010

    def spec_snapshot(self, caches: Sequence[object]) -> SpecSnapshot:
        """This stage's layer caches as they are, to undo a whole step that may turn out
        to have run on wrong tokens (generator/mtp_overlap.py), whatever its rows."""
        layers: list[
            int | tuple[tuple[mx.array | None, ...], dict[int, list[mx.array]] | None]
        ] = []
        for i, cache in enumerate(caches[: len(self.layers)]):
            if isinstance(cache, QSAKVCache):
                layers.append(int(cache.offset))
            elif isinstance(cache, ArraysCache):
                undo = cast(
                    dict[int, list[mx.array]] | None, getattr(cache, "spec_undo", None)
                )
                layers.append((tuple(cache.cache), undo))
            else:
                raise RuntimeError(f"qwen4_exp: layer {i} has no cache to snapshot")
        return SpecSnapshot(tuple(layers))

    def spec_restore(self, caches: Sequence[object], snapshot: SpecSnapshot) -> None:
        """Forget everything after ``snapshot``. The step before it can still be rolled
        back (spec_rollback), as if nothing had run since."""
        for cache, saved in zip(
            caches[: len(self.layers)], snapshot.layers, strict=True
        ):
            if isinstance(cache, QSAKVCache):
                assert isinstance(saved, int)
                cache.trim(int(cache.offset) - saved)
            else:
                assert isinstance(cache, ArraysCache) and isinstance(saved, tuple)
                states, undo = saved
                cache.cache = list(states)
                if undo is not None:
                    setattr(cache, "spec_undo", undo)  # noqa: B010
                elif hasattr(cache, "spec_undo"):
                    delattr(cache, "spec_undo")

    def spec_release(self, caches: Sequence[object]) -> None:
        """After the speculative loop: drop the kept states. The head's tracker, which was
        paused, goes on from the streams of the caches' last token."""
        mtp, layers = self.language_model.mtp, len(self.layers)
        streams, position = self.model.last_streams, self.spec_offsets(caches)[0] - 1
        if (
            mtp is not None
            and streams is not None
            and len(caches) > layers
            and mtp.current is caches[layers]
        ):
            mtp.recent = [(position, streams[:, -1:])]
        for cache in caches[: len(self.layers)]:
            if isinstance(cache, ArraysCache) and hasattr(cache, "spec_undo"):
                delattr(cache, "spec_undo")

    def _head(self, caches: Sequence[object]) -> "tuple[MTPTracker, QSAKVCache]":
        mtp = self.language_model.mtp
        head_cache = (
            caches[len(self.layers)] if len(caches) > len(self.layers) else None
        )
        if mtp is None or not isinstance(head_cache, QSAKVCache):
            raise RuntimeError("qwen4_exp: this stage has no MTP head for the request")
        return mtp, head_cache

    def spec_track_head(self, on: bool) -> None:
        """Whether forwards keep the head's cache in step themselves (off while the
        speculative loop drives the head)."""
        if self.language_model.mtp is not None:
            self.language_model.mtp.paused = not on

    def spec_draft(
        self, next_tokens: mx.array, caches: Sequence[object], first: int = 0
    ) -> tuple[mx.array, mx.array]:
        """On the last stage after a forward: the head's pairs for that forward's rows
        first .. first + n - 1 and the n tokens ``next_tokens`` that follow them (a lazy
        array joins the sampling's graph), and per row the head's greedy draft of the token
        after next_tokens[i] with its probability (lazy, (n,))."""
        mtp, head_cache = self._head(caches)
        streams = self.model.last_streams
        assert streams is not None
        rows = int(next_tokens.shape[0])
        return mtp.draft(
            self.language_model,
            streams[:, first : first + rows],
            next_tokens,
            head_cache,
        )

    def spec_chain(
        self, draft: int, row: int, caches: Sequence[object]
    ) -> tuple[mx.array, mx.array]:
        """A second draft after row ``row``'s draft of the last spec_draft (shapes (1,))."""
        mtp, head_cache = self._head(caches)
        return mtp.chain(self.language_model, draft, row, head_cache)

    def spec_head_trim(self, caches: Sequence[object], n: int) -> None:
        """Drop the head's last ``n`` pairs."""
        if n:
            self._head(caches)[1].trim(n)

    def spec_stream_at(
        self, caches: Sequence[object], position: int
    ) -> mx.array | None:
        """On the stage with the head: the trunk's streams at ``position`` kept from the
        last forward over ``caches`` (the head pairs them with the next token), or None."""
        mtp = self.language_model.mtp
        layers = len(self.layers)
        if mtp is None or len(caches) <= layers or mtp.current is not caches[layers]:
            return None
        return next((h for p, h in reversed(mtp.recent) if p == position), None)

    def spec_restore_head(
        self, caches: Sequence[object], position: int, stream: mx.array
    ) -> None:
        """After a prefix-cache restore of ``caches`` to ``position`` from a snapshot that
        kept the streams at position - 1 (spec_stream_at): the head's cache back to its
        pairs before position - 1, so that the next forward pairs those streams with the
        new prompt's token at ``position``. The restore leaves a pair there made with the
        cached prompt's token, which differs when the restore point is where the prompts
        diverge (a turn boundary)."""
        mtp = self.language_model.mtp
        layers = len(self.layers)
        if mtp is None or position < 1 or len(caches) <= layers:
            return
        head_cache = caches[layers]
        if not isinstance(head_cache, QSAKVCache):
            return
        if head_cache.offset > position - 1:
            head_cache.trim(head_cache.offset - (position - 1))
        mtp.current = head_cache
        mtp.recent = [(position - 1, stream)]

    def spec_offsets(self, caches: Sequence[object]) -> tuple[int, int]:
        """(trunk, head) cache offsets on this stage, -1 where there is none."""
        layers = len(self.layers)
        trunk = next((c for c in caches[:layers] if isinstance(c, QSAKVCache)), None)
        head = caches[layers] if len(caches) > layers else None
        return (
            int(trunk.offset) if trunk is not None else -1,
            int(head.offset) if isinstance(head, QSAKVCache) else -1,
        )

    def spec_forward(
        self, inputs: mx.array, caches: Sequence[object]
    ) -> mx.array | None:
        """A forward of speculative decoding: the logits on the last stage, which samples;
        on the other stages only their layers (with the pipeline's sends and gathers), since
        their output layer would compute logits nobody reads."""
        typed = cast(Sequence[ArraysCache | QSAKVCache | None], caches)
        if self.spec_is_last_stage():
            return self(inputs, typed)
        self.language_model.model(inputs, typed)
        return None

    def attach_ngram_table(
        self, model_path: Path, prewarm: bool = True, table_path: Path | None = None
    ) -> None:
        """Memory-map the n-gram tables in the checkpoint at ``model_path`` (the
        mlx-community and the official key layouts, or an MTPLX pack's separate file) for
        this model's PLE layers. With
        ``prewarm``, the tables' files are read once in the background so that row
        reads come from the page cache. ``table_path`` (the card's ``ngram_table``), when
        given, is another checkpoint of the same model, e.g. an 8-bit conversion, to read
        the tables from instead (its index and the files holding its tables); its packed
        copy is ~/.exo/ngram/<that directory's name>/."""
        text_args = self.language_model.args
        if table_path is not None:
            if not (table_path / "model.safetensors.index.json").is_file():
                raise ValueError(
                    f"qwen4_exp: the card's ngram_table is not downloaded: {table_path} "
                    "has no model.safetensors.index.json"
                )
            from exo.worker.runner.bootstrap import logger

            logger.info(f"qwen4_exp: n-gram tables from {table_path} (ngram_table)")
            model_path = table_path
        prefixes = ngram_table_prefixes(model_path)
        for layer in self.layers:
            if layer.ple is None:
                continue
            embedding = layer.ple.ple_embedding
            layer_id = text_args.ple_layer_ids[embedding.ple_layer_index] - 1
            # language_model.model.layers.N (mlx-community), model.language_model.layers.N
            # (official) or model.layers.N (a text-only transformers checkpoint)
            suffix = f"layers.{layer_id}.ple.ple_embedding.ngram_embedding"
            matching = sorted(p for p in prefixes if p.endswith("." + suffix))
            if len(matching) != 1:
                raise ValueError(
                    f"qwen4_exp: no single n-gram table for layer {layer_id} in "
                    f"{model_path} (found {matching})"
                )
            table = NGramTable(model_path, matching[0], embedding.width)
            embedding.attach(table)
            if prewarm:
                threading.Thread(target=table.prewarm, daemon=True).start()

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        """Map the official (Hugging Face; fused or per-expert experts) or mlx-community keys
        onto this model, undoing the merged hyper-connection rows and folded norm gains
        of mlx-lm's converter (see _FOLDED_NORMS), or folded gains alone (MTPLX packs).
        Drops vision, MTP and the n-gram tables (read from the files, see
        attach_ngram_table) and checks the stored n-gram hash buffers. For an oQh v2
        (trellis) checkpoint, also replaces the trellis-coded modules (trellis.py)."""
        text_args = self.language_model.args
        n_layers = text_args.num_hidden_layers
        if _is_fused_layout(weights, text_args.hc_lowrank, text_args.hc_count):
            weights = _unfuse(weights, text_args.hc_lowrank, text_args.hc_count)
        elif _has_folded_norms(weights):
            weights = unfold_norms(weights)
        out: dict[str, mx.array] = {}
        hash_buffers: dict[tuple[int, str], list[int]] = {}
        per_expert: dict[tuple[str, str], dict[int, mx.array]] = {}
        for key, value in weights.items():
            if key.startswith(_DROPPED_PREFIXES) or ".mtp." in key:
                continue
            name = _rename(key)
            layer_match = re.match(r"language_model\.model\.layers\.(\d+)\.", name)
            if layer_match is not None and int(layer_match[1]) >= n_layers:
                continue
            if ".ple.ple_embedding." in name:
                buffer = name.rsplit(".", 1)[-1]
                if buffer in _HASH_BUFFERS and layer_match is not None:
                    hash_buffers[(int(layer_match[1]), buffer)] = cast(
                        list[int], value.tolist()
                    )
                continue
            if name.endswith("mlp.experts.gate_up_proj"):
                base = name.removesuffix("experts.gate_up_proj")
                gate, up = mx.split(value, 2, axis=-2)
                out[base + "switch_mlp.gate_proj.weight"] = gate
                out[base + "switch_mlp.up_proj.weight"] = up
                continue
            if name.endswith("mlp.experts.down_proj"):
                out[
                    name.removesuffix("experts.down_proj")
                    + "switch_mlp.down_proj.weight"
                ] = value
                continue
            expert = _PER_EXPERT_KEY.match(name)
            if expert is not None:
                # Per-expert tensors (what transformers' save_pretrained writes)
                per_expert.setdefault((expert["mlp"], expert["proj"]), {})[
                    int(expert["expert"])
                ] = value
                continue
            if (
                name.endswith("conv1d.weight")
                and value.ndim == 3
                and value.shape[1] == 1
            ):
                value = value.swapaxes(1, 2)
            out[name] = value
        for (mlp, proj), experts in per_expert.items():
            stacked = [experts[index] for index in sorted(experts)]
            if sorted(experts) != list(range(text_args.num_experts)):
                raise ValueError(f"qwen4_exp: {mlp} has {len(experts)} experts' {proj}")
            out[f"{mlp}.switch_mlp.{proj}.weight"] = mx.stack(stacked)
        if text_args.tie_word_embeddings:
            out.pop("language_model.lm_head.weight", None)
        if has_trellis_tensors(out):
            # oQh v2: the trellis-coded projections and experts get their modules
            # before mlx-lm quantizes and loads the rest
            swap_trellis_modules(self, out, trellis_version(self.args.omlx_oqh))
        for index, layer in enumerate(self.layers):
            if layer.ple is None:
                continue
            stored = [hash_buffers.get((index, name)) for name in _HASH_BUFFERS]
            if all(buffer is not None for buffer in stored):
                multipliers, vocab_sizes, offsets = cast(list[list[int]], stored)
                layer.ple.ple_embedding.hasher.check_buffers(
                    multipliers, vocab_sizes, offsets
                )
        return out

    @property
    def cast_predicate(self) -> Callable[[str], bool]:
        def predicate(path: str) -> bool:
            return not path.endswith("A_log")

        return predicate


class Qwen4MoeModel(Model):
    """Qwen4 MoE (config model_type ``qwen4_moe``, e.g. Qwen4-35B-A3B): the qwen4_exp
    architecture under another name. A class of its own because exo registers each model
    class for one model_type."""
