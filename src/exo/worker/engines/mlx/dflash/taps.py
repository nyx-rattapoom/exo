"""Per-rank capture of the target hidden states DFlash conditions on.

The draft's context feature for one position is

    hidden_norm(fc(concat(h_l for l in target_layer_ids)))

``fc`` is linear, so ``fc(concat(h)) = sum_l W_l @ h_l`` with ``W_l`` the
column block of ``fc.weight`` belonging to tapped layer ``l``. Under pipeline
parallelism each rank owns only some of the tapped layers, so each rank
computes the partial sum over ITS taps (float32) and one ``all_sum`` gives the
drafting rank the full ``fc`` output. Under the default 20/20 split of
Qwen3.6-35B-A3B that is layers 1/6/11/16 on rank 0 and 22/27/32/37 on rank 1.

A tap records the output of the decoder layer itself, never of a pipeline
wrapper: ``PipelineLastLayer`` returns the all_gathered FINAL hidden during
decode, not its own layer's output.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import mlx.core as mx
import mlx.nn as nn

from exo.worker.engines.mlx.sharding.blocks import CustomMlxLayer


class TapSink:
    """Accumulates ``sum_l W_l @ h_l`` over this rank's tapped layers for the
    current forward; reset by ``begin``."""

    def __init__(self, slices: dict[int, mx.array], hidden_size: int):
        # global layer id -> W_l^T  [H_target, H_draft] (bf16)
        self._wt = slices
        self.hidden_size = hidden_size
        self.armed = False
        self._partial: mx.array | None = None
        self._seen = 0
        self.on_complete: Callable[[mx.array], None] | None = None

    @property
    def n_local(self) -> int:
        return len(self._wt)

    def begin(self) -> None:
        self._partial = None
        self._seen = 0
        self.armed = True

    def end(self) -> None:
        self.armed = False

    def record(self, layer_id: int, h: mx.array) -> None:
        if not self.armed:
            return
        contrib = (h @ self._wt[layer_id]).astype(mx.float32)
        self._partial = contrib if self._partial is None else self._partial + contrib
        self._seen += 1
        if self._seen == self.n_local and self.on_complete is not None:
            p = self._partial
            self._partial = None
            self._seen = 0
            self.on_complete(p)

    def take(self, n_tokens: int) -> mx.array:
        """This rank's partial for the last forward: [1, n_tokens, H] float32
        (zeros when this rank owns no tapped layer)."""
        if self.n_local == 0:
            return mx.zeros((1, n_tokens, self.hidden_size), dtype=mx.float32)
        if self._partial is None or self._seen != self.n_local:
            raise RuntimeError(
                f"DFlash taps incomplete: saw {self._seen} of {self.n_local} local layers"
            )
        p = self._partial
        self._partial = None
        self._seen = 0
        return p


def _hidden_of(out: object) -> mx.array:
    if isinstance(out, tuple):
        return cast(mx.array, cast(tuple[object, ...], out)[0])
    return cast(mx.array, out)


def _tap_class(base: type[nn.Module]) -> type[nn.Module]:
    def __call__(self: nn.Module, *args: object, **kwargs: object) -> object:
        out: object = cast(Callable[..., object], base.__call__)(self, *args, **kwargs)
        attrs = cast(dict[str, object], self.__dict__)
        sink = cast(TapSink | None, attrs.get("_dflash_sink"))
        if sink is not None and sink.armed:
            sink.record(cast(int, attrs["_dflash_layer_id"]), _hidden_of(out))
        return out

    return type(f"DFlashTap{base.__name__}", (base,), {"__call__": __call__})


_TAP_CLASSES: dict[type[nn.Module], type[nn.Module]] = {}


def install_taps(
    layers: list[nn.Module],
    start_layer: int,
    target_layer_ids: tuple[int, ...],
    fc_weight: mx.array,
    hidden_size: int,
) -> TapSink:
    """Tap this shard's layers among ``target_layer_ids`` (global ids; the shard
    holds ``[start_layer, start_layer + len(layers))``) and return the sink.
    ``fc_weight`` is the draft's [H_draft, n_taps * H_target] weight."""
    end_layer = start_layer + len(layers)
    slices: dict[int, mx.array] = {}
    local: list[tuple[int, nn.Module]] = []
    for j, gid in enumerate(target_layer_ids):
        if start_layer <= gid < end_layer:
            w = fc_weight[:, j * hidden_size : (j + 1) * hidden_size]
            slices[gid] = mx.contiguous(w.T)
            layer = layers[gid - start_layer]
            base = cast(nn.Module, layer.original_layer) if isinstance(layer, CustomMlxLayer) else layer
            local.append((gid, base))
    mx.eval(list(slices.values()))
    sink = TapSink(slices, fc_weight.shape[0])
    for gid, base in local:
        cls = type(base)
        if cls.__name__.startswith("DFlashTap"):
            tapped = cls
        else:
            tapped = _TAP_CLASSES.setdefault(cls, _tap_class(cls))
        base.__class__ = tapped
        setattr(base, "_dflash_sink", sink)  # noqa: B010 - plain attribute, not a parameter
        setattr(base, "_dflash_layer_id", gid)  # noqa: B010
    return sink
