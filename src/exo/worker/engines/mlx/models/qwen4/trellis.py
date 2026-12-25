"""Qwen4 MoE checkpoints in oMLX's oQh format version 2 (trellis codes), e.g.
zviratko/Qwen4-35B-A3B-Uncensored-oQ4h-mtp.

Such a checkpoint (``config.json`` ``omlx_oqh.version == 2``) stores the decoder
projections (attention, Gated DeltaNet, QSA indexer, PLE key/value) as trellis matrices
(``<path>.tq_words`` / ``tq_rscale`` / ``tq_isign`` / ``tq_osign``), and each layer's
experts as stacks under ``mlp.switch_mlp.gate_up_proj`` / ``down_proj`` (gate and up rows
of each expert as one ``[2I, H]`` matrix, with one input sign vector shared by every
expert and by the shared expert's gate_up) and ``mlp.shared_expert.gate_up_proj`` /
``down_proj``. Everything else (embeddings, LM head, hyper-connections, router, shared
expert gate, small Gated DeltaNet projections, MTP head) is affine as in the oQe
conversions and loads as before.

``swap_trellis_modules`` replaces the matching modules before the weights load (from
``Model.sanitize``, which mlx-lm's load_model calls before quantizing and loading):
- each trellis projection by a ``TrellisLinear`` (exo.worker.engines.mlx.trellis);
- each MoE block with trellis experts by a ``TrellisSparseMoeBlock``: the router, its
  softmax and top-k are the plain block's (in float32, moe_router.route_top_k), then the
  routed and shared experts run in oMLX's trellis MoE kernels (two launches at decode).
After oMLX's ``omlx/oqh/trellis.py`` (``swap_modules``, ``TrellisMoE``; jundot/omlx at
5872dbca, Apache-2.0). Tensor parallelism doesn't split trellis matrices (their rows are
Hadamard-mixed in blocks of 128); pipeline parallelism loads each stage's layers as usual.
"""

from typing import cast

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_unflatten

from exo.worker.engines.mlx.models.qwen4.row_exact import row_as_in_longer_steps
from exo.worker.engines.mlx.moe_router import route_top_k
from exo.worker.engines.mlx.trellis import moe
from exo.worker.engines.mlx.trellis.linear import (
    WORDS_SUFFIX,
    TrellisLinear,
    TrellisTensors,
)

# config.json omlx_oqh.version of the trellis format
TRELLIS_VERSION = 2
CONFIG_KEY = "omlx_oqh"
_EXPERTS_GATE_UP = ".switch_mlp.gate_up_proj"
_MOE_PATHS = (
    "switch_mlp.gate_up_proj",
    "switch_mlp.down_proj",
    "shared_expert.gate_up_proj",
    "shared_expert.down_proj",
)


def has_trellis_tensors(weights: dict[str, mx.array]) -> bool:
    return any(key.endswith(WORDS_SUFFIX) for key in weights)


def trellis_version(config: dict[str, object] | None) -> object:
    """The ``omlx_oqh.version`` of a checkpoint's config section, or None."""
    if config is None:
        return None
    return config.get("version")


def _bf16_weight(linear: nn.Module) -> mx.array:
    """The (dequantized) weight of a linear, in bfloat16."""
    if isinstance(linear, nn.QuantizedLinear):
        weight = mx.dequantize(
            cast(mx.array, linear["weight"]),
            cast(mx.array, linear["scales"]),
            cast(mx.array | None, linear.get("biases")),
            group_size=cast(int, linear.group_size),
            bits=cast(int, linear.bits),
            mode=cast(str, getattr(linear, "mode", "affine")),  # noqa: B009
        )
        return weight.astype(mx.bfloat16)
    return cast(mx.array, linear["weight"]).astype(mx.bfloat16)


def _experts(tensors: TrellisTensors) -> moe.Experts:
    words, isign, osign = tensors.tq_words, tensors.tq_isign, tensors.tq_osign
    experts = int(words.shape[0])
    return moe.Experts(
        words.reshape(experts, -1),
        tensors.tq_rscale,
        osign.reshape(experts, -1),
        isign.reshape(-1) if isign.ndim == 2 else isign.reshape(experts, -1),
    )


class TrellisSparseMoeBlock(nn.Module):
    """qwen4_exp.SparseMoeBlock with its routed and shared experts trellis coded.

    The router (``gate``) and ``shared_expert_gate`` are the replaced block's modules;
    ``switch_mlp`` and ``shared_expert`` hold the checkpoint's ``gate_up_proj`` /
    ``down_proj`` trellis tensors."""

    gate: nn.Module
    shared_expert_gate: nn.Module
    switch_mlp: nn.Module
    shared_expert: nn.Module

    def __init__(
        self,
        gate: nn.Module,
        shared_expert_gate: nn.Module,
        top_k: int,
        norm_topk_prob: bool,
        path: str,
        weights: dict[str, mx.array],
    ):
        super().__init__()
        self.gate = gate
        self.shared_expert_gate = shared_expert_gate
        self.top_k = top_k
        self.norm_topk_prob = norm_topk_prob
        self.switch_mlp = nn.Module()
        self.shared_expert = nn.Module()
        found: dict[str, str] = {}
        for name in _MOE_PATHS:
            group, projection = name.split(".")
            tensors = TrellisTensors(f"{path}.{name}", weights)
            setattr(self[group], projection, tensors)
            k = tensors.inputs
            if tensors.rot_in != min(k & -k, 4096):
                raise ValueError(
                    f"oQh trellis experts {path}.{name}: input rotation "
                    f"{tensors.rot_in} must be the largest power-of-two block of {k} "
                    "inputs up to 4096"
                )
            if found.setdefault(group, tensors.code) != tensors.code:
                raise ValueError(
                    f"oQh trellis experts {path}.{group}: gate_up and down differ in "
                    "code type"
                )
        self.code = found["switch_mlp"]
        self.shared_code = found["shared_expert"]
        self.row_exact = False  # row_exact.use_exact_rows
        object.__setattr__(self, "_block", None)

    def _tensors(self, group: str, projection: str) -> TrellisTensors:
        tensors = cast(nn.Module, self[group])[projection]
        assert isinstance(tensors, TrellisTensors)
        return tensors

    def kernels(self) -> moe.MoEBlock:
        """The expert launcher, built from the loaded tensors once."""
        block = cast(moe.MoEBlock | None, object.__getattribute__(self, "_block"))
        if block is not None:
            return block
        gate_up = self._tensors("switch_mlp", "gate_up_proj")
        down = self._tensors("switch_mlp", "down_proj")
        shared_gate_up = self._tensors("shared_expert", "gate_up_proj")
        shared_down = self._tensors("shared_expert", "down_proj")
        hidden, inter = gate_up.inputs, down.inputs
        gate = _bf16_weight(self.shared_expert_gate)
        if (
            tuple(gate.shape) != (1, hidden)
            or shared_down.inputs != inter
            or shared_gate_up.outputs != 2 * inter
            or not mx.array_equal(gate_up.tq_isign, shared_gate_up.tq_isign).item()
        ):
            raise ValueError(
                "oQh trellis experts need a [1, hidden] shared_expert_gate and a shared "
                "expert with the routed experts' width and gate_up input signs"
            )
        shared = moe.Shared(
            shared_gate_up.tq_words.reshape(-1),
            shared_gate_up.tq_rscale,
            shared_gate_up.tq_osign.reshape(-1),
            shared_down.tq_words.reshape(-1),
            shared_down.tq_rscale,
            shared_down.tq_osign.reshape(-1),
            shared_down.tq_isign.reshape(-1),
            gate,
        )
        mx.eval(
            shared.gate_up_words,
            shared.down_words,
            gate_up.tq_words,
            down.tq_words,
        )
        block = moe.MoEBlock(
            self.code,
            self.shared_code,
            hidden,
            inter,
            self.top_k,
            _experts(gate_up),
            _experts(down),
            shared,
        )
        object.__setattr__(self, "_block", block)
        return block

    def __call__(self, x: mx.array) -> mx.array:
        logits = (
            row_as_in_longer_steps(self.gate, x) if self.row_exact else self.gate(x)
        )
        probs = mx.softmax(logits.astype(mx.float32), axis=-1)
        # As SparseMoeBlock: the top-k of the float32 probabilities, renormalised
        indices, scores = route_top_k(
            probs,
            self.top_k,
            order="descending",
            normalize=self.norm_topk_prob,
            scores_dtype=logits.dtype,
        )
        return self.kernels()(x, indices, scores)


def swap_trellis_modules(
    model: nn.Module, weights: dict[str, mx.array], version: object
) -> int:
    """Replace the modules whose tensors in ``weights`` (sanitized keys) are trellis
    coded, before the weights load; ``version`` is the config's ``omlx_oqh.version``.
    Returns the number of modules replaced."""
    from exo.worker.engines.mlx.models.qwen4.qwen4_exp import SparseMoeBlock

    paths = sorted(
        key.removesuffix(WORDS_SUFFIX) for key in weights if key.endswith(WORDS_SUFFIX)
    )
    if not paths:
        return 0
    if version != TRELLIS_VERSION:
        raise ValueError(
            f"The checkpoint has oQh trellis tensors but {CONFIG_KEY}.version "
            f"{version!r}; only version {TRELLIS_VERSION} is supported"
        )
    modules = dict(
        cast(
            list[tuple[str, nn.Module]],
            model.named_modules(),  # pyright: ignore[reportUnknownMemberType]
        )
    )
    swapped: dict[str, nn.Module] = {}
    owned: set[str] = set()
    for path in paths:
        if not path.endswith(_EXPERTS_GATE_UP):
            continue
        block_path = path.removesuffix(_EXPERTS_GATE_UP)
        block = modules.get(block_path)
        if not isinstance(block, SparseMoeBlock):
            raise ValueError(
                f"oQh trellis experts {path} have no matching Qwen4 MoE block"
            )
        swapped[block_path] = TrellisSparseMoeBlock(
            block.gate,
            block.shared_expert_gate,
            block.top_k,
            block.norm_topk_prob,
            block_path,
            weights,
        )
        owned.update(f"{block_path}.{name}" for name in _MOE_PATHS)
    for path in paths:
        if path in owned:
            continue
        if not isinstance(modules.get(path), nn.Linear):
            raise ValueError(f"oQh trellis tensor {path} has no matching linear")
        swapped[path] = TrellisLinear(path, weights)
    model.update_modules(  # pyright: ignore[reportUnknownMemberType]
        cast(dict[str, object], tree_unflatten(list(swapped.items())))
    )
    return len(swapped)


def build_trellis_kernels(model: nn.Module) -> int:
    """Build the launchers of every trellis module in ``model`` (after loading and
    sharding, so only this stage's), instead of on their first call. Returns their
    number."""
    count = 0
    for _, module in cast(
        list[tuple[str, nn.Module]],
        model.named_modules(),  # pyright: ignore[reportUnknownMemberType]
    ):
        if isinstance(module, (TrellisLinear, TrellisSparseMoeBlock)):
            _ = module.kernels()
            count += 1
    return count
