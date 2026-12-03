"""Attach the DFlash runtime (draft + taps + GDN capture) to a loaded, sharded model."""

from __future__ import annotations

from typing import cast

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.qwen3_5 import Qwen3_5TextModel

from exo.worker.engines.mlx.auto_parallel import get_inner_model
from exo.worker.engines.mlx.dflash.config import dflash_settings
from exo.worker.engines.mlx.dflash.decode import DflashRuntime, attach_dflash_runtime
from exo.worker.engines.mlx.dflash.draft import DraftConfig, DraftModel, load_draft
from exo.worker.engines.mlx.dflash.taps import install_taps
from exo.worker.engines.mlx.mtp.attach import _all_ranks_ok, _text_model  # pyright: ignore[reportPrivateUsage]
from exo.worker.engines.mlx.mtp.gdn_rollback import install_gdn_capture
from exo.worker.runner.bootstrap import logger


def maybe_attach_dflash(
    model: nn.Module,
    group: mx.distributed.Group | None,
    is_last_rank: bool,
    start_layer: int,
) -> bool:
    """Wire DFlash into ``model`` when ``EXO_DFLASH_DRAFT`` is set and the model
    is a Qwen3.5/3.6 text model. Every rank loads the draft config and the
    ``fc`` weight (for its tap slices); only the last rank keeps the draft
    layers. Returns True when attached (callers then skip MTP)."""
    settings = dflash_settings()
    if settings is None:
        return False
    text_model = _text_model(model)
    inner = get_inner_model(model)
    if text_model is None or not isinstance(inner, Qwen3_5TextModel):
        logger.warning(f"DFlash requested but {type(model).__name__} is not a Qwen3.5/3.6 text model")
        return False

    draft: DraftModel | None = None
    fc_weight: mx.array | None = None
    cfg: DraftConfig | None = None
    try:
        cfg = DraftConfig.from_dir(settings.draft_dir)
        if is_last_rank:
            draft = load_draft(settings.draft_dir, settings.bits)
            fc_weight = draft.fc.weight
        else:
            weights = cast(dict[str, mx.array], mx.load(str(next(iter(sorted(settings.draft_dir.glob("*.safetensors")))))))
            fc_weight = weights["fc.weight"]
    except Exception:
        logger.opt(exception=True).warning(f"DFlash draft unavailable at {settings.draft_dir}")
    ok = cfg is not None and fc_weight is not None and (draft is not None or not is_last_rank)
    if not _all_ranks_ok(ok, group):
        logger.warning("DFlash draft unavailable on some rank; DFlash disabled")
        return False
    assert cfg is not None and fc_weight is not None

    layers = cast(list[nn.Module], model.layers)
    gdn = install_gdn_capture(layers)
    target_hidden = fc_weight.shape[1] // len(cfg.target_layer_ids)
    taps = install_taps(layers, start_layer, cfg.target_layer_ids, fc_weight, target_hidden)
    del fc_weight
    rt = DflashRuntime(
        block=settings.block,
        window=settings.window,
        sink=settings.sink,
        inner=inner,
        lm_head=text_model.lm_head,
        gdn=gdn,
        taps=taps,
        group=group,
        is_drafting_rank=is_last_rank,
        draft=draft,
        log_every=settings.log_every,
    )
    attach_dflash_runtime(model, rt)
    logger.info(
        f"DFlash config: {{'block': {settings.block}, 'window': {settings.window}, "
        f"'sink': {settings.sink}, 'bits': {settings.bits}, 'drafting_rank': {is_last_rank}, "
        f"'start_layer': {start_layer}, 'local_taps': {taps.n_local}, "
        f"'gdn_layers': {len(gdn.layers)}, 'draft_loaded': {draft is not None}}}"
    )
    return True
