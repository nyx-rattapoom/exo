"""What the qwen4_exp architecture loads after its weights (Architecture.post_load), for
Qwen4 MoE and Qwen3.8-Flash-Next (qwen3 family) alike."""

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from exo.download.download_utils import build_ngram_table_path
from exo.shared.models.model_cards import ModelCard
from exo.worker.engines.mlx.models.qwen4.qwen4_exp import Model as Qwen4ExpModel
from exo.worker.engines.mlx.models.qwen4.qwen4_exp import precompile_hyper_connections
from exo.worker.engines.mlx.models.qwen4.qwen4_exp_mtp import attach_mtp
from exo.worker.engines.mlx.models.qwen4.row_exact import use_exact_rows
from exo.worker.engines.mlx.models.qwen4.trellis import build_trellis_kernels
from exo.worker.engines.mlx.sharding.pipeline import PipelineLastLayer


def attach_ngram_table(model: nn.Module, model_path: Path, card: ModelCard) -> None:
    assert isinstance(model, Qwen4ExpModel)
    # The card's ngram_table: the table of another conversion of the model (e.g. 8-bit)
    table_repo = card.ngram_table_repo()
    model.attach_ngram_table(
        model_path,
        table_path=None if table_repo is None else build_ngram_table_path(table_repo),
    )
    # The MTP head for speculative decoding: converted, or the checkpoint's own when it
    # loads as stored (qwen4_exp_mtp.attach_mtp)
    attach_mtp(model, model_path)
    # oQh v2: this stage's trellis launchers, now rather than on the first request
    build_trellis_kernels(model)
    # Decode steps of any size give a token the same bits: before the traces below
    last = model.layers[-1]
    use_exact_rows(model, last.group if isinstance(last, PipelineLastLayer) else None)
    # The compiled hyper-connection calls, traced now rather than on the first request
    roots: list[nn.Module] = [model]
    tracker = model.language_model.mtp
    if tracker is not None:
        roots.append(tracker.head)
    streams_dtype = model.language_model.model.embed_tokens(mx.array([[0]])).dtype
    traced = precompile_hyper_connections(roots, streams_dtype)
    if traced:
        from exo.worker.runner.bootstrap import logger

        logger.info(f"qwen4_exp: compiled the hyper-connections of {traced} modules")
