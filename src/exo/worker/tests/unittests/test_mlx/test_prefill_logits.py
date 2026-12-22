"""Reading a prompt through a pipeline leaves the logits of its tokens uncomputed: nobody
reads them, and for a large vocabulary they are the largest array of a chunk. Outside
prefill the last cache entry still depends on them, so evaluating it completes the forward.
"""

from collections.abc import Generator
from typing import cast

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_lm.models.cache import KVCache

from exo.worker.engines.mlx.sharding.pipeline import (
    PipelineLastLayer,
    patch_pipeline_model,
    set_pipeline_prefill,
)

ROWS, WIDTH, VOCAB = 512, 8, 50_000
LOGITS_BYTES = ROWS * VOCAB * 4


@pytest.fixture(autouse=True)
def _on_the_cpu() -> Generator[None]:  # pyright: ignore[reportUnusedFunction]
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(device)


class _Layer(nn.Module):
    def __call__(self, x: mx.array, *args: object, **kwargs: object) -> mx.array:
        cast(KVCache, kwargs["cache"]).update_and_fetch(x[:, None], x[:, None])
        return x * 2


def _model() -> nn.Module:
    class TinyModel(nn.Module):  # a class of its own: patch_pipeline_model patches it
        def __init__(self) -> None:
            super().__init__()
            group = mx.distributed.init()
            self.layers = [PipelineLastLayer(_Layer(), r=0, s=1, group=group)]
            self.lm_head = nn.Linear(WIDTH, VOCAB, bias=False)

        def __call__(self, x: mx.array, cache: list[KVCache]) -> mx.array:
            output: mx.array = self.layers[0](x, cache=cache[0])
            return self.lm_head(output)

    model = TinyModel()
    mx.eval(model.parameters())
    return patch_pipeline_model(model, mx.distributed.init())


def _peak_of_reading(model: nn.Module, cache: list[KVCache]) -> int:
    x = mx.ones((1, ROWS, WIDTH))
    mx.eval(x)
    before = mx.get_active_memory()
    mx.reset_peak_memory()
    model(x, cache=cache)
    mx.eval([c.keys for c in cache if c.keys is not None])
    return mx.get_peak_memory() - before


def test_a_prompts_logits_are_only_computed_outside_prefill() -> None:
    model = _model()
    reading, decoding = [KVCache()], [KVCache()]
    set_pipeline_prefill(model, is_prefill=True)
    assert _peak_of_reading(model, reading) < LOGITS_BYTES // 10
    # Asked for, as the prompt's last token's are, they are there
    logits: mx.array = model(mx.ones((1, 1, WIDTH)), cache=reading)
    assert logits.shape == (1, 1, VOCAB) and float(mx.abs(logits).max().item()) > 0
    set_pipeline_prefill(model, is_prefill=False)
    assert _peak_of_reading(model, decoding) >= LOGITS_BYTES
    read, decoded = reading[0].keys, decoding[0].keys
    assert read is not None and decoded is not None
    assert bool(mx.array_equal(read[..., :ROWS, :], decoded[..., :ROWS, :]).item())
