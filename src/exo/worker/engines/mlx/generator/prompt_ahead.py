"""Telling a model which prompt prefill is about to read, for models that prepare the next
chunk on the host while the GPU works on this one (qwen4_exp's n-gram rows)."""

from collections.abc import Generator
from contextlib import contextmanager
from typing import Protocol, runtime_checkable

import mlx.core as mx

from exo.worker.engines.mlx.types import Model


@runtime_checkable
class ReadsPromptAhead(Protocol):
    def announce_prompt(self, tokens: mx.array, chunk: int) -> None:
        """Prefill is about to read ``tokens`` in chunks of up to ``chunk`` tokens."""
        ...

    def forget_prompt(self) -> None:
        """The announced prompt has been read, or won't be."""
        ...


@contextmanager
def announced_prompt(
    model: Model, tokens: mx.array, chunk: int
) -> Generator[None, None, None]:
    """Announce ``tokens`` to a model that can prepare their chunks, until the block ends
    (also when prefill is cancelled or fails)."""
    if not isinstance(model, ReadsPromptAhead):
        yield
        return
    model.announce_prompt(tokens, chunk)
    try:
        yield
    finally:
        model.forget_prompt()
