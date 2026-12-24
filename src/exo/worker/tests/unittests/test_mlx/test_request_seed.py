# pyright: reportAny=false
"""The seed a request asks for is the one its reply is sampled with."""

from typing import Any, cast

import mlx.core as mx
import pytest

from exo.shared.types.common import ModelId
from exo.shared.types.text_generation import (
    InputMessage,
    InputMessageContent,
    TextGenerationTaskParams,
)
from exo.worker.engines.mlx.generator.generate import mlx_generate


class _SeededError(Exception):
    pass


@pytest.mark.parametrize("seed", [0, 7])
def test_zero_is_a_seed_like_any_other(seed: int, monkeypatch: pytest.MonkeyPatch):
    used: list[int] = []

    def record(value: int) -> None:
        used.append(value)
        raise _SeededError

    monkeypatch.setattr(mx.random, "seed", record)
    task = TextGenerationTaskParams(
        model=ModelId("test-model"),
        input=[InputMessage(role="user", content=InputMessageContent("Hello"))],
        seed=seed,
    )

    with pytest.raises(_SeededError):
        # It is set before anything else is needed
        next(
            mlx_generate(
                model=cast(Any, None),
                tokenizer=cast(Any, None),
                task=task,
                prompt="Hello",
                kv_prefix_cache=None,
                group=None,
            )
        )

    assert used == [seed]
