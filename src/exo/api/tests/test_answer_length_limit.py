"""max_completion_tokens is what OpenAI's clients now call max_tokens."""

import pytest

from exo.api.adapters.chat_completions import chat_request_to_text_generation
from exo.api.types import BenchChatCompletionRequest, ChatCompletionRequest


@pytest.mark.parametrize("kind", [ChatCompletionRequest, BenchChatCompletionRequest])
@pytest.mark.parametrize(
    ("limits", "expected"),
    [
        ({}, None),
        ({"max_tokens": 9}, 9),
        ({"max_completion_tokens": 6}, 6),
        ({"max_completion_tokens": 6, "max_tokens": 9}, 6),
        ({"max_completion_tokens": 9, "max_tokens": 6}, 9),
        ({"max_completion_tokens": None, "max_tokens": 9}, 9),
    ],
)
async def test_the_answer_length_limit_under_either_name(
    limits: dict[str, int | None],
    expected: int | None,
    kind: type[ChatCompletionRequest],
):
    request = kind.model_validate(
        {
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            **limits,
        }
    )

    params = await chat_request_to_text_generation(request)

    assert params.max_output_tokens == expected
