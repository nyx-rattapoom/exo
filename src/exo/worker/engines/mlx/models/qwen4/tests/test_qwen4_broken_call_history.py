# pyright: reportAny=false
"""A call with broken arguments in the conversation (a reply cut off inside a call leaves one)
must not fail the requests after it. (Needs MLX: the prompt code imports it.)"""

import json
from pathlib import Path
from typing import Any, cast

import pytest
from mlx_lm.tokenizer_utils import TokenizerWrapper
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from exo.api.adapters.chat_completions import chat_request_to_text_generation
from exo.api.adapters.claude import claude_request_to_text_generation
from exo.api.adapters.responses import responses_request_to_text_generation
from exo.api.types import ChatCompletionRequest
from exo.api.types.claude_api import ClaudeMessagesRequest
from exo.api.types.openai_responses import ResponsesRequest
from exo.shared.types.text_generation import TextGenerationTaskParams
from exo.worker.engines.mlx.utils_mlx import apply_chat_template

TEMPLATE = Path(__file__).parents[1] / "qwen4_chat_template.jinja"
MODEL = "test/qwen4"


@pytest.fixture(scope="module")
def tokenizer() -> TokenizerWrapper:
    fast = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"?": 0}, unk_token="?")), unk_token="?"
    )
    fast.chat_template = TEMPLATE.read_text()
    return TokenizerWrapper(cast(Any, fast))


async def _chat(arguments: str) -> TextGenerationTaskParams:
    call = {
        "id": "c1",
        "type": "function",
        "function": {"name": "weather", "arguments": arguments},
    }
    return await chat_request_to_text_generation(
        ChatCompletionRequest.model_validate(
            {
                "model": MODEL,
                "messages": [
                    {"role": "user", "content": "Weather in Oslo?"},
                    {"role": "assistant", "content": None, "tool_calls": [call]},
                    {"role": "tool", "tool_call_id": "c1", "content": "bad JSON"},
                ],
            }
        )
    )


async def _responses(arguments: str) -> TextGenerationTaskParams:
    return await responses_request_to_text_generation(
        ResponsesRequest.model_validate(
            {
                "model": MODEL,
                "input": [
                    {"role": "user", "content": "Weather in Oslo?"},
                    {
                        "type": "function_call",
                        "call_id": "c1",
                        "name": "weather",
                        "arguments": arguments,
                    },
                    {
                        "type": "function_call_output",
                        "call_id": "c1",
                        "output": "bad JSON",
                    },
                ],
            }
        )
    )


def _call_in(prompt: str) -> str:
    """The parameters of the prompt's one call"""
    _, _, after = prompt.partition("<function=weather>\n")
    parameters, end, _ = after.partition("</function>")
    assert end
    return parameters


BROKEN = [
    '{"city": "Os',
    '{"city": "Oslo"',
    "Oslo",
    "[1, 2]",
    "5",
    '"Oslo"',
    '"{\\"city\\": \\"Oslo\\"}"',
    "[" * 100_000,
    '{"count": ' + "9" * 5000 + "}",
    # JSON for half a character, which can't be written in a prompt
    '{"city": "\\ud83d"}',
]


@pytest.mark.parametrize("request_with", [_chat, _responses])
@pytest.mark.parametrize("arguments", BROKEN, ids=lambda text: text[:16])
async def test_the_model_sees_what_was_broken(
    arguments: str, request_with: Any, tokenizer: TokenizerWrapper
):
    prompt = apply_chat_template(tokenizer, await request_with(arguments))

    assert _call_in(prompt) == (
        f"<parameter=invalid_arguments>\n{arguments}\n</parameter>\n"
    )
    assert "bad JSON" in prompt
    prompt.encode()


@pytest.mark.parametrize("request_with", [_chat, _responses])
@pytest.mark.parametrize("arguments", ["", " \n", "null", "{}"])
async def test_a_call_without_arguments_stays_one(
    arguments: str, request_with: Any, tokenizer: TokenizerWrapper
):
    prompt = apply_chat_template(tokenizer, await request_with(arguments))

    assert _call_in(prompt) == ""


GOOD = {
    "city": "Oslo",
    "days": 9007199254740993,
    "note": "ø 🌊",
    "at": {"x": [1, None]},
}


async def test_good_arguments_give_the_same_prompt_in_every_format(
    tokenizer: TokenizerWrapper,
):
    claude = await claude_request_to_text_generation(
        ClaudeMessagesRequest.model_validate(
            {
                "model": MODEL,
                "max_tokens": 9,
                "messages": [
                    {"role": "user", "content": "Weather in Oslo?"},
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "c1",
                                "name": "weather",
                                "input": GOOD,
                            }
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "c1",
                                "content": "Rain",
                            }
                        ],
                    },
                ],
            }
        )
    )
    text = json.dumps(GOOD)
    # Written out, so that a change of the prompt (and a lost prompt cache) shows
    expected = (
        "<parameter=city>\nOslo\n</parameter>\n"
        "<parameter=days>\n9007199254740993\n</parameter>\n"
        "<parameter=note>\nø 🌊\n</parameter>\n"
        '<parameter=at>\n{"x": [1, null]}\n</parameter>\n'
    )
    for params in (await _chat(text), await _responses(text), claude):
        assert _call_in(apply_chat_template(tokenizer, params)) == expected
