# pyright: reportAny=false
"""tool_choice and parallel_tool_calls: what the model is offered and told, and what the
client is guaranteed of its reply."""

import json
from collections.abc import AsyncGenerator
from typing import Any

import pytest
from fastapi import HTTPException

from exo.api.adapters.chat_completions import (
    chat_request_to_text_generation,
    collect_chat_response,
    generate_chat_stream,
)
from exo.api.adapters.claude import claude_request_to_text_generation
from exo.api.adapters.responses import responses_request_to_text_generation
from exo.api.collected_response import request_error
from exo.api.tool_choice import TextChunk, enforce_tool_choice
from exo.api.types import ChatCompletionRequest, ToolCallItem
from exo.api.types.claude_api import ClaudeMessagesRequest
from exo.api.types.openai_responses import ResponsesRequest
from exo.shared.request_errors import TOOL_NOT_CALLED
from exo.shared.types.chunks import (
    ErrorChunk,
    TokenChunk,
    ToolCallChunk,
    ToolCallDeltaChunk,
)
from exo.shared.types.common import CommandId, ModelId
from exo.shared.types.text_generation import TextGenerationTaskParams

MODEL = ModelId("test-model")
SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}}}
NAMED = {"type": "function", "function": {"name": "get_time"}}


def _tool(name: str) -> dict[str, Any]:
    return {"type": "function", "function": {"name": name, "parameters": SCHEMA}}


async def _chat(**fields: object) -> TextGenerationTaskParams:
    return await chat_request_to_text_generation(
        ChatCompletionRequest.model_validate(
            {
                "model": MODEL,
                "messages": [
                    {"role": "system", "content": "Be brief."},
                    {"role": "user", "content": "Hello"},
                ],
                "tools": [_tool("get_weather"), _tool("get_time")],
                **fields,
            }
        )
    )


def _offered(params: TextGenerationTaskParams) -> list[str]:
    return [tool["function"]["name"] for tool in params.tools or []]


def _told(params: TextGenerationTaskParams) -> str:
    return "\n".join(
        str(message["content"])
        for message in params.chat_template_messages or []
        if message["role"] == "system"
    )


@pytest.mark.parametrize("choice", [None, "auto", {"type": "auto"}])
async def test_auto_changes_nothing(choice: object):
    assert await _chat(tool_choice=choice) == await _chat()


async def test_none_offers_no_tools():
    params = await _chat(tool_choice="none")

    assert params.tools is None
    assert params.tool_choice == "none"


async def test_required_keeps_the_tools_and_tells_the_model():
    params = await _chat(tool_choice="required")

    assert _offered(params) == ["get_weather", "get_time"]
    assert params.tool_choice == "required"
    assert _told(params).startswith("Be brief.\n")
    assert "must call" in _told(params)
    assert params.instructions is not None and "must call" in params.instructions


async def test_a_named_function_is_the_only_one_offered():
    params = await _chat(tool_choice=NAMED)

    assert _offered(params) == ["get_time"]
    assert params.tool_choice == "required"
    assert "get_time" in _told(params)


@pytest.mark.parametrize(
    "fields",
    [
        {"tool_choice": {"type": "function", "function": {"name": "missing"}}},
        {"tool_choice": "required", "tools": None},
        {"tool_choice": "required", "tools": []},
        {"tool_choice": "sometimes"},
        {"tool_choice": {"type": "allowed_tools"}},
        {"tool_choice": {"type": "function"}},
    ],
)
async def test_a_choice_that_cannot_be_kept_is_refused(fields: dict[str, object]):
    with pytest.raises(HTTPException) as refused:
        await _chat(**fields)

    assert refused.value.status_code == 400
    assert "tool_choice" in refused.value.detail


@pytest.mark.parametrize(
    ("choice", "offered", "mode"),
    [
        ({"type": "auto"}, ["get_weather", "get_time"], "auto"),
        ({"type": "any"}, ["get_weather", "get_time"], "required"),
        ({"type": "tool", "name": "get_time"}, ["get_time"], "required"),
        ({"type": "none"}, [], "none"),
    ],
)
async def test_the_claude_api_has_the_same_choices(
    choice: dict[str, object], offered: list[str], mode: str
):
    params = await claude_request_to_text_generation(
        ClaudeMessagesRequest.model_validate(
            {
                "model": MODEL,
                "max_tokens": 9,
                "messages": [{"role": "user", "content": "Hello"}],
                "tools": [
                    {"name": name, "input_schema": SCHEMA}
                    for name in ("get_weather", "get_time")
                ],
                "tool_choice": {**choice, "disable_parallel_tool_use": True},
            }
        )
    )

    assert (_offered(params), params.tool_choice) == (offered, mode)
    assert params.parallel_tool_calls is False


@pytest.mark.parametrize(
    ("choice", "offered", "mode"),
    [
        ("required", ["get_weather", "get_time"], "required"),
        ({"type": "function", "name": "get_time"}, ["get_time"], "required"),
        ("none", [], "none"),
    ],
)
async def test_the_responses_api_has_the_same_choices(
    choice: object, offered: list[str], mode: str
):
    params = await responses_request_to_text_generation(
        ResponsesRequest.model_validate(
            {
                "model": MODEL,
                "input": "Hello",
                "tools": [
                    {"type": "function", "name": name, "parameters": SCHEMA}
                    for name in ("get_weather", "get_time")
                ],
                "tool_choice": choice,
                "parallel_tool_calls": False,
            }
        )
    )

    assert (_offered(params), params.tool_choice) == (offered, mode)
    assert params.parallel_tool_calls is False
    if mode == "required":
        assert params.instructions is not None and "must call" in params.instructions


def _token(text: str, finish_reason: str | None = None) -> TokenChunk:
    return TokenChunk.model_validate(
        {
            "model": MODEL,
            "text": text,
            "token_id": 1,
            "usage": None,
            "finish_reason": finish_reason,
        }
    )


OSLO = ToolCallItem(id="a", name="get_weather", arguments='{"city": "Oslo"}')
LIMA = ToolCallItem(id="b", name="get_weather", arguments='{"city": "Lima"}')


def _streamed(calls: list[ToolCallItem]) -> list[TextChunk]:
    """The parts of the calls, as they go out while they are written"""
    return [
        ToolCallDeltaChunk(model=MODEL, index=index, id=call.id, **part)
        for index, call in enumerate(calls)
        for part in ({"name": call.name}, {"arguments": call.arguments[:9]})
    ]


async def _enforced(
    chunks: list[TextChunk], params: TextGenerationTaskParams
) -> list[TextChunk]:
    async def stream() -> AsyncGenerator[TextChunk, None]:
        for chunk in chunks:
            yield chunk

    return [chunk async for chunk in enforce_tool_choice(stream(), params)]


async def test_a_text_answer_where_a_call_is_required_is_reported():
    params = await _chat(tool_choice="required")

    chunks = await _enforced([_token("Hi"), _token("!", "stop")], params)

    assert chunks[0] == _token("Hi")
    assert isinstance(chunks[-1], ErrorChunk)
    assert chunks[-1].error_message == TOOL_NOT_CALLED
    info = request_error(TOOL_NOT_CALLED)
    assert info is not None
    assert (info.code, info.param) == ("tool_use_failed", "tool_choice")


@pytest.mark.parametrize("choice", ["required", "auto"])
async def test_what_keeps_the_choice_goes_through(choice: str):
    params = await _chat(tool_choice=choice)
    called: list[TextChunk] = [
        _token("Sure."),
        *_streamed([OSLO, LIMA]),
        ToolCallChunk(model=MODEL, tool_calls=[OSLO, LIMA], usage=None),
    ]
    # Cut off before it could call: the finish reason says so already
    cut: list[TextChunk] = [_token("Let me", "length")]

    assert await _enforced(called, params) == called
    assert await _enforced(cut, params) == cut


async def _claude(**fields: object) -> TextGenerationTaskParams:
    return await claude_request_to_text_generation(
        ClaudeMessagesRequest.model_validate(
            {
                "model": MODEL,
                "max_tokens": 9,
                "messages": [{"role": "user", "content": "Hello"}],
                "tools": [{"name": "get_time", "input_schema": SCHEMA}],
                **fields,
            }
        )
    )


async def _responses_api(**fields: object) -> TextGenerationTaskParams:
    return await responses_request_to_text_generation(
        ResponsesRequest.model_validate(
            {
                "model": MODEL,
                "input": "Hello",
                "tools": [
                    {"type": "function", "name": "get_time", "parameters": SCHEMA}
                ],
                **fields,
            }
        )
    )


@pytest.mark.parametrize("finish_reason", ["stop", "length", "content_filter"])
async def test_a_text_answer_is_never_an_error_unless_a_call_was_required(
    finish_reason: str,
):
    """Whatever API a request comes from, with or without a tool_choice"""
    chunks: list[TextChunk] = [_token("Hi"), _token("!", finish_reason)]

    for params in (
        await _chat(),
        await _chat(tools=None),
        await _chat(tool_choice="auto"),
        await _chat(tool_choice={"type": "auto"}),
        await _chat(tool_choice="none"),
        await _chat(parallel_tool_calls=False),
        await _claude(),
        await _claude(tool_choice={"type": "auto"}),
        await _claude(tool_choice={"type": "auto", "disable_parallel_tool_use": True}),
        await _claude(tool_choice={"type": "none"}),
        await _responses_api(),
        await _responses_api(tool_choice="auto"),
        await _responses_api(tool_choice="none"),
        # Ollama's requests have no tool_choice: what a request is by default
        TextGenerationTaskParams(model=MODEL, input=[]),
    ):
        assert await _enforced(chunks, params) == chunks


async def test_none_lets_no_call_through():
    params = await _chat(tool_choice="none")

    chunks = await _enforced(
        [
            *_streamed([OSLO]),
            ToolCallChunk(model=MODEL, tool_calls=[OSLO], usage=None),
        ],
        params,
    )

    (last,) = chunks
    assert isinstance(last, TokenChunk)
    assert (last.text, last.finish_reason) == ("", "stop")


async def _events(chunks: list[TextChunk]) -> list[dict[str, Any]]:
    async def stream() -> AsyncGenerator[TextChunk, None]:
        for chunk in chunks:
            yield chunk

    return [
        json.loads(line.removeprefix("data: "))["choices"][0]
        async for line in generate_chat_stream(CommandId("c"), stream())
        if line.startswith("data: {")
    ]


@pytest.mark.parametrize("finish_reason", ["tool_calls", "length"])
async def test_one_call_at_a_time(finish_reason: str):
    params = await _chat(parallel_tool_calls=False)
    second_was_cut = finish_reason == "length"
    final = ToolCallChunk.model_validate(
        {
            "model": MODEL,
            "tool_calls": [OSLO] if second_was_cut else [OSLO, LIMA],
            "usage": None,
            "finish_reason": finish_reason,
        }
    )

    chunks = await _enforced([*_streamed([OSLO, LIMA]), final], params)
    events = await _events(chunks)

    parts: list[dict[str, Any]] = []
    for event in events:
        parts.extend(event["delta"].get("tool_calls") or [])
    assert {part["index"] for part in parts} == {0}
    assert "".join(p["function"].get("arguments") or "" for p in parts) == (
        OSLO.arguments
    )
    # The one call the client asked for is whole
    assert events[-1]["finish_reason"] == "tool_calls"


async def test_benchmarks_are_left_alone():
    """Their text isn't parsed for calls, so none would ever be found"""
    params = (await _chat(tool_choice="required")).model_copy(update={"bench": True})
    chunks: list[TextChunk] = [_token("<tool_call>", "stop")]

    assert await _enforced(chunks, params) == chunks


async def test_a_reply_cut_off_after_a_whole_call_says_so():
    chunk = ToolCallChunk(
        model=MODEL, tool_calls=[OSLO], usage=None, finish_reason="length"
    )

    async def stream() -> AsyncGenerator[ToolCallChunk, None]:
        yield chunk

    (body,) = [b async for b in collect_chat_response(CommandId("c"), stream())]
    choice = json.loads(body)["choices"][0]
    assert choice["finish_reason"] == "length"
    assert choice["message"]["tool_calls"][0]["function"]["arguments"] == OSLO.arguments
    assert (await _events([chunk]))[-1]["finish_reason"] == "length"
    streamed = await _events([*_streamed([OSLO]), chunk])
    assert streamed[-1]["finish_reason"] == "length"


async def test_a_client_that_hangs_up_ends_the_generation_at_once():
    closed = False

    async def stream() -> AsyncGenerator[TextChunk, None]:
        nonlocal closed
        try:
            while True:
                yield _token("more")
        finally:
            closed = True

    held = enforce_tool_choice(stream(), await _chat())
    await anext(held)
    await held.aclose()

    assert closed


SEARCH = ToolCallItem(id="s", name="search", arguments='{"city": "Oslo"}')
TIME = ToolCallItem(id="t", name="get_time", arguments='{"city": "Lima"}')
# An earlier turn called search, which this request doesn't offer
HISTORY = [
    {"role": "user", "content": "Look up Oslo"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "s0",
                "type": "function",
                "function": {"name": "search", "arguments": '{"city": "Oslo"}'},
            }
        ],
    },
    {"role": "tool", "tool_call_id": "s0", "content": "Cold"},
    {"role": "user", "content": "And the time?"},
]


async def _forced_with_history() -> list[TextGenerationTaskParams]:
    return [
        await _chat(messages=HISTORY, tool_choice=NAMED),
        await _chat(messages=HISTORY, tool_choice="required"),
        await _claude(tool_choice={"type": "tool", "name": "get_time"}),
        await _claude(tool_choice={"type": "any"}),
    ]


@pytest.mark.parametrize("streamed", [True, False])
async def test_a_forced_choice_lets_no_call_to_another_function_through(
    streamed: bool,
):
    final = ToolCallChunk(model=MODEL, tool_calls=[SEARCH], usage=None)
    reply: list[TextChunk] = [*_streamed([SEARCH]), final] if streamed else [final]

    for params in await _forced_with_history():
        chunks = await _enforced(reply, params)

        (last,) = chunks
        assert isinstance(last, ErrorChunk)
        assert last.error_message == TOOL_NOT_CALLED


# What the runner sends for a call to search and then one to get_time: a call to a tool
# it doesn't know the parameters of is only parsed whole, and the one that streams has
# the index it has among all the calls
AFTER_A_WHOLE_CALL: list[TextChunk] = [
    ToolCallDeltaChunk(model=MODEL, index=1, id=TIME.id, name=TIME.name),
    ToolCallDeltaChunk(model=MODEL, index=1, id=TIME.id, arguments=TIME.arguments[:9]),
    ToolCallDeltaChunk(model=MODEL, index=1, id=TIME.id, arguments=TIME.arguments[9:]),
    ToolCallChunk(model=MODEL, tool_calls=[SEARCH, TIME], usage=None),
]


def _client_calls(events: list[dict[str, Any]]) -> dict[int, dict[str, str]]:
    """The tool calls a Chat Completions client puts together from the stream"""
    calls: dict[int, dict[str, str]] = {}
    for event in events:
        parts: list[dict[str, Any]] = event["delta"].get("tool_calls") or []
        for part in parts:
            call = calls.setdefault(part["index"], {"name": "", "arguments": ""})
            call["name"] += part["function"].get("name") or ""
            call["arguments"] += part["function"].get("arguments") or ""
    return calls


async def test_one_call_at_a_time_after_a_call_that_did_not_stream():
    params = await _chat(parallel_tool_calls=False)

    events = await _events(await _enforced(AFTER_A_WHOLE_CALL, params))

    assert _client_calls(events) == {
        0: {"name": TIME.name, "arguments": TIME.arguments}
    }
    assert events[-1]["finish_reason"] == "tool_calls"


async def test_one_call_at_a_time_cut_off_in_the_call_that_streamed_says_so():
    """The whole first call didn't stream; the length limit cut off the second"""
    params = await _chat(parallel_tool_calls=False)
    reply: list[TextChunk] = [
        *AFTER_A_WHOLE_CALL[:2],
        ToolCallChunk(
            model=MODEL, tool_calls=[SEARCH], usage=None, finish_reason="length"
        ),
    ]

    events = await _events(await _enforced(reply, params))

    assert _client_calls(events) == {
        0: {"name": TIME.name, "arguments": TIME.arguments[:9]}
    }
    assert events[-1]["finish_reason"] == "length"


async def test_a_forced_choice_keeps_the_allowed_call_beside_another():
    for params in await _forced_with_history():
        events = await _events(await _enforced(AFTER_A_WHOLE_CALL, params))

        assert _client_calls(events) == {
            0: {"name": TIME.name, "arguments": TIME.arguments}
        }
        assert events[-1]["finish_reason"] == "tool_calls"

    reply: list[TextChunk] = [
        *_streamed([SEARCH, TIME]),
        ToolCallChunk(model=MODEL, tool_calls=[SEARCH, TIME], usage=None),
    ]
    for params in await _forced_with_history():
        events = await _events(await _enforced(reply, params))

        parts: list[dict[str, Any]] = []
        for event in events:
            parts.extend(event["delta"].get("tool_calls") or [])
        assert {part["index"] for part in parts} == {0}
        assert {part.get("id") for part in parts} <= {TIME.id, None}
        assert [p["function"]["name"] for p in parts if "name" in p["function"]] == [
            "get_time"
        ]
        assert "".join(p["function"].get("arguments") or "" for p in parts) == (
            TIME.arguments
        )
        assert events[-1]["finish_reason"] == "tool_calls"


async def test_auto_lets_a_call_to_another_function_through():
    reply: list[TextChunk] = [
        *_streamed([SEARCH]),
        ToolCallChunk(model=MODEL, tool_calls=[SEARCH], usage=None),
    ]
    params = await _chat(messages=HISTORY)

    assert await _enforced(reply, params) == reply


async def test_auto_keeps_the_index_of_a_call_after_one_that_did_not_stream():
    """The first call parsed only whole; the second streamed at its own index, 1"""
    for params in (await _chat(messages=HISTORY), await _chat(tool_choice="auto")):
        assert await _enforced(AFTER_A_WHOLE_CALL, params) == AFTER_A_WHOLE_CALL
