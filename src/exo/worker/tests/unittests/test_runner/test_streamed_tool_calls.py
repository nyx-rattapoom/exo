# pyright: reportAny=false
"""A tool call streams while the model writes it: a client of a streaming request sees the
call's name, then its arguments growing, instead of nothing until the call is complete.
(Needs MLX: the output parsers import mlx_lm.)"""

import json
from collections.abc import AsyncGenerator, Generator
from typing import Any

from mlx_lm.tool_parsers import qwen3_coder

from exo.api.adapters.chat_completions import generate_chat_stream
from exo.api.adapters.claude import (
    claude_request_to_text_generation,
    generate_claude_stream,
)
from exo.api.adapters.responses import (
    generate_responses_stream,
    responses_request_to_text_generation,
)
from exo.api.types import FinishReason
from exo.api.types.claude_api import (
    ClaudeMessage,
    ClaudeMessagesRequest,
    ClaudeToolDefinition,
)
from exo.api.types.openai_responses import ResponsesRequest
from exo.shared.models.model_cards import ModelId
from exo.shared.types.chunks import (
    ErrorChunk,
    GenerationChunk,
    PrefillProgressChunk,
    TokenChunk,
    ToolCallChunk,
    ToolCallDeltaChunk,
)
from exo.shared.types.common import CommandId
from exo.shared.types.text_generation import TextGenerationTaskParams
from exo.shared.types.worker.runner_response import (
    GenerationResponse,
    ToolCallDeltaResponse,
    ToolCallResponse,
)
from exo.worker.runner.llm_inference.model_output_parsers import (
    ParsedResponse,
    map_responses_to_chunks,
    parse_tool_calls,
)
from exo.worker.runner.llm_inference.tool_parsers import (
    make_json_parser,
    make_mlx_parser,
)

MODEL = ModelId("test-model")

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "write",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout": {"type": "integer"},
                },
                "required": ["command"],
            },
        },
    },
]


# What exo builds for Qwen3-Coder style models (Qwen4 among them)
QWEN_PARSER = make_mlx_parser(
    qwen3_coder.tool_call_start, qwen3_coder.tool_call_end, qwen3_coder.parse_tool_call
)

PAGE = "<!DOCTYPE html>\n<html>\n" + "".join(
    f'  <p class="row">Row {i}: "quoted" \\ & <b>bold</b></p>\n' for i in range(300)
)


def _write_call(path: str, content: str) -> str:
    return (
        "<tool_call>\n<function=write>\n<parameter=path>\n"
        f"{path}\n</parameter>\n<parameter=content>\n{content}\n</parameter>\n"
        "</function>\n</tool_call>"
    )


def _tokens(text: str, size: int) -> list[str]:
    """`text` as a model writes it: the tool-call tags are tokens of their own"""
    tokens: list[str] = []
    for i, piece in enumerate(text.split("<tool_call>")):
        if i > 0:
            tokens.append("<tool_call>")
        body, end, rest = piece.partition("</tool_call>")
        tokens.extend(body[j : j + size] for j in range(0, len(body), size))
        if end:
            tokens.append(end)
        tokens.extend(rest[j : j + size] for j in range(0, len(rest), size))
    return tokens


def _responses(tokens: list[str]) -> Generator[GenerationResponse | None]:
    for i, text in enumerate(tokens):
        yield GenerationResponse(text=text, token=i, usage=None)
    # The end-of-turn token
    yield GenerationResponse(
        text="", token=len(tokens), finish_reason="stop", usage=None
    )


def _parse(tokens: list[str], stream: bool = True) -> list[ParsedResponse]:
    return [
        response
        for response in parse_tool_calls(
            _responses(tokens), QWEN_PARSER, TOOLS, stream_arguments=stream
        )
        if response is not None
    ]


def test_a_large_call_streams_its_name_then_its_arguments():
    tokens = _tokens("Let me write it.\n" + _write_call("index.html", PAGE), 4)

    results = _parse(tokens)

    deltas = [r for r in results if isinstance(r, ToolCallDeltaResponse)]
    calls = [r for r in results if isinstance(r, ToolCallResponse)]
    assert len(calls) == 1 and len(calls[0].tool_calls) == 1
    call = calls[0].tool_calls[0]
    assert json.loads(call.arguments) == {"path": "index.html", "content": PAGE}
    # The name first, as soon as it is known, then the arguments in many parts
    assert deltas[0].name == "write" and deltas[0].arguments == ""
    assert all(
        isinstance(r, GenerationResponse) for r in results[: results.index(deltas[0])]
    )
    assert len(deltas) > len(tokens) // 2
    assert all(d.index == 0 and d.id == call.id for d in deltas)
    sent = "".join(d.arguments for d in deltas)
    assert call.arguments.startswith(sent)
    assert len(call.arguments) - len(sent) < 20


def test_several_calls_stream_under_their_own_index_and_id():
    text = (
        _write_call("a.txt", "first file " * 50)
        + "\n"
        + (
            "<tool_call>\n<function=bash>\n<parameter=command>\nls -la /tmp && echo done\n"
            "</parameter>\n<parameter=timeout>\n30\n</parameter>\n</function>\n</tool_call>"
        )
    )

    results = _parse(_tokens(text, 3))

    calls = [r for r in results if isinstance(r, ToolCallResponse)]
    assert len(calls) == 1
    first, second = calls[0].tool_calls
    assert first.name == "write" and second.name == "bash"
    assert first.id != second.id
    assert json.loads(second.arguments) == {
        "command": "ls -la /tmp && echo done",
        "timeout": 30,
    }
    for index, call in enumerate(calls[0].tool_calls):
        deltas = [
            r
            for r in results
            if isinstance(r, ToolCallDeltaResponse) and r.index == index
        ]
        assert deltas[0].name == call.name
        assert all(d.id == call.id for d in deltas)
        assert call.arguments.startswith("".join(d.arguments for d in deltas))


def test_without_streaming_the_call_is_parsed_as_before():
    tokens = _tokens(_write_call("index.html", PAGE), 4)

    streamed = _parse(tokens)
    collected = _parse(tokens, stream=False)

    assert not any(isinstance(r, ToolCallDeltaResponse) for r in collected)

    def parsed_calls(results: list[ParsedResponse]) -> list[tuple[str, str]]:
        return [
            (call.name, call.arguments)
            for r in results
            if isinstance(r, ToolCallResponse)
            for call in r.tool_calls
        ]

    assert parsed_calls(collected) == parsed_calls(streamed)
    assert len(parsed_calls(collected)) == 1


def test_a_json_call_still_goes_out_once_complete():
    text = '<tool_call>\n{"name": "bash", "arguments": {"command": "ls"}}\n</tool_call>'

    results = [
        r
        for r in parse_tool_calls(
            _responses(_tokens(text, 3)),
            make_json_parser(),
            TOOLS,
            stream_arguments=True,
        )
        if r is not None
    ]

    assert not any(isinstance(r, ToolCallDeltaResponse) for r in results)
    calls = [r for r in results if isinstance(r, ToolCallResponse)]
    assert calls[0].tool_calls[0].name == "bash"


async def _chunk_stream(
    chunks: list[GenerationChunk],
) -> AsyncGenerator[
    PrefillProgressChunk | ErrorChunk | ToolCallChunk | ToolCallDeltaChunk | TokenChunk,
    None,
]:
    for chunk in chunks:
        assert not isinstance(chunk, PrefillProgressChunk)
        if isinstance(
            chunk, (TokenChunk, ToolCallChunk, ToolCallDeltaChunk, ErrorChunk)
        ):
            yield chunk


async def test_a_streaming_client_puts_the_parsed_call_together():
    """From the model's tokens to the Chat Completions stream a client reads"""
    tokens = _tokens(
        "Sure.\n"
        + _write_call("site/index.html", PAGE)
        + "\n<tool_call>\n<function=bash>\n<parameter=command>\nopen site/index.html\n"
        "</parameter>\n</function>\n</tool_call>",
        5,
    )
    chunks = [
        chunk
        for response in _parse(tokens)
        if (chunk := map_responses_to_chunks(response, MODEL)) is not None
    ]
    parsed = next(c for c in chunks if isinstance(c, ToolCallChunk)).tool_calls

    lines = [
        line
        async for line in generate_chat_stream(
            CommandId("streamed-call"), _chunk_stream(chunks)
        )
    ]

    events: list[dict[str, Any]] = [
        json.loads(line.removeprefix("data: "))
        for line in lines
        if line.startswith("data: {")
    ]
    calls: dict[int, dict[str, str]] = {}
    for event in events:
        parts: list[dict[str, Any]] = (
            event["choices"][0]["delta"].get("tool_calls") or []
        )
        for part in parts:
            call = calls.setdefault(
                part["index"], {"id": "", "name": "", "arguments": ""}
            )
            call["id"] += part.get("id", "")
            function: dict[str, str] = part["function"]
            call["name"] += function.get("name", "")
            call["arguments"] += function.get("arguments", "")
    assert calls == {
        index: {"id": tool.id, "name": tool.name, "arguments": tool.arguments}
        for index, tool in enumerate(parsed)
    }
    assert json.loads(calls[0]["arguments"])["content"] == PAGE
    # The client hears of the call long before it is complete
    with_tool_calls = [
        i for i, e in enumerate(events) if e["choices"][0]["delta"].get("tool_calls")
    ]
    assert len(with_tool_calls) > len(tokens) // 2
    assert events[-1]["choices"][0]["finish_reason"] == "tool_calls"
    assert lines[-1] == "data: [DONE]\n\n"


def _write_without_path(content: str) -> str:
    """A write call the model got wrong: it has no path, which the tool requires, so
    it doesn't parse once complete, though it starts out like any other"""
    return (
        "<tool_call>\n<function=write>\n<parameter=content>\n"
        f"{content}\n</parameter>\n</function>\n</tool_call>"
    )


async def _client_view(
    tokens: list[str], finish_reason: FinishReason = "stop"
) -> tuple[dict[int, dict[str, str]], str, str | None]:
    """What a Chat Completions client puts together from the stream: its tool calls by
    index, its content and the reply's finish reason"""

    def responses() -> Generator[GenerationResponse | None]:
        for i, text in enumerate(tokens):
            yield GenerationResponse(text=text, token=i, usage=None)
        yield GenerationResponse(
            text="", token=len(tokens), finish_reason=finish_reason, usage=None
        )

    chunks = [
        chunk
        for response in parse_tool_calls(
            responses(), QWEN_PARSER, TOOLS, stream_arguments=True
        )
        if (chunk := map_responses_to_chunks(response, MODEL)) is not None
    ]
    events: list[dict[str, Any]] = [
        json.loads(line.removeprefix("data: "))
        async for line in generate_chat_stream(
            CommandId("client-view"), _chunk_stream(chunks)
        )
        if line.startswith("data: {")
    ]
    calls: dict[int, dict[str, str]] = {}
    content = ""
    finish: str | None = None
    for event in events:
        choice: dict[str, Any] = event["choices"][0]
        delta: dict[str, Any] = choice["delta"]
        content += delta.get("content") or ""
        finish = choice.get("finish_reason") or finish
        parts: list[dict[str, Any]] = delta.get("tool_calls") or []
        for part in parts:
            call = calls.setdefault(
                part["index"], {"id": "", "name": "", "arguments": ""}
            )
            call["id"] += part.get("id", "")
            function: dict[str, str] = part["function"]
            call["name"] += function.get("name", "")
            call["arguments"] += function.get("arguments", "")
    return calls, content, finish


BASH_CALL = (
    "<tool_call>\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n"
    "</function>\n</tool_call>"
)


async def test_a_call_after_one_that_streamed_and_failed_keeps_its_own_index():
    tokens = _tokens(_write_without_path(PAGE) + "\n" + BASH_CALL, 5)

    calls, content, finish = await _client_view(tokens)

    # The failed call stays where the client has it, the next one is whole at its own
    assert set(calls) == {0, 1}
    assert calls[0]["name"] == "write" and calls[1]["name"] == "bash"
    assert calls[0]["id"] != calls[1]["id"]
    assert json.loads(calls[1]["arguments"]) == {"command": "ls -la"}
    assert "<function=" not in content
    assert finish == "tool_calls"


async def test_a_streamed_call_that_does_not_parse_still_ends_the_reply_as_a_call():
    tokens = _tokens("Writing.\n" + _write_without_path(PAGE), 5)

    calls, content, finish = await _client_view(tokens)

    assert list(calls) == [0] and calls[0]["name"] == "write"
    assert content == "Writing.\n"
    assert finish == "tool_calls"


async def test_a_streamed_call_cut_off_by_max_tokens_is_left_cut_off():
    whole = _write_call("index.html", PAGE)
    parsed = QWEN_PARSER.parse(whole, TOOLS)
    assert parsed is not None
    tokens = _tokens(whole, 5)
    cut = tokens[: len(tokens) // 2]

    calls, content, finish = await _client_view(cut, "length")

    # As OpenAI does: the call as far as it got, no copy of it as text
    assert list(calls) == [0] and calls[0]["name"] == "write"
    assert parsed[0].arguments.startswith(calls[0]["arguments"])
    assert len(calls[0]["arguments"]) > len(PAGE) // 4
    assert content == ""
    assert finish == "length"


def _collected(tokens: list[str], finish_reason: FinishReason) -> list[ParsedResponse]:
    """A reply as it is parsed for a client that doesn't stream"""

    def responses() -> Generator[GenerationResponse | None]:
        for i, text in enumerate(tokens):
            yield GenerationResponse(text=text, token=i, usage=None)
        yield GenerationResponse(
            text="", token=len(tokens), finish_reason=finish_reason, usage=None
        )

    return [
        response
        for response in parse_tool_calls(responses(), QWEN_PARSER, TOOLS)
        if response is not None
    ]


async def test_a_whole_call_before_one_cut_off_by_max_tokens_is_kept():
    tokens = _tokens("Sure.\n" + BASH_CALL + "\n" + _write_call("a.html", PAGE), 5)
    cut = tokens[: len(tokens) // 2]

    calls, content, finish = await _client_view(cut, "length")

    # The first is complete, the second as far as it got
    assert json.loads(calls[0]["arguments"]) == {"command": "ls -la"}
    assert calls[1]["name"] == "write"
    assert content == "Sure.\n\n"
    assert finish == "length"

    *text, last = _collected(cut, "length")
    assert isinstance(last, ToolCallResponse)
    assert last.finish_reason == "length"
    assert [json.loads(c.arguments) for c in last.tool_calls] == [{"command": "ls -la"}]
    assert "".join(r.text for r in text if isinstance(r, GenerationResponse)) == (
        "Sure.\n\n"
    )


def test_the_only_call_cut_off_by_max_tokens_is_not_shown_as_text():
    tokens = _tokens("Sure.\n" + _write_call("index.html", PAGE), 5)

    *text, last = _collected(tokens[: len(tokens) // 2], "length")

    assert "".join(r.text for r in text if isinstance(r, GenerationResponse)) == (
        "Sure.\n"
    )
    assert isinstance(last, GenerationResponse)
    assert (last.text, last.finish_reason) == ("", "length")


def test_a_whole_call_before_one_the_model_left_open_is_kept():
    """The model ended its turn inside a call: that text goes out, as for any call that
    doesn't parse, and the calls before it are still made"""
    open_call = "<tool_call>\n<function=write>\n"

    *text, last = _collected(_tokens(BASH_CALL + open_call, 5), "stop")

    assert isinstance(last, ToolCallResponse)
    assert [c.name for c in last.tool_calls] == ["bash"]
    assert last.finish_reason == "tool_calls"
    assert "".join(r.text for r in text if isinstance(r, GenerationResponse)) == (
        open_call
    )


WRITE_SCHEMA: dict[str, Any] = TOOLS[0]["function"]["parameters"]


async def _claude_stream_text(tokens: list[str], finish_reason: FinishReason) -> str:
    """The text a streaming Claude Messages client reads of the reply"""
    params = await claude_request_to_text_generation(
        ClaudeMessagesRequest(
            model=MODEL,
            max_tokens=100,
            messages=[ClaudeMessage(role="user", content="write the page")],
            stream=True,
            tools=[ClaudeToolDefinition(name="write", input_schema=WRITE_SCHEMA)],
        )
    )
    chunks = _chunks_for(params, tokens, finish_reason)
    text = ""
    async for line in generate_claude_stream(
        CommandId("claude"), MODEL, _whole_calls_stream(chunks)
    ):
        data = line.partition("data: ")[2].strip()
        event: dict[str, Any] = json.loads(data) if data else {}
        if event.get("type") == "content_block_delta":
            delta: dict[str, Any] = event["delta"]
            if delta.get("type") == "text_delta":
                text += delta["text"]
        assert not (
            event.get("type") == "message_delta"
            and event["delta"].get("stop_reason") == "tool_use"
        )
    return text


async def _responses_stream_text(tokens: list[str], finish_reason: FinishReason) -> str:
    """The text a streaming Responses client reads of the reply"""
    params = await responses_request_to_text_generation(
        ResponsesRequest(
            model=MODEL,
            input="write the page",
            stream=True,
            tools=[{"type": "function", "name": "write", "parameters": WRITE_SCHEMA}],
        )
    )
    chunks = _chunks_for(params, tokens, finish_reason)
    text = ""
    async for line in generate_responses_stream(
        CommandId("responses"), MODEL, _whole_calls_stream(chunks)
    ):
        data = line.partition("data: ")[2].strip()
        event: dict[str, Any] = json.loads(data) if data else {}
        if event.get("type") == "response.output_text.delta":
            text += event["delta"]
        assert event.get("type") != "response.output_item.added" or (
            event["item"].get("type") != "function_call"
        )
    return text


async def _whole_calls_stream(
    chunks: list[GenerationChunk],
) -> AsyncGenerator[
    ErrorChunk | ToolCallChunk | TokenChunk | PrefillProgressChunk, None
]:
    for chunk in chunks:
        # No parts of a call for a request other than a Chat Completions stream
        assert not isinstance(chunk, ToolCallDeltaChunk)
        if isinstance(chunk, (TokenChunk, ToolCallChunk, ErrorChunk)):
            yield chunk


def _chunks_for(
    params: TextGenerationTaskParams, tokens: list[str], finish_reason: FinishReason
) -> list[GenerationChunk]:
    """The chunks the runner makes of `tokens` for a request with these params"""

    def responses() -> Generator[GenerationResponse | None]:
        for i, text in enumerate(tokens):
            yield GenerationResponse(text=text, token=i, usage=None)
        yield GenerationResponse(
            text="", token=len(tokens), finish_reason=finish_reason, usage=None
        )

    return [
        chunk
        for response in parse_tool_calls(
            responses(),
            QWEN_PARSER,
            params.tools,
            stream_arguments=params.stream_tool_calls,
        )
        if (chunk := map_responses_to_chunks(response, MODEL)) is not None
    ]


async def test_other_streaming_apis_still_get_a_call_that_does_not_parse_as_text():
    """Only the Chat Completions stream reads a call in parts: a streaming Claude or
    Responses client gets what the model wrote back as text, as before"""
    # The model wrote the page straight into the call, with no parameter tags: no
    # parser finds any arguments, and a write with none doesn't parse
    unparseable = (
        "<tool_call>\n<function=write>\n<html>unfinished page</html>\n"
        "</function>\n</tool_call>"
    )
    assert QWEN_PARSER.parse(unparseable, TOOLS) is None
    tokens = _tokens(unparseable, 5)

    for read in (_claude_stream_text, _responses_stream_text):
        text = await read(tokens, "stop")
        assert "<function=write>" in text
        assert "<html>unfinished page</html>" in text


async def test_other_streaming_apis_do_not_show_a_call_cut_off_by_max_tokens():
    tokens = _tokens("Sure.\n" + _write_call("index.html", PAGE), 5)
    cut = tokens[: len(tokens) // 2]

    for read in (_claude_stream_text, _responses_stream_text):
        assert await read(cut, "length") == "Sure.\n"
