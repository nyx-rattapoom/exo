# pyright: reportAny=false
"""A tool call streams while the model writes it: a client of a streaming request sees the
call's name, then its arguments growing, instead of nothing until the call is complete.
(Needs MLX: the output parsers import mlx_lm.)"""

import json
from collections.abc import AsyncGenerator, Generator
from typing import Any

from mlx_lm.tool_parsers import qwen3_coder

from exo.api.adapters.chat_completions import generate_chat_stream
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
