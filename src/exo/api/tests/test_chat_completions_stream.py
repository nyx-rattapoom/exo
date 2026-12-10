# pyright: reportAny=false
"""Tests asserting OpenAI-spec wire shape for /v1/chat/completions deltas."""

import json
from collections.abc import AsyncGenerator
from typing import Any

from exo.api.adapters.chat_completions import (
    collect_chat_response,
    generate_chat_stream,
)
from exo.api.types import (
    CompletionTokensDetails,
    PromptTokensDetails,
    ToolCallItem,
    Usage,
)
from exo.shared.types.chunks import (
    ErrorChunk,
    PrefillProgressChunk,
    TokenChunk,
    ToolCallChunk,
    ToolCallDeltaChunk,
)
from exo.shared.types.common import CommandId, ModelId

_TEST_MODEL = ModelId("test-model")
_NULLABLE_DELTA_FIELDS = {"content", "refusal"}


def _make_usage(prompt_tokens: int = 1, completion_tokens: int = 1) -> Usage:
    return Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        prompt_tokens_details=PromptTokensDetails(),
        completion_tokens_details=CompletionTokensDetails(),
    )


async def _stream[ChunkType](
    chunks: list[ChunkType],
) -> AsyncGenerator[ChunkType, None]:
    for chunk in chunks:
        yield chunk


def _parse_data_events(lines: list[str]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in lines:
        for sub in line.split("\n"):
            if sub.startswith("data: ") and not sub.endswith("[DONE]"):
                events.append(json.loads(sub[len("data: ") :]))
    return events


def _assert_delta_spec_compliant(delta: dict[str, Any]) -> None:
    """Reject any null delta key the OpenAI spec doesn't allow to be null."""
    for key, value in delta.items():
        if value is None and key not in _NULLABLE_DELTA_FIELDS:
            raise AssertionError(
                f"delta.{key} is null but spec requires it to be absent or a value; "
                f"full delta={delta!r}"
            )


class TestTokenStreamDeltaShape:
    async def test_token_chunk_delta_has_no_disallowed_nulls(self):
        chunks: list[PrefillProgressChunk | ErrorChunk | ToolCallChunk | TokenChunk] = [
            TokenChunk(
                model=_TEST_MODEL,
                token_id=1,
                text="Hello",
                usage=None,
            ),
            TokenChunk(
                model=_TEST_MODEL,
                token_id=2,
                text=" world",
                usage=_make_usage(),
                finish_reason="stop",
            ),
        ]
        lines: list[str] = []
        async for event in generate_chat_stream(
            CommandId("test-cmd-token"), _stream(chunks)
        ):
            lines.append(event)

        events = _parse_data_events(lines)
        assert len(events) == 2
        for event in events:
            delta = event["choices"][0]["delta"]
            _assert_delta_spec_compliant(delta)
            assert "tool_calls" not in delta or isinstance(delta["tool_calls"], list)
            assert "function_call" not in delta
            assert "name" not in delta
            assert "tool_call_id" not in delta

    async def test_thinking_chunk_delta_has_no_disallowed_nulls(self):
        chunks: list[PrefillProgressChunk | ErrorChunk | ToolCallChunk | TokenChunk] = [
            TokenChunk(
                model=_TEST_MODEL,
                token_id=1,
                text="Hmm",
                usage=None,
                is_thinking=True,
            ),
        ]
        lines: list[str] = []
        async for event in generate_chat_stream(
            CommandId("test-cmd-thinking"), _stream(chunks)
        ):
            lines.append(event)

        events = _parse_data_events(lines)
        assert len(events) == 1
        delta = events[0]["choices"][0]["delta"]
        _assert_delta_spec_compliant(delta)
        assert delta.get("reasoning_content") == "Hmm"
        assert "content" not in delta


class TestToolCallStreamDeltaShape:
    async def test_tool_call_chunk_delta_has_array_tool_calls(self):
        chunks: list[PrefillProgressChunk | ErrorChunk | ToolCallChunk | TokenChunk] = [
            ToolCallChunk(
                model=_TEST_MODEL,
                tool_calls=[
                    ToolCallItem(id="call_1", name="get_weather", arguments="{}"),
                ],
                usage=_make_usage(),
            ),
        ]
        lines: list[str] = []
        async for event in generate_chat_stream(
            CommandId("test-cmd-tool"), _stream(chunks)
        ):
            lines.append(event)

        events = _parse_data_events(lines)
        assert len(events) == 1
        delta = events[0]["choices"][0]["delta"]
        _assert_delta_spec_compliant(delta)
        assert isinstance(delta["tool_calls"], list)
        assert delta["tool_calls"][0]["function"]["name"] == "get_weather"


class TestErrorStreamShape:
    async def test_error_chunk_response_has_no_nulls(self):
        chunks: list[PrefillProgressChunk | ErrorChunk | ToolCallChunk | TokenChunk] = [
            ErrorChunk(model=_TEST_MODEL, error_message="boom"),
        ]
        lines: list[str] = []
        async for event in generate_chat_stream(
            CommandId("test-cmd-err"), _stream(chunks)
        ):
            lines.append(event)

        events = _parse_data_events(lines)
        assert len(events) == 1
        assert events[0]["error"]["message"] == "boom"
        for value in events[0]["error"].values():
            assert value is not None


class TestNonStreamingResponseShape:
    async def test_collected_response_message_has_no_disallowed_nulls(self):
        chunks: list[PrefillProgressChunk | ErrorChunk | ToolCallChunk | TokenChunk] = [
            TokenChunk(
                model=_TEST_MODEL,
                token_id=1,
                text="Hello",
                usage=_make_usage(),
                finish_reason="stop",
            ),
        ]
        parts: list[str] = []
        async for part in collect_chat_response(
            CommandId("test-cmd-nonstream"), _stream(chunks)
        ):
            parts.append(part)

        assert len(parts) == 1
        payload = json.loads(parts[0])
        message = payload["choices"][0]["message"]
        for key, value in message.items():
            if value is None:
                assert key in {"content", "refusal", "reasoning_content"}, (
                    f"non-streaming message.{key} is null but spec disallows it"
                )
        assert "function_call" not in message
        assert "name" not in message
        assert "tool_call_id" not in message


class TestStreamUsageChunk:
    """``stream_options.include_usage`` puts usage in a trailing ``choices: []`` event.

    LiteLLM reads usage only from that event; usage left on the finish chunk is
    ignored and replaced by LiteLLM's own token count, losing ``cached_tokens``.
    """

    @staticmethod
    def _usage() -> Usage:
        return Usage(
            prompt_tokens=12044,
            completion_tokens=2,
            total_tokens=12046,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=12042),
            completion_tokens_details=CompletionTokensDetails(),
        )

    def _token_chunks(
        self,
    ) -> list[PrefillProgressChunk | ErrorChunk | ToolCallChunk | TokenChunk]:
        return [
            TokenChunk(model=_TEST_MODEL, token_id=1, text="Hi", usage=None),
            TokenChunk(
                model=_TEST_MODEL,
                token_id=2,
                text="!",
                usage=self._usage(),
                finish_reason="stop",
            ),
        ]

    async def _events(
        self,
        chunks: list[PrefillProgressChunk | ErrorChunk | ToolCallChunk | TokenChunk],
        include_usage: bool,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        lines: list[str] = []
        async for event in generate_chat_stream(
            CommandId("test-cmd-usage"), _stream(chunks), include_usage=include_usage
        ):
            lines.append(event)
        return _parse_data_events(lines), lines

    async def test_include_usage_emits_trailing_usage_event(self):
        events, lines = await self._events(self._token_chunks(), include_usage=True)

        assert len(events) == 3
        assert all("usage" not in e for e in events[:2])
        assert events[1]["choices"][0]["finish_reason"] == "stop"
        assert events[2]["choices"] == []
        assert events[2]["usage"]["prompt_tokens"] == 12044
        assert events[2]["usage"]["prompt_tokens_details"]["cached_tokens"] == 12042
        assert lines[-1] == "data: [DONE]\n\n"

    async def test_without_include_usage_usage_stays_on_finish_chunk(self):
        events, _ = await self._events(self._token_chunks(), include_usage=False)

        assert len(events) == 2
        assert all(e["choices"] for e in events)
        assert events[1]["usage"]["prompt_tokens_details"]["cached_tokens"] == 12042

    async def test_include_usage_on_tool_call_stream(self):
        chunks: list[PrefillProgressChunk | ErrorChunk | ToolCallChunk | TokenChunk] = [
            ToolCallChunk(
                model=_TEST_MODEL,
                tool_calls=[
                    ToolCallItem(id="call_1", name="get_weather", arguments="{}"),
                ],
                usage=self._usage(),
            ),
        ]
        events, lines = await self._events(chunks, include_usage=True)

        assert len(events) == 2
        assert "usage" not in events[0]
        assert events[0]["choices"][0]["finish_reason"] == "tool_calls"
        assert events[1]["choices"] == []
        assert events[1]["usage"]["prompt_tokens_details"]["cached_tokens"] == 12042
        assert lines[-1] == "data: [DONE]\n\n"


def _reassembled_tool_calls(
    events: list[dict[str, Any]],
) -> dict[int, dict[str, str]]:
    """The tool calls as an OpenAI client puts them together from a stream's deltas"""
    calls: dict[int, dict[str, str]] = {}
    for event in events:
        for choice in event["choices"]:
            parts: list[dict[str, Any]] = choice["delta"].get("tool_calls") or []
            for part in parts:
                call = calls.setdefault(
                    part["index"], {"id": "", "name": "", "arguments": ""}
                )
                if "id" in part:
                    assert call["id"] == ""
                    call["id"] = part["id"]
                    assert part["type"] == "function"
                function: dict[str, str] = part["function"]
                if "name" in function:
                    assert call["name"] == ""
                    call["name"] = function["name"]
                call["arguments"] += function.get("arguments", "")
    return calls


class TestStreamedToolCallDeltas:
    """A tool call that the runner sends in parts while the model writes it"""

    @staticmethod
    def _deltas(
        index: int, call_id: str, name: str, arguments: str, size: int
    ) -> list[ToolCallDeltaChunk]:
        return [
            ToolCallDeltaChunk(model=_TEST_MODEL, index=index, id=call_id, name=name)
        ] + [
            ToolCallDeltaChunk(
                model=_TEST_MODEL,
                index=index,
                id=call_id,
                arguments=arguments[i : i + size],
            )
            for i in range(0, len(arguments), size)
        ]

    async def _events(
        self,
        chunks: list[
            PrefillProgressChunk
            | ErrorChunk
            | ToolCallChunk
            | ToolCallDeltaChunk
            | TokenChunk
        ],
        include_usage: bool = False,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        lines = [
            line
            async for line in generate_chat_stream(
                CommandId("test-cmd-deltas"), _stream(chunks), include_usage
            )
        ]
        return _parse_data_events(lines), lines

    async def test_a_large_argument_streams_in_many_parts(self):
        content = "".join(f'<p>line {i} "quoted"</p>\n' for i in range(2000))
        arguments = json.dumps({"path": "index.html", "content": content})
        # What was written when the call completed: all but the end of the value
        streamed = arguments[: -len(content) // 10]
        chunks: list[
            PrefillProgressChunk
            | ErrorChunk
            | ToolCallChunk
            | ToolCallDeltaChunk
            | TokenChunk
        ] = [
            TokenChunk(model=_TEST_MODEL, token_id=1, text="Writing it.", usage=None),
            *self._deltas(0, "call_1", "write", streamed, 7),
            ToolCallChunk(
                model=_TEST_MODEL,
                tool_calls=[
                    ToolCallItem(id="call_1", name="write", arguments=arguments)
                ],
                usage=_make_usage(),
            ),
        ]

        events, lines = await self._events(chunks)

        assert len(events) > 1000
        for event in events:
            _assert_delta_spec_compliant(event["choices"][0]["delta"])
        first_call = events[1]["choices"][0]["delta"]["tool_calls"][0]
        assert first_call == {
            "index": 0,
            "id": "call_1",
            "type": "function",
            "function": {"name": "write", "arguments": ""},
        }
        # Later parts carry only the index and the next part of the arguments
        assert events[2]["choices"][0]["delta"]["tool_calls"] == [
            {"index": 0, "function": {"arguments": streamed[:7]}}
        ]
        assert all(e["choices"][0].get("finish_reason") is None for e in events[:-1])
        last = events[-1]["choices"][0]
        assert last["finish_reason"] == "tool_calls"
        assert last["delta"]["tool_calls"] == [
            {"index": 0, "function": {"arguments": arguments[len(streamed) :]}}
        ]
        assert events[-1]["usage"]["prompt_tokens"] == 1
        assert _reassembled_tool_calls(events) == {
            0: {"id": "call_1", "name": "write", "arguments": arguments}
        }
        assert lines[-1] == "data: [DONE]\n\n"

    async def test_several_tool_calls_in_one_reply(self):
        first = json.dumps({"path": "a.txt", "content": "a" * 300})
        second = json.dumps({"command": "ls -la"})
        chunks: list[
            PrefillProgressChunk
            | ErrorChunk
            | ToolCallChunk
            | ToolCallDeltaChunk
            | TokenChunk
        ] = [
            *self._deltas(0, "call_a", "write", first[:-5], 11),
            *self._deltas(1, "call_b", "bash", second[:-3], 4),
            ToolCallChunk(
                model=_TEST_MODEL,
                tool_calls=[
                    ToolCallItem(id="call_a", name="write", arguments=first),
                    ToolCallItem(id="call_b", name="bash", arguments=second),
                ],
                usage=_make_usage(),
            ),
        ]

        events, _ = await self._events(chunks, include_usage=True)

        assert events[-1]["choices"] == []
        assert events[-2]["choices"][0]["finish_reason"] == "tool_calls"
        assert events[-2]["choices"][0]["delta"]["tool_calls"] == [
            {"index": 0, "function": {"arguments": first[-5:]}},
            {"index": 1, "function": {"arguments": second[-3:]}},
        ]
        assert _reassembled_tool_calls(events) == {
            0: {"id": "call_a", "name": "write", "arguments": first},
            1: {"id": "call_b", "name": "bash", "arguments": second},
        }

    async def test_a_call_that_did_not_stream_goes_out_whole_with_the_others(self):
        streamed = json.dumps({"command": "make test"})
        whole = json.dumps({"query": "weather"})
        chunks: list[
            PrefillProgressChunk
            | ErrorChunk
            | ToolCallChunk
            | ToolCallDeltaChunk
            | TokenChunk
        ] = [
            *self._deltas(0, "call_a", "bash", streamed, 5),
            ToolCallChunk(
                model=_TEST_MODEL,
                tool_calls=[
                    ToolCallItem(id="call_a", name="bash", arguments=streamed),
                    ToolCallItem(id="call_b", name="search", arguments=whole),
                ],
                usage=_make_usage(),
            ),
        ]

        events, _ = await self._events(chunks)

        assert events[-1]["choices"][0]["delta"]["tool_calls"] == [
            {
                "index": 1,
                "id": "call_b",
                "type": "function",
                "function": {"name": "search", "arguments": whole},
            }
        ]
        assert _reassembled_tool_calls(events) == {
            0: {"id": "call_a", "name": "bash", "arguments": streamed},
            1: {"id": "call_b", "name": "search", "arguments": whole},
        }

    async def test_collected_response_is_the_parsed_call(self):
        """A request that doesn't stream gets the call as parsed, as before"""
        arguments = json.dumps({"command": "ls"})
        chunks: list[PrefillProgressChunk | ErrorChunk | ToolCallChunk | TokenChunk] = [
            ToolCallChunk(
                model=_TEST_MODEL,
                tool_calls=[
                    ToolCallItem(id="call_1", name="bash", arguments=arguments)
                ],
                usage=_make_usage(),
            ),
        ]

        body = [
            part
            async for part in collect_chat_response(CommandId("c"), _stream(chunks))
        ]

        message = json.loads(body[0])["choices"][0]["message"]
        assert message["tool_calls"][0]["function"]["arguments"] == arguments
        assert message["tool_calls"][0]["id"] == "call_1"
