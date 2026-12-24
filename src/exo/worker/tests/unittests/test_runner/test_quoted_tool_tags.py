# pyright: reportAny=false
"""A tool-call tag counts only where a real call starts or ends. In the model's thinking, in
its answer or inside an argument (a model that works on parser code writes all three), the
same characters are just text. (Needs MLX: the output parsers import mlx_lm.)"""

import json
import re
from collections.abc import Generator
from typing import Any, NamedTuple

import pytest
from mlx_lm.tool_parsers import qwen3_coder

from exo.api.types import FinishReason
from exo.shared.types.worker.runner_response import (
    GenerationResponse,
    ToolCallDeltaResponse,
    ToolCallResponse,
)
from exo.worker.runner.llm_inference.model_output_parsers import (
    parse_thinking_models,
    parse_tool_calls,
)
from exo.worker.runner.llm_inference.tool_parsers import make_mlx_parser

QWEN_PARSER = make_mlx_parser(
    qwen3_coder.tool_call_start, qwen3_coder.tool_call_end, qwen3_coder.parse_tool_call
)


def _tool(name: str, *arguments: str) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "parameters": {
                "type": "object",
                "properties": {a: {"type": "string"} for a in arguments},
                "required": list(arguments[:1]),
            },
        },
    }


TOOLS = [_tool("f", "a", "b"), _tool("now")]

# The tags are tokens of their own, as in Qwen's vocabulary; the rest comes in small pieces
_TOKEN = re.compile(r"</?tool_call>|</?think>|\n|(?:(?!</?tool_call>|</?think>).){1,3}")


def _call(name: str = "f", **arguments: str) -> str:
    written = "".join(
        f"<parameter={key}>\n{value}\n</parameter>\n"
        for key, value in arguments.items()
    )
    return f"<tool_call>\n<function={name}>\n{written}</function>\n</tool_call>"


class Reply(NamedTuple):
    thinking: str
    answer: str
    calls: list[tuple[str, dict[str, Any]]]
    finish: str | None


def _read(
    text: str,
    stream: bool,
    *,
    thinking: bool = False,
    finish: FinishReason = "stop",
    finish_on_last_token: bool = False,
) -> Reply:
    """What a client gets of a reply in which the model wrote `text`"""
    tokens = _TOKEN.findall(text)
    if not finish_on_last_token:
        tokens.append("")

    def responses() -> Generator[GenerationResponse | None]:
        for index, token in enumerate(tokens, 1):
            last = index == len(tokens)
            yield GenerationResponse(
                text=token,
                token=index,
                finish_reason=finish if last else None,
                usage=None,
            )
            yield None

    results = list(
        parse_tool_calls(
            parse_thinking_models(
                responses(), "<think>", "</think>", starts_in_thinking=thinking
            ),
            QWEN_PARSER,
            TOOLS,
            stream_arguments=stream,
        )
    )
    texts = [r for r in results if isinstance(r, GenerationResponse)]
    ends = [r for r in results if isinstance(r, ToolCallResponse)]
    calls = [call for end in ends for call in end.tool_calls]
    # What was streamed of a call is always the start of what it turned out to be
    for call in calls:
        sent = "".join(
            r.arguments
            for r in results
            if isinstance(r, ToolCallDeltaResponse) and r.id == call.id
        )
        assert call.arguments.startswith(sent)
    streamed = {r.id for r in results if isinstance(r, ToolCallDeltaResponse)}
    if finish != "length":
        assert streamed <= {call.id for call in calls}
    finishes = [r.finish_reason for r in [*texts, *ends] if r.finish_reason]
    assert len(finishes) == 1
    return Reply(
        "".join(r.text for r in texts if r.is_thinking),
        "".join(r.text for r in texts if not r.is_thinking),
        [(call.name, json.loads(call.arguments)) for call in calls],
        finishes[0],
    )


both_ways = pytest.mark.parametrize("stream", [False, True], ids=["whole", "streamed"])


@both_ways
@pytest.mark.parametrize(
    "value",
    [
        "write </tool_call> here",
        "</tool_call>",
        "write <tool_call> here",
        "<tool_call>\n</tool_call>\nend",
        "</tool_call>\n<tool_call>\nend",
        "the tags\n</tool_call>\n\nend a call",
        # A whole call, as in the test of a parser
        "x = '''" + _call("bash", command="ls", timeout="5") + "'''",
        # Of this very tool: its parameters' tags are text too
        "before\n" + _call(a="inner", b="other") + "\nafter",
        _call(a="one") + "\n" + _call(a="two"),
        _call("now") + "</tool_call>",
        # Only the start of one
        "start with <tool_call>\n<function=f> and go on",
    ],
)
def test_tags_inside_an_argument_are_text(value: str, stream: bool):
    call = _call(a=value, b="z")
    expected = ("f", {"a": value, "b": "z"})

    assert _read(call, stream) == Reply("", "", [expected], "tool_calls")
    assert _read("Sure.\n" + call + "\n", stream).calls == [expected]
    # At the end of the call as well as at its start
    assert _read(_call(b="z", a=value), stream).calls == [expected]


@both_ways
def test_a_call_after_one_with_a_tag_in_it(stream: bool):
    first, second = _call(a="write </tool_call> here", b="z"), _call(a="hi")

    reply = _read(first + "\n" + second + "\n" + first, stream)

    quoting = ("f", {"a": "write </tool_call> here", "b": "z"})
    assert reply == Reply("", reply.answer, [quoting, ("f", {"a": "hi"}), quoting], "tool_calls")  # fmt: skip
    assert reply.answer.strip() == ""


@both_ways
@pytest.mark.parametrize(
    "thought",
    [
        "I could write <tool_call> here.",
        "It ends with </tool_call> and starts with <tool_call>",
        "<tool_call><tool_call> twice",
        "The format is <tool_call>\n<function=name_of_the_function>\n...</tool_call>, so",
        "<tool_call>\n<func",
    ],
)
def test_tags_in_the_thinking_stay_there(thought: str, stream: bool):
    text = thought + "</think>Paris"
    assert _read(text, stream, thinking=True) == Reply(thought, "Paris", [], "stop")

    text = thought + "</think>" + _call(a="hi")
    assert _read(text, stream, thinking=True) == Reply(
        thought, "", [("f", {"a": "hi"})], "tool_calls"
    )


@both_ways
def test_a_mention_goes_out_at_once(stream: bool):
    """Not only when the reply ends"""
    tokens = ["The ", "<tool_call>", " tag", " starts", " a call."]
    given: list[str] = []

    def responses() -> Generator[GenerationResponse | None]:
        for token in tokens:
            given.append(token)
            yield GenerationResponse(text=token, token=0, usage=None)

    seen: dict[str, int] = {}
    for r in parse_tool_calls(responses(), QWEN_PARSER, TOOLS, stream_arguments=stream):
        assert isinstance(r, GenerationResponse)
        seen[r.text] = len(given)

    assert seen == {
        "The ": 1,
        "<tool_call>": 3,
        " tag": 3,
        " starts": 4,
        " a call.": 5,
    }


@both_ways
def test_tags_in_the_answer_are_text(stream: bool):
    for text in ("A call starts with <tool_call> and more", "The tag is <tool_call>"):
        assert _read(text, stream) == Reply("", text, [], "stop")


@both_ways
def test_a_call_made_while_thinking_still_counts(stream: bool):
    reply = _read("Look first.\n" + _call(a="hi"), stream, thinking=True)

    assert reply == Reply("Look first.\n", "", [("f", {"a": "hi"})], "tool_calls")


@both_ways
@pytest.mark.parametrize(
    "loose",
    [
        "<tool_call>\n<function=f>\n<parameter=a>\nhi\n</tool_call>",
        "<tool_call>\n<function=f>\n<parameter=a>\nhi\n</parameter>\n</tool_call>",
        "<tool_call>\n<function=f>\n<parameter=a>\nhi\n</function>\n</tool_call>",
        "<tool_call><function=f><parameter=a>hi</parameter></function></tool_call>",
    ],
)
def test_calls_without_all_their_closing_tags_still_count(loose: str, stream: bool):
    call = ("f", {"a": "hi"})
    assert _read(loose, stream) == Reply("", "", [call], "tool_calls")
    assert _read(loose + "\n", stream).calls == [call]
    assert _read(loose + "\n" + loose, stream).calls == [call, call]


@both_ways
@pytest.mark.parametrize("on_last_token", [False, True])
def test_cut_off_at_every_place(stream: bool, on_last_token: bool):
    """No tag and no half argument gets out, wherever the length limit falls"""
    value = "write </tool_call> here"
    whole, call = _call(a=value, b="z"), ("f", {"a": value, "b": "z"})
    text = whole + "\n" + whole
    tokens = _TOKEN.findall(text)
    first_length = len(_TOKEN.findall(whole))

    for count in range(1, len(tokens)):
        reply = _read(
            "".join(tokens[:count]),
            stream,
            finish="length",
            finish_on_last_token=on_last_token,
        )
        assert reply.answer.strip() == "", count
        assert reply.calls == ([call] if count >= first_length else []), count


@both_ways
def test_a_function_without_arguments(stream: bool):
    assert _read(_call("now"), stream) == Reply("", "", [("now", {})], "tool_calls")
