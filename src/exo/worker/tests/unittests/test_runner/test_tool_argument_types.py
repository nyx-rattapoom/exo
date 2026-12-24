# pyright: reportAny=false
"""What a tool call's arguments come back as, for the schemas clients really send: pydantic
and MCP tools write an optional argument as anyOf, a shared type as $ref, and so on.
(Needs MLX: the output parsers import mlx_lm.)"""

import json
from collections.abc import Generator
from typing import Any

import pytest
from mlx_lm.tool_parsers import qwen3_coder

from exo.shared.types.worker.runner_response import (
    GenerationResponse,
    ToolCallDeltaResponse,
    ToolCallResponse,
)
from exo.worker.runner.llm_inference.model_output_parsers import parse_tool_calls
from exo.worker.runner.llm_inference.tool_parsers import (
    make_json_parser,
    make_mlx_parser,
)

QWEN_PARSER = make_mlx_parser(
    qwen3_coder.tool_call_start, qwen3_coder.tool_call_end, qwen3_coder.parse_tool_call
)

STRING = {"type": "string"}
LINE = {
    "type": "object",
    "properties": {
        "sku": STRING,
        "count": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        "size": {"$ref": "#/$defs/Size"},
    },
}
DEFINITIONS = {"Size": {"type": "integer"}, "Line": LINE}


def _optional(kind: str) -> dict[str, Any]:
    """An optional argument, as pydantic writes it"""
    return {"anyOf": [{"type": kind}, {"type": "null"}], "default": None}


def _tools(schema: dict[str, Any], required: bool = False) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "f",
                "parameters": {
                    "type": "object",
                    "properties": {"a": schema, "z": STRING},
                    "required": ["a"] if required else [],
                    "$defs": DEFINITIONS,
                },
            },
        }
    ]


def _responses(tokens: list[str]) -> Generator[GenerationResponse | None]:
    for index, text in enumerate(tokens):
        yield GenerationResponse(text=text, token=index, usage=None)
    yield GenerationResponse(text="", token=0, finish_reason="stop", usage=None)


def _argument(written: str, tools: list[dict[str, Any]], stream: bool) -> object:
    """The argument `a` of a call in which the model wrote `written` for it"""
    body = (
        f"\n<function=f>\n<parameter=a>\n{written}\n</parameter>\n"
        "<parameter=z>\nend\n</parameter>\n</function>\n"
    )
    tokens = [
        "<tool_call>",
        *(body[at : at + 3] for at in range(0, len(body), 3)),
        "</tool_call>",
    ]
    results = list(
        parse_tool_calls(
            _responses(tokens), QWEN_PARSER, tools, stream_arguments=stream
        )
    )
    (call,) = [
        call
        for result in results
        if isinstance(result, ToolCallResponse)
        for call in result.tool_calls
    ]
    sent = "".join(r.arguments for r in results if isinstance(r, ToolCallDeltaResponse))
    # A streaming client can't take back what it was sent
    assert call.arguments.startswith(sent)
    assert bool(sent) == stream
    arguments: dict[str, object] = json.loads(call.arguments)
    assert arguments["z"] == "end"
    return arguments["a"]


THAI = 'เที่ยว "ทะเล" \\n 🌊'

CASES: list[tuple[str, dict[str, Any], str, object]] = [
    # Optional arguments
    ("optional integer", _optional("integer"), "5", 5),
    ("optional integer, zeros", _optional("integer"), "007", 7),
    ("optional integer left out", _optional("integer"), "null", None),
    ("optional integer that isn't one", _optional("integer"), "many", "many"),
    ("optional boolean", _optional("boolean"), "true", True),
    ("optional boolean, as Python", _optional("boolean"), "False", False),
    ("optional number", _optional("number"), "1.5", 1.5),
    ("optional number, not finite", _optional("number"), "1e999", "1e999"),
    ("optional list", _optional("array"), '["x", "๕"]', ["x", "๕"]),
    ("optional object", _optional("object"), '{"x": {"y": 1}}', {"x": {"y": 1}}),
    ("optional object, a Python set", _optional("object"), "{1, 2}", "{1, 2}"),
    ("oneOf", {"oneOf": [{"type": "integer"}, {"type": "null"}]}, "5", 5),
    ("type list", {"type": ["integer", "null"]}, "5", 5),
    ("type list, boolean", {"type": ["boolean", "null"]}, "true", True),
    # Behind a reference
    ("reference", {"$ref": "#/$defs/Size"}, "2", 2),
    ("reference in allOf", {"allOf": [{"$ref": "#/$defs/Size"}]}, "2", 2),
    (
        "optional reference",
        {"anyOf": [{"$ref": "#/$defs/Size"}, {"type": "null"}]},
        "2",
        2,
    ),
    # Where text is allowed, what the model wrote stays text
    ("optional string, digits", _optional("string"), "12345", "12345"),
    ("string or null, digits", {"type": ["string", "null"]}, "12345", "12345"),
    ("null or string, zeros", {"type": ["null", "string"]}, "00501", "00501"),
    ("string or null, true", {"type": ["string", "null"]}, "true", "true"),
    ("string or null, Thai", {"type": ["string", "null"]}, THAI, THAI),
    ("integer or string", {"type": ["integer", "string"]}, "007", "007"),
    (
        "integer or string, anyOf",
        {"anyOf": [{"type": "integer"}, {"type": "string"}]},
        "7",
        "7",
    ),
    (
        "object or string",
        {"anyOf": [{"type": "object"}, {"type": "string"}]},
        '{"x": 1}',
        '{"x": 1}',
    ),
    ("string or null, null", {"type": ["string", "null"]}, "null", None),
    # Enums and constants without a type
    ("enum of strings", {"enum": ["low", "high"]}, "low", "low"),
    ("enum of digit strings", {"enum": ["1", "2"]}, "1", "1"),
    ("enum of integers", {"enum": [1, 2]}, "2", 2),
    ("constant", {"const": True}, "true", True),
    # Nested values
    (
        "list of objects",
        {"type": "array", "items": {"$ref": "#/$defs/Line"}},
        '[{"sku": "007", "count": "3", "size": "4"}, {"sku": "ข", "count": null}]',
        [{"sku": "007", "count": 3, "size": 4}, {"sku": "ข", "count": None}],
    ),
    (
        "optional object with a schema",
        {"anyOf": [{"$ref": "#/$defs/Line"}, {"type": "null"}]},
        '{"sku": "1", "count": "3"}',
        {"sku": "1", "count": 3},
    ),
    # Whole numbers keep every digit
    ("large integer", {"type": "integer"}, "9007199254740993", 9007199254740993),
    ("large negative", {"type": "integer"}, "-9007199254740993", -9007199254740993),
    ("larger than 64 bits", {"type": "integer"}, "1" * 30, int("1" * 30)),
    (
        "optional large integer",
        _optional("integer"),
        "9007199254740993",
        9007199254740993,
    ),
    ("integer written as a decimal", {"type": "integer"}, "5.0", 5),
    ("integer with an exponent", {"type": "integer"}, "1e3", 1000),
    ("integer with zeros", {"type": "integer"}, "007", 7),
    ("number", {"type": "number"}, "2.5", 2.5),
    ("whole number", {"type": "number"}, "5.0", 5),
    ("number, whole", {"type": "number"}, "5", 5),
    ("number with an exponent", {"type": "number"}, "1e3", 1000),
    ("number at 2^53", {"type": "number"}, "9007199254740992", 9007199254740992),
    ("large number", {"type": "number"}, "9007199254740993", 9007199254740993),
    (
        "large negative number",
        {"type": "number"},
        "-9007199254740993",
        -9007199254740993,
    ),
    ("number larger than 64 bits", {"type": "number"}, "1" * 30, int("1" * 30)),
    (
        "large number written as a decimal",
        {"type": "number"},
        "9007199254740993.0",
        9007199254740992,
    ),
    # A schema that says nothing about the type
    ("anything", {"description": "Any value"}, "5", "5"),
    ("anything or null", {"anyOf": [{}, {"type": "null"}]}, "5", "5"),
    ("a reference to nothing", {"$ref": "#/$defs/Missing"}, "5", "5"),
]


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "streamed"])
@pytest.mark.parametrize(
    ("schema", "written", "expected"),
    [case[1:] for case in CASES],
    ids=[case[0] for case in CASES],
)
def test_an_argument_gets_the_type_its_schema_allows(
    schema: dict[str, Any], written: str, expected: object, stream: bool
):
    argument = _argument(written, _tools(schema), stream)

    assert argument == expected
    assert type(argument) is type(expected)


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "streamed"])
@pytest.mark.parametrize("written", ["null", "Null", "NULL"])
def test_null_is_a_word_where_text_is_required(written: str, stream: bool):
    assert _argument(written, _tools(STRING, required=True), stream) == written
    either = {"anyOf": [{"type": "integer"}, {"type": "string"}]}
    assert _argument(written, _tools(either, required=True), stream) == written


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "streamed"])
def test_null_still_leaves_out_what_may_be_left_out(stream: bool):
    assert _argument("null", _tools(STRING), stream) is None
    nullable = {"type": ["string", "null"]}
    assert _argument("null", _tools(nullable, required=True), stream) is None


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "streamed"])
def test_a_reference_that_goes_in_circles_leaves_the_text(stream: bool):
    tools = _tools({"$ref": "#/properties/a"})
    tools[0]["function"]["parameters"]["$defs"] = {}

    assert _argument("5", tools, stream) == "5"


@pytest.mark.parametrize(
    ("schema", "written", "expected"),
    [
        (_optional("integer"), "5", 5),
        (_optional("boolean"), "true", True),
        ({"$ref": "#/$defs/Size"}, "2", 2),
        # Text the tool allows: a number was made of it
        ({"type": ["integer", "string"]}, "007", "007"),
        ({"type": ["integer", "string"]}, 7, 7),
        ({"type": ["integer", "null"]}, "7", 7),
    ],
)
def test_a_json_calls_arguments_follow_the_same_rule(
    schema: dict[str, Any], written: object, expected: object
):
    """The models that write their calls as JSON sometimes quote a number too"""
    call = json.dumps({"name": "f", "arguments": {"a": written}})

    parsed = make_json_parser().parse(f"<tool_call>{call}</tool_call>", _tools(schema))

    assert parsed is not None
    assert json.loads(parsed[0].arguments) == {"a": expected}


@pytest.mark.parametrize(
    ("written", "expected"),
    [
        ("5", 5.0),
        ("2.5", 2.5),
        ("9007199254740992", 9007199254740992.0),
        ("9007199254740993", 9007199254740993),
        ("-9007199254740993", -9007199254740993),
        ("1" * 30, int("1" * 30)),
        ("1e999", "1e999"),
    ],
)
def test_a_json_calls_quoted_number_keeps_every_digit(written: str, expected: object):
    call = json.dumps({"name": "f", "arguments": {"a": written}})

    parsed = make_json_parser().parse(
        f"<tool_call>{call}</tool_call>", _tools({"type": "number"})
    )

    assert parsed is not None
    argument = json.loads(parsed[0].arguments)["a"]
    assert argument == expected
    assert type(argument) is type(expected)
