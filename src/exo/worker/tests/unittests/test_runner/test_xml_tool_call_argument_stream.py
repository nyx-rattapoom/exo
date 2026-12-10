"""A Qwen3-Coder style tool call (`<function=name><parameter=key>value...`) followed as the
model writes it, so a streaming client sees a large call grow: what goes out is always the
start of the arguments the schema parser makes of the whole call."""

import json
import random
from typing import Any

from exo.worker.runner.llm_inference.tool_parsers import (
    ToolParser,
    XmlToolCallArgumentStream,
    _parse_xml_with_schema,  # pyright: ignore[reportPrivateUsage]
)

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
                    "line": {"type": "integer"},
                    "edits": {"type": "array", "items": {"type": "object"}},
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
                "properties": {"command": {"type": "string"}},
            },
        },
    },
    {"type": "function", "function": {"name": "now", "parameters": {}}},
]

# The parser exo builds for Qwen models; its own parser is only the fallback, and these
# calls are all read by the schema parser before it
PARSER = ToolParser("<tool_call>", "</tool_call>", lambda _text, _tools: None)

PAGE = (
    '<!DOCTYPE html>\n<html>\n<head>\n  <title>Demo "page" \\ é 😀</title>\n</head>\n'
    + "".join(f'  <div class="row">{i} < {i + 1} && a</div>\n' for i in range(400))
    + "</html>\n"
)


def _split(text: str, size: int) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)]


def _follow(parts: list[str]) -> tuple[str | None, list[str]]:
    stream = XmlToolCallArgumentStream(TOOLS)
    name: str | None = None
    fragments: list[str] = []
    for part in parts:
        named, fragment = stream.feed(part)
        if named is not None:
            assert name is None
            name = named
        if fragment:
            fragments.append(fragment)
    return name, fragments


def _call_text(body: str) -> str:
    return f"<tool_call>\n{body}\n</tool_call>"


def _final_arguments(body: str) -> str:
    parsed = PARSER.parse(_call_text(body), TOOLS)
    assert parsed is not None and len(parsed) == 1
    return parsed[0].arguments


def test_a_large_value_streams_as_it_is_written():
    body = (
        "<function=write>\n<parameter=path>\nindex.html\n</parameter>\n"
        f"<parameter=content>\n{PAGE}\n</parameter>\n</function>"
    )
    parts = _split("\n" + body + "\n", 3)

    stream = XmlToolCallArgumentStream(TOOLS)
    sent = ""
    name_at: int | None = None
    sent_by_half = ""
    for i, part in enumerate(parts):
        named, fragment = stream.feed(part)
        if named is not None:
            name_at = i
        sent += fragment
        if i == len(parts) // 2:
            sent_by_half = sent

    final = _final_arguments(body)
    # The name as soon as the function tag is complete
    assert stream.name == "write"
    assert name_at is not None and name_at < 10
    # Half way through, the client has about half of the file
    assert len(sent_by_half) > len(final) // 3
    assert final.startswith(sent)
    # Only the end of the last value and the closing brace are left for the parse
    assert len(final) - len(sent) < 20
    assert json.loads(final) == {"path": "index.html", "content": PAGE}


def test_fragments_add_up_to_the_parsed_arguments_one_character_at_a_time():
    body = (
        "<function=write>\n<parameter=path>\nsrc/a.py\n</parameter>\n"
        "<parameter=line>\n12\n</parameter>\n"
        '<parameter=content>\nprint("</parameter>")\n  x = 1  \n</parameter>\n'
        "</function>"
    )
    name, fragments = _follow(list("\n" + body + "\n"))

    final = _final_arguments(body)
    assert name == "write"
    assert final.startswith("".join(fragments))
    # A value that isn't a string goes out whole, once its end is known
    assert '"line": 12' in "".join(fragments)
    assert json.loads(final) == {
        "path": "src/a.py",
        "line": 12,
        "content": 'print("</parameter>")\n  x = 1  ',
    }


def test_a_value_that_may_be_null_is_held_until_it_is_not():
    body = "<function=bash>\n<parameter=command>\nnull\n</parameter>\n</function>"
    _, fragments = _follow(_split("\n" + body, 1))

    assert "".join(fragments) == ""
    assert _final_arguments(body) == '{"command": null}'


def test_a_call_the_schema_parser_does_not_read_streams_nothing():
    for body in [
        '{"name": "bash", "arguments": {"command": "ls"}}',
        '<function=bash>\n{"command": "ls"}\n</function>',
        "<function=unknown>\n<parameter=command>\nls -la /tmp\n</parameter>\n</function>",
        "<function=now>\n</function>",
    ]:
        name, fragments = _follow(_split(body, 2))
        assert name is None or not fragments, body
        assert name is None or name == "bash", body


def test_what_is_sent_is_always_the_start_of_the_parsed_arguments():
    """Many calls with values that look like the tags around them, split at random"""
    pieces = [
        "<div>", "\n", "  ", " ", "\t", "null", "Null", "x", "é", "😀", '"q"', "\\",
        "</parameter>", "</param", "<parameter=foo>", "a < b", "<parameter", "</function>",
        "<function=", "{", "}", "\n\n", "</parameter>x", "</parameter>\n", "<", ">", "nul",
    ]  # fmt: skip
    random_source = random.Random(0)
    streamed = 0
    for _ in range(3000):
        body = "<function=write>\n"
        for name in random_source.sample(["path", "content", "line", "edits"], 3):
            if name == "line":
                value = random_source.choice(["3", "3.0", " 7 ", "null"])
            elif name == "edits":
                value = random_source.choice(['[{"a": 1}]', "[]"])
            else:
                value = "".join(
                    random_source.choice(pieces)
                    for _ in range(random_source.randint(0, 12))
                )
            body += (
                f"<parameter={name}>"
                + random_source.choice(["\n", ""])
                + value
                + random_source.choice(["\n</parameter>\n", "</parameter>", "\n", " "])
            )
        body += random_source.choice(["</function>\n", ""])
        parts: list[str] = []
        text = "\n" + body + "\n"
        while text:
            size = random_source.randint(1, 6)
            parts.append(text[:size])
            text = text[size:]

        name, fragments = _follow(parts)

        call = _call_text(body).removeprefix("<tool_call>").removesuffix("</tool_call>")
        if _parse_xml_with_schema(call, TOOLS) is None:
            # Another parser reads it; the follower may have sent the start of a
            # value already (see XmlToolCallArgumentStream)
            continue
        final = _final_arguments(body)
        sent = "".join(fragments)
        assert name in (None, "write")
        assert final.startswith(sent), (body, sent, final)
        streamed += len(sent) > 0
    assert streamed > 1000
