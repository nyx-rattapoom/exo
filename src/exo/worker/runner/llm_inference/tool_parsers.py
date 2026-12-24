import ast
import contextlib
import json
import math
import re
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Literal, cast

from exo.api.types import ToolCallItem


@dataclass
class ToolParser:
    start_parsing: str
    end_parsing: str
    # Called with the tool-call text and the request's tools.
    _inner_parser: Callable[
        [str, list[dict[str, Any]] | None], list[ToolCallItem] | None
    ]
    # Calls are Qwen3-Coder's `<function=name>...` between the tags, by which a tag that
    # only is part of the text can be told (see tool_call_tags.py)
    calls_are_function_tags: bool = False

    def parse(
        self, text: str, tools: list[dict[str, Any]] | None
    ) -> list[ToolCallItem] | None:
        parsed: list[ToolCallItem] | None = None
        if tools is not None and "<function=" in text:
            parsed = _parse_xml_with_schema(
                text.strip()
                .removeprefix(self.start_parsing)
                .removesuffix(self.end_parsing),
                tools,
            )
        if parsed is None:
            parsed = self._inner_parser(text, tools)
        if parsed is None:
            return None
        if tools is not None:
            parsed = _coerce_tool_calls_to_schema(parsed, tools)
            if any(_missing_required_arguments(call, tools) for call in parsed):
                # Better to hand back the raw text than an empty call: an empty
                # call always fails, and once it is in the history the model
                # copies it and loops.
                return None
        return parsed


def _missing_required_arguments(
    tool_call: ToolCallItem, tools: list[dict[str, Any]]
) -> bool:
    try:
        arguments = json.loads(tool_call.arguments)  # pyright: ignore[reportAny]
    except json.JSONDecodeError:
        return False
    if arguments:
        return False
    for tool in tools:
        function = tool.get("function")
        if isinstance(function, dict) and function.get("name") == tool_call.name:  # pyright: ignore[reportUnknownMemberType]
            parameters = function.get("parameters")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
            return isinstance(parameters, dict) and bool(parameters.get("required"))  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
    return False


def _json_type_matches(value: Any, expected_type: str) -> bool:  # pyright: ignore[reportAny]
    if expected_type == "object":
        return isinstance(value, dict)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return (isinstance(value, int) and not isinstance(value, bool)) or isinstance(
            value, float
        )
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "null":
        return value is None
    return False


# The one rule for a value whose schema allows several types (anyOf, a type list, a $ref to
# either, ...): what the model wrote stays text wherever text is allowed, and otherwise gets
# the type the schema leaves for it. So "5" is 5 for an optional integer, and "5" for a
# string or null. The word null is no value where the schema allows null or the argument
# may be left out, and text where text is required (_typed_parameter).
def _allowed_types(
    schema: object, root: dict[str, Any], depth: int = 0
) -> dict[str, dict[str, Any]] | None:
    """The JSON types a schema allows, each with the part of the schema that describes it;
    None if the schema doesn't say. `root` is the schema that a $ref points into."""
    if not isinstance(schema, dict) or depth > _MAX_SCHEMA_DEPTH:
        return None
    schema = cast(dict[str, Any], schema)
    declared = cast(object, schema.get("type"))
    if isinstance(declared, (str, list)):
        kinds = (
            [declared] if isinstance(declared, str) else cast(list[object], declared)
        )
        declared_types = {str(kind): {**schema, "type": str(kind)} for kind in kinds}
        if schema.get("nullable") is True:
            declared_types["null"] = {"type": "null"}
        return declared_types or None

    reference = cast(object, schema.get("$ref"))
    if isinstance(reference, str):
        return _allowed_types(_referenced(reference, root), root, depth + 1)

    for word in ("anyOf", "oneOf"):
        options = cast(object, schema.get(word))
        if isinstance(options, list) and options:
            allowed: dict[str, dict[str, Any]] = {}
            for option in cast(list[object], options):
                option_types = _allowed_types(option, root, depth + 1)
                if option_types is None:
                    return None
                for kind, part in option_types.items():
                    # Two objects, say: which of them is meant can't be told
                    allowed[kind] = {"type": kind} if kind in allowed else part
            return allowed

    for option in cast(list[object], schema.get("allOf") or []):
        if (option_types := _allowed_types(option, root, depth + 1)) is not None:
            return option_types

    values = cast(list[object], schema.get("enum") or [])
    if "const" in schema:
        values = [cast(object, schema["const"])]
    return {
        kind: {"type": kind}
        for value in values
        for kind in _JSON_TYPES
        if _json_type_matches(value, kind)
    } or None


_MAX_SCHEMA_DEPTH = 16
_JSON_TYPES = ("string", "integer", "number", "boolean", "null", "array", "object")


def _referenced(reference: str, root: dict[str, Any]) -> object:
    """What a $ref within the same schema ("#/$defs/Name") points to, None if nothing"""
    if not reference.startswith("#/"):
        return None
    target: object = root
    for key in reference.removeprefix("#/").split("/"):
        if not isinstance(target, dict):
            return None
        target = cast(dict[str, object], target).get(
            key.replace("~1", "/").replace("~0", "~")
        )
    return target


def _coerce_tool_arg_with_schema(  # pyright: ignore[reportAny]
    value: Any,  # pyright: ignore[reportAny]
    schema: dict[str, Any],
    root: dict[str, Any],
) -> Any:
    schema_type = schema.get("type")

    if not isinstance(schema_type, str):
        allowed = _allowed_types(schema, root) or {}
        # A value that is right as it is stays so: text isn't made into a number because
        # the schema happens to name the number first
        for kind, part in allowed.items():
            if _json_type_matches(value, kind):
                return _coerce_tool_arg_with_schema(value, part, root)  # pyright: ignore[reportAny]
        for kind, part in allowed.items():
            coerced = _coerce_tool_arg_with_schema(value, part, root)  # pyright: ignore[reportAny]
            if _json_type_matches(coerced, kind):
                return coerced  # pyright: ignore[reportAny]
        return value  # pyright: ignore[reportAny]

    if schema_type == "object":
        parsed = value  # pyright: ignore[reportAny]
        if parsed == "":
            # Formats that write values as text (XML) write an empty object as nothing.
            return {}
        if isinstance(parsed, str):
            try:
                parsed = json.loads(parsed)  # pyright: ignore[reportAny]
            except Exception:
                return value  # pyright: ignore[reportAny]
        if not isinstance(parsed, dict):
            return value  # pyright: ignore[reportAny]
        properties = schema.get("properties")
        if not isinstance(properties, dict):
            return parsed  # pyright: ignore[reportUnknownVariableType]
        return {
            key: (
                _coerce_tool_arg_with_schema(prop_value, prop_schema, root)  # pyright: ignore[reportUnknownArgumentType]
                if isinstance(prop_schema, dict)
                else prop_value
            )
            for key, prop_value in parsed.items()  # pyright: ignore[reportUnknownVariableType]
            for prop_schema in [properties.get(key)]  # type: ignore
        }

    if schema_type == "array":
        parsed = value  # pyright: ignore[reportAny]
        if parsed == "":
            return []
        if isinstance(parsed, str):
            try:
                parsed = json.loads(parsed)  # pyright: ignore[reportAny]
            except Exception:
                return value  # pyright: ignore[reportAny]
        if not isinstance(parsed, list):
            return value  # pyright: ignore[reportAny]
        item_schema = schema.get("items")
        if not isinstance(item_schema, dict):
            return parsed  # pyright: ignore[reportUnknownVariableType]
        return [
            _coerce_tool_arg_with_schema(item, cast(dict[str, Any], item_schema), root)
            for item in cast(list[object], parsed)
        ]

    if schema_type == "integer":
        if isinstance(value, bool):
            return value
        if isinstance(value, int):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, str):
            try:
                return int(value.strip())
            except ValueError:
                return value
        return value

    if schema_type == "number":
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return value
        if isinstance(value, str):
            stripped = value.strip()
            try:
                num = float(stripped)
            except ValueError:
                return value
            with contextlib.suppress(ValueError):
                whole = int(stripped)
                if whole != num:
                    return whole
            if math.isfinite(num):
                return num
        return value

    if schema_type == "boolean":
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered == "true":
                return True
            if lowered == "false":
                return False
        return value

    return value  # pyright: ignore[reportAny]


def _coerce_tool_calls_to_schema(
    tool_calls: list[ToolCallItem], tools: list[dict[str, Any]]
) -> list[ToolCallItem]:
    schema_by_name: dict[str, dict[str, Any]] = {}
    for tool in tools:
        function = tool.get("function")
        if not isinstance(function, dict):
            continue
        name = function.get("name")  # type: ignore
        parameters = function.get("parameters")  # type: ignore
        if isinstance(name, str) and isinstance(parameters, dict):
            schema_by_name[name] = parameters

    if not schema_by_name:
        return tool_calls

    coerced_calls: list[ToolCallItem] = []
    for tool_call in tool_calls:
        schema = schema_by_name.get(tool_call.name)
        if schema is None:
            coerced_calls.append(tool_call)
            continue

        try:
            parsed_args = json.loads(tool_call.arguments)  # pyright: ignore[reportAny]
        except Exception:
            coerced_calls.append(tool_call)
            continue

        if not isinstance(parsed_args, dict):
            coerced_calls.append(tool_call)
            continue

        coerced_args = _coerce_tool_arg_with_schema(parsed_args, schema, schema)  # pyright: ignore[reportAny]
        if not isinstance(coerced_args, dict):
            coerced_calls.append(tool_call)
            continue

        coerced_calls.append(
            tool_call.model_copy(update={"arguments": json.dumps(coerced_args)})
        )
    return coerced_calls


def tool_names(tools: list[dict[str, Any]]) -> frozenset[str]:
    """The names of the request's tools (in the Chat Completions format)."""
    names: set[str] = set()
    for tool in tools:
        function = cast(object, tool.get("function"))
        if isinstance(function, dict):
            name = cast(dict[str, object], function).get("name")
            if isinstance(name, str):
                names.add(name)
    return frozenset(names)


def coerce_tool_calls_to_schemas(
    tool_calls: list[ToolCallItem], tools: list[dict[str, Any]]
) -> list[ToolCallItem]:
    """Each call's arguments coerced to its tool's JSON schema (e.g. "3" to 3 for an
    integer parameter); calls to unknown tools, or that don't parse, are left as they are."""
    return _coerce_tool_calls_to_schema(tool_calls, tools)


_xml_function_regex = re.compile(
    r"<function=([^>\n]+)>(.*?)(?:</function>|$)", re.DOTALL
)
_xml_parameter_regex = re.compile(
    r'<parameter(?:=|\s+name=)"?([^">\n]+)"?>\n?(.*?)\n?(?=</parameter>|<parameter[=\s]|$)',
    re.DOTALL,
)


def _parse_xml_lenient(text: str) -> dict[str, Any] | None:
    """Recover Qwen3-Coder style calls the strict mlx_lm parser turns into `{}`.

    Qwen sometimes drops `</parameter>` / `</function>`, writes
    `<parameter name="x">`, or writes a JSON object inside `<function=name>`
    (often with raw newlines inside its strings, which strict JSON rejects).
    The strict parser returns empty arguments for all of those, and the agent
    then loops resending a call it thinks it made.
    """
    function_match = _xml_function_regex.search(text)
    if function_match is None:
        return None
    name = function_match.group(1).strip()
    body = function_match.group(2).strip()
    if body.startswith("{"):
        try:
            arguments = json.loads(body, strict=False)  # pyright: ignore[reportAny]
        except json.JSONDecodeError:
            return None
        if not isinstance(arguments, dict):
            return None
        return {"name": name, "arguments": arguments}
    arguments = {
        parameter_match.group(1).strip(): parameter_match.group(2)
        for parameter_match in _xml_parameter_regex.finditer(body)
    }
    if not arguments:
        return None
    return {"name": name, "arguments": arguments}


xml_function_open_regex = re.compile(r"<function=([^>\n]+)>")
# A whole call inside another one's argument: its tags are part of the value
quoted_call_regex = re.compile(
    r"<tool_call>\s*<function=[^>\n]+>.*?</function>\s*</tool_call>", re.DOTALL
)
_xml_parameter_close_regex = re.compile(r"\n?</param[a-z]*>\s*$")
_xml_parameter_open_regex = re.compile(r'<parameter(?:=|\s+name=)"?([^">\n]+?)"?>')
_xml_value_boundary_regex = re.compile(r"</param[a-z]*>$")


def _parse_xml_with_schema(
    text: str, tools: list[dict[str, Any]]
) -> list[ToolCallItem] | None:
    """Parse a Qwen3-Coder style call by splitting on the tool's own parameter names.

    The strict mlx_lm parser pairs each `<parameter=` with the first
    `</parameter>` after it, so a dropped close tag loses that parameter or folds
    the next one into it, and a value that itself contains `</parameter>` (an
    edit to a prompt or XML file) is cut short and can apply a wrong edit. Here a
    value runs until the next opening tag for one of the tool's parameters, and
    only the close tag at its very end is removed.
    """
    function_open = xml_function_open_regex.search(text)
    if function_open is None:
        return None
    name = function_open.group(1).strip()
    body = text[function_open.end() :]
    quoted_calls = [quoted.span() for quoted in quoted_call_regex.finditer(body)]

    def is_quoted(tag: re.Match[str]) -> bool:
        return any(start <= tag.start() < end for start, end in quoted_calls)

    for other_function in xml_function_open_regex.finditer(body):
        before = body[: other_function.start()].rstrip()
        if not is_quoted(other_function) and (
            not before.endswith("<tool_call>")
            or before.removesuffix("<tool_call>").rstrip().endswith("</function>")
        ):
            # A second function, not the start of a call in the text of an argument
            return None
    function_close = body.rfind("</function>")
    if function_close != -1:
        body = body[:function_close]
    if body.strip().startswith("{"):
        return None

    parameter_names: list[str] = []
    for tool in tools:
        function = tool.get("function")
        if isinstance(function, dict) and function.get("name") == name:  # pyright: ignore[reportUnknownMemberType]
            parameters = function.get("parameters")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
            if isinstance(parameters, dict):
                properties = parameters.get("properties")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
                if isinstance(properties, dict):
                    parameter_names = [
                        key
                        for key in properties  # pyright: ignore[reportUnknownVariableType]
                        if isinstance(key, str)
                    ]
    if not parameter_names:
        return None

    # A tag for one of the tool's own parameters always starts a value. A tag for any
    # other name starts one only where a well-formed call would put it: at the start of
    # the body or right after a close tag. Elsewhere it is part of the value.
    known_names = set(parameter_names)
    opening_tags = [
        tag
        for tag in _xml_parameter_open_regex.finditer(body)
        if not is_quoted(tag)
        and (
            tag.group(1).strip() in known_names
            or _xml_value_boundary_regex.search(body[: tag.start()].rstrip()[-16:])
            is not None
            or not body[: tag.start()].strip()
        )
    ]
    if not any(tag.group(1).strip() in known_names for tag in opening_tags):
        return None

    arguments: dict[str, str] = {}
    for index, opening_tag in enumerate(opening_tags):
        value_end = (
            opening_tags[index + 1].start()
            if index + 1 < len(opening_tags)
            else len(body)
        )
        arguments[opening_tag.group(1).strip()] = _closed_parameter_value(
            body[opening_tag.end() : value_end]
        )
    parameters_schema = _tool_parameters(name, tools)
    try:
        typed_arguments = {
            key: _typed_parameter(key, value, parameters_schema)
            for key, value in arguments.items()
        }
    except Exception:
        # qwen3_coder raises on the same value (ValueError, OverflowError, TypeError,
        # RecursionError, ...); hand the call to the strict parser, whose wrapper
        # catches everything, rather than let it escape into the generator.
        return None
    return [
        ToolCallItem.model_validate(
            {"name": name, "arguments": json.dumps(typed_arguments)}
        )
    ]


def _closed_parameter_value(value: str) -> str:
    """A parameter's value as written between its opening tag and the next one, without
    its close tag and the newlines the format puts around it."""
    closed_value = _xml_parameter_close_regex.sub("", value, count=1)
    if closed_value == value:
        # No close tag: the newline before the next tag is not part of the value
        closed_value = value.rstrip(" \t").removesuffix("\n")
    return closed_value.removeprefix("\n")


_string_types = {"string", "str", "text", "varchar", "char", "enum"}
_bool_types = {"boolean", "bool", "binary"}
_object_types = {"object", "array", "arr"}


def _typed_parameter(name: str, value: str, parameters: dict[str, Any]) -> object:
    """The value of a parameter as its schema types it (see _allowed_types for the rule).
    What is no literal in JSON or Python ("007", say) is still text here:
    _coerce_tool_arg_with_schema, which reads the value next, types it."""
    properties = cast(dict[str, object], parameters.get("properties") or {})
    schema = properties.get(name)
    allowed = _allowed_types(schema, parameters)
    is_null = value.lower() == "null"
    if (
        is_null
        and allowed is not None
        and "string" in allowed
        and "null" not in allowed
        and name in cast(list[object], parameters.get("required") or [])
    ):
        return value
    if allowed is None or isinstance(cast(dict[str, object], schema).get("type"), str):
        return cast(object, _convert_qwen3_coder_value(value, schema))
    if is_null:
        return None
    if "string" in allowed:
        return value
    return _decoded_literal(value)


def _decoded_literal(value: str) -> object:
    """What a value reads as in JSON or, as models also write it, in Python; the text
    itself if it is neither, or nothing that JSON can hold"""
    for decode in (partial(json.loads, strict=False), ast.literal_eval):
        try:
            decoded = cast(object, decode(value))
            json.dumps(decoded, allow_nan=False)
        except (ValueError, SyntaxError, TypeError):
            continue
        return decoded
    return value


def _convert_qwen3_coder_value(value: str, schema: Any) -> Any:  # pyright: ignore[reportAny]
    """Type a parameter value exactly as mlx-lm's qwen3_coder parser does
    (`mlx_lm/tool_parsers/qwen3_coder.py:_convert_param_value`), so a call that both
    parsers split the same way gets the same arguments (but for large whole numbers)."""
    if value.lower() == "null":
        return None
    if not isinstance(schema, dict) or not schema:
        return value
    schema_dict = cast(dict[str, object], schema)
    if "type" not in schema_dict:
        try:
            decoded = json.loads(value)  # pyright: ignore[reportAny]
        except json.JSONDecodeError:
            return value
        return decoded if isinstance(decoded, (dict, list)) else value  # pyright: ignore[reportUnknownVariableType]
    value_type = str(schema_dict["type"]).strip().lower()
    if value_type in _string_types:
        return value
    if value_type.startswith(("int", "uint", "long", "short", "unsigned")):
        # Unlike qwen3_coder, which reads every number as a float: that rounds whole
        # numbers above 2**53, such as the ids of chat services
        with contextlib.suppress(ValueError):
            return int(value)
        as_float = float(value)
        as_int = int(as_float)
        if as_float - as_int != 0:
            raise ValueError(f"Invalid integer literal {value!r}")
        return as_int
    if value_type.startswith(("num", "float")):
        with contextlib.suppress(ValueError):
            return int(value)
        as_float = float(value)
        as_int = int(as_float)
        return as_float if as_float - as_int != 0 else as_int
    if value_type in _bool_types:
        return value.lower() == "true"
    if value_type in _object_types or value_type.startswith(("dict", "list")):
        try:
            return json.loads(value, strict=False)  # pyright: ignore[reportAny]
        except json.JSONDecodeError:
            pass
    try:
        return ast.literal_eval(value)  # pyright: ignore[reportAny]
    except (ValueError, SyntaxError):
        return value


_partial_function_open_regex = re.compile(r"<function=[^>\n]*")
_partial_parameter_open_regex = re.compile(
    r'<parameter(?:(?:=|\s+name=)"?[^">\n]*"?|\s+(?:n|na|nam|name)?)?'
)
_partial_parameter_close_regex = re.compile(r"</param[a-z]*")
_parameter_close_then_space_regex = re.compile(r"</param[a-z]*>\s*")
_tag_literals = ("<parameter", "</param", "<function=", "</function>", "</tool_call>")
# How far back from the end of what has been written a value's end may still be undecided
_undecided_tail_window = 512


def _could_become_tag(text: str) -> bool:
    """Whether more text could make `text` one of the tags that end a value"""
    return (
        any(literal.startswith(text) for literal in _tag_literals)
        or _partial_parameter_open_regex.fullmatch(text) is not None
        or _partial_parameter_close_regex.fullmatch(text) is not None
    )


def _may_be_cut_from_value(tail: str) -> bool:
    """Whether `tail`, the end of a value written so far, may yet be cut off it: the
    whitespace and close tag before the next tag, or the start of a tag."""
    tail = tail.removeprefix("\n")
    if tail.strip(" \t") == "":
        return True
    close = _parameter_close_then_space_regex.match(tail)
    if close is not None:
        tail = tail[close.end() :]
        if tail == "":
            return True
    # Without a close tag, the spaces before the next tag are cut too
    return _could_become_tag(tail.lstrip(" \t"))


def _undecided_tail_start(text: str) -> int:
    """Where the part of `text` (the end of a value written so far) that may yet be cut
    off the value starts; len(text) when every character of it is part of the value."""
    for index in range(max(0, len(text) - _undecided_tail_window), len(text)):
        if text[index] in "\n< \t" and _may_be_cut_from_value(text[index:]):
            return index
    return len(text)


def _json_string_body(text: str) -> str:
    """`text` as it reads inside a JSON string: json.dumps escapes each character on its
    own, so the bodies of the pieces of a string add up to the body of the whole."""
    return json.dumps(text)[1:-1]


@dataclass
class _StreamedParameter:
    name: str
    # Opening `{` or `, `, then the key: sent along with the first part of the value
    key: str
    streams: bool
    raw_parts: list[str]
    sent_parts: list[str]
    # The value's first characters, held while it could still be exactly "null"
    unsent: str = ""
    key_sent: bool = False
    started: bool = False


class XmlToolCallArgumentStream:
    """Follows a Qwen3-Coder style call (`<function=name><parameter=key>value...`) as it
    is written, for streaming clients: the call's name as soon as it is known, then the
    JSON of its arguments as it grows.

    What it sends is always the start of what `_parse_xml_with_schema` makes of the
    whole call, so the rest is that parse's arguments past what was sent. Where it
    can't tell what that parse will make of the text (a value that might still be
    "null", the close tag and newlines around a value, a tag it doesn't know), it holds
    the text back, and from anything unusual (a second `<function=`, `</function>`, a
    parameter the tool doesn't have) it sends nothing more for the call. Only string
    values stream as they are written: any other value goes out once it is complete.
    """

    def __init__(self, tools: list[dict[str, Any]]) -> None:
        self._tools = tools
        self._pending = ""
        self._state: Literal["function", "body", "value", "stopped"] = "function"
        self._parameters_schema: dict[str, Any] = {}
        self._properties: dict[str, Any] = {}
        self._seen: list[str] = []
        self._parameter: _StreamedParameter | None = None
        self._out: list[str] = []
        self.name: str | None = None

    def feed(self, text: str) -> tuple[str | None, str]:
        """The call's name if this text made it known, and the next part of its arguments"""
        if self._state == "stopped":
            return None, ""
        self._pending += text
        self._out = []
        known_before = self.name
        if self._state == "function":
            self._read_function()
        if self._state == "body":
            self._read_body()
        while self._state == "value" and self._read_value():
            pass
        return (self.name if known_before is None else None), "".join(self._out)

    def _stop(self) -> None:
        self._state = "stopped"
        self._pending = ""
        self._parameter = None

    def _read_function(self) -> None:
        text = self._pending.lstrip()
        match = xml_function_open_regex.match(text)
        if match is None:
            if not (
                "<function=".startswith(text)
                or _partial_function_open_regex.fullmatch(text) is not None
            ):
                self._stop()
            return
        name = match.group(1).strip()
        parameters = _tool_parameters(name, self._tools)
        properties = parameters.get("properties")
        if not isinstance(properties, dict) or not properties:
            # _parse_xml_with_schema doesn't read calls to tools without parameters
            self._stop()
            return
        self.name = name
        self._parameters_schema = parameters
        self._properties = cast(dict[str, Any], properties)
        self._pending = text[match.end() :]
        self._state = "body"

    def _read_body(self) -> None:
        """Before the first parameter"""
        tag = _xml_parameter_open_regex.search(self._pending)
        if tag is None:
            text = self._pending.lstrip()
            if text and not _could_become_tag(text):
                self._stop()
            return
        if self._pending[: tag.start()].strip():
            self._stop()
            return
        self._start_parameter(tag.group(1).strip())
        self._pending = self._pending[tag.end() :]

    def _start_parameter(self, name: str) -> None:
        if name not in self._properties or name in self._seen:
            # A name the tool doesn't have, or a second value for the same one
            self._stop()
            return
        schema = cast(object, self._properties.get(name))
        streams = (
            isinstance(schema, dict)
            and cast(dict[str, object], schema).get("type") == "string"
        )
        self._parameter = _StreamedParameter(
            name=name,
            key=("{" if not self._seen else ", ") + json.dumps(name) + ": ",
            streams=streams,
            raw_parts=[],
            sent_parts=[],
        )
        self._seen.append(name)
        self._state = "value"

    def _read_value(self) -> bool:
        """Read what is pending of the current value; True if a next value started"""
        parameter = self._parameter
        assert parameter is not None
        pending = self._pending
        tag = _xml_parameter_open_regex.search(pending)
        stop_at = min(
            (
                index
                for index in (pending.find("<function="), pending.find("</function>"))
                if index != -1
            ),
            default=-1,
        )
        if stop_at != -1 and (tag is None or stop_at < tag.start()):
            # The end of the call (or something the schema parser reads differently):
            # the rest comes from the parse of the whole call
            self._stop()
            return False
        if tag is not None:
            name = tag.group(1).strip()
            if name not in self._properties or name in self._seen:
                # A name the tool doesn't have (the schema parser may read the tag as
                # part of the value), or a second value for the same one
                self._stop()
                return False
            parameter.raw_parts.append(pending[: tag.start()])
            self._pending = pending[tag.end() :]
            if not self._finish_value(parameter):
                self._stop()
                return False
            self._start_parameter(name)
            return True
        decided = _undecided_tail_start(pending)
        self._send_value_text(parameter, pending[:decided])
        self._pending = pending[decided:]
        return False

    def _send_value_text(self, parameter: _StreamedParameter, text: str) -> None:
        """Text that is part of the value, whatever follows it"""
        if not text:
            return
        parameter.raw_parts.append(text)
        if not parameter.started:
            parameter.started = True
            text = text.removeprefix("\n")
        if not parameter.streams:
            return
        if not parameter.key_sent:
            parameter.unsent += text
            if "null".startswith(parameter.unsent.lower()):
                return
            text = parameter.unsent
            parameter.unsent = ""
            parameter.key_sent = True
            self._out.append(parameter.key)
            self._send_value_json(parameter, '"')
        self._send_value_json(parameter, _json_string_body(text))

    def _send_value_json(self, parameter: _StreamedParameter, json_text: str) -> None:
        parameter.sent_parts.append(json_text)
        self._out.append(json_text)

    def _finish_value(self, parameter: _StreamedParameter) -> bool:
        """Send the rest of a value whose end is known; False if what was sent of it
        isn't the start of what the schema parser makes of it"""
        value = _closed_parameter_value("".join(parameter.raw_parts))
        try:
            typed = _typed_parameter(parameter.name, value, self._parameters_schema)
        except Exception:
            # _parse_xml_with_schema gives up on the call, and another parser reads it
            return False
        coerced = cast(
            dict[str, object],
            _coerce_tool_arg_with_schema(
                {parameter.name: typed},
                self._parameters_schema,
                self._parameters_schema,
            ),
        )
        value_json = json.dumps(coerced[parameter.name])
        sent = "".join(parameter.sent_parts)
        if not value_json.startswith(sent):
            return False
        if not parameter.key_sent:
            parameter.key_sent = True
            self._out.append(parameter.key)
        self._out.append(value_json[len(sent) :])
        return True


def _tool_parameters(name: str, tools: list[dict[str, Any]]) -> dict[str, Any]:
    for tool in tools:
        function = cast(object, tool.get("function"))
        if (
            isinstance(function, dict)
            and cast(dict[str, object], function).get("name") == name
        ):
            parameters = cast(dict[str, object], function).get("parameters")
            if isinstance(parameters, dict):
                return cast(dict[str, Any], parameters)
    return {}


def make_mlx_parser(
    tool_call_start: str,
    tool_call_end: str,
    tool_parser: Callable[
        [str, list[dict[str, Any]] | None], dict[str, Any] | list[dict[str, Any]]
    ],
) -> ToolParser:
    """Wrap one of mlx-lm's tool parsers. They take the request's tools as their second
    argument, as mlx-lm's server passes them: some (e.g. glm47, qwen3_coder) read the
    tools' schemas to keep string arguments as written instead of decoding them as JSON."""

    def parse_tool_calls(
        text: str, tools: list[dict[str, Any]] | None
    ) -> list[ToolCallItem] | None:
        text = text.removeprefix(tool_call_start)
        text = text.removesuffix(tool_call_end)
        try:
            parsed = tool_parser(text, tools)
        except Exception:
            parsed = None
        if "<function=" in text and (
            parsed is None or (isinstance(parsed, dict) and not parsed.get("arguments"))
        ):
            parsed = _parse_xml_lenient(text) or parsed
        if parsed is None:
            return None
        try:
            if isinstance(parsed, list):
                return [ToolCallItem.model_validate(_flatten(p)) for p in parsed]
            else:
                return [ToolCallItem.model_validate(_flatten(parsed))]

        except Exception:
            return None

    return ToolParser(
        start_parsing=tool_call_start,
        end_parsing=tool_call_end,
        _inner_parser=parse_tool_calls,
        # Compared by name: mlx_lm needs MLX, which this module does without
        calls_are_function_tags=tool_parser.__module__
        == "mlx_lm.tool_parsers.qwen3_coder",
    )


# TODO / example code:
def _parse_json_calls(
    text: str, _tools: list[dict[str, Any]] | None
) -> list[ToolCallItem] | None:
    try:
        text = text.removeprefix("<tool_call>")
        text = text.removesuffix("</tool_call>")
        top_level = {
            k: json.dumps(v) if isinstance(v, (dict, list)) else v
            for k, v in json.loads(text).items()  # pyright: ignore[reportAny]
        }
        return [ToolCallItem.model_validate(top_level)]
    except Exception:
        return None


def _flatten(p: dict[str, Any]) -> dict[str, str]:
    return {
        k: json.dumps(v) if isinstance(v, (dict, list)) else str(v)  # pyright: ignore[reportAny]
        for k, v in p.items()  # pyright: ignore[reportAny]
    }


def make_json_parser() -> ToolParser:
    return ToolParser(
        start_parsing="<tool_call>",
        end_parsing="</tool_call>",
        _inner_parser=_parse_json_calls,
    )


def infer_tool_parser(chat_template: str) -> ToolParser | None:
    """Attempt to auto-infer a tool parser from the chat template."""
    if "<tool_call>" in chat_template and "tool_call.name" in chat_template:
        return make_json_parser()
    return None
