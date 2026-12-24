"""tool_choice and parallel_tool_calls, for every API that has them.

The model can't be made to call a tool: nothing constrains what it writes. So it is offered
only the tools it may call and told when it must (Qwen4, with thinking off, also has the
start of the call written for it: worker/engines/mlx/generator/forced_tool_call.py), and the
reply is then held to the choice:
a call that wasn't allowed is left out, and an answer in text where a call was required ends
with an error (TOOL_NOT_CALLED) rather than pass for what the client asked for.
"""

import contextlib
from collections.abc import AsyncGenerator
from typing import cast

from fastapi import HTTPException

from exo.shared.logging import logger
from exo.shared.request_errors import TOOL_NOT_CALLED
from exo.shared.types.chunks import (
    ErrorChunk,
    PrefillProgressChunk,
    TokenChunk,
    ToolCallChunk,
    ToolCallDeltaChunk,
)
from exo.shared.types.text_generation import (
    InputMessageContent,
    TextGenerationTaskParams,
    ToolChoice,
)

TextChunk = (
    PrefillProgressChunk | ErrorChunk | ToolCallChunk | ToolCallDeltaChunk | TokenChunk
)

# What the APIs call the same choices ("any" is Claude's)
_MODES: dict[object, ToolChoice] = {
    None: "auto",
    "auto": "auto",
    "none": "none",
    "required": "required",
    "any": "required",
}


def _refused(reason: str) -> HTTPException:
    return HTTPException(status_code=400, detail=f"tool_choice {reason}")


def _read_choice(tool_choice: object) -> tuple[ToolChoice, str | None]:
    """The mode a tool_choice asks for, and the function if it names one: Chat Completions'
    {"type": "function", "function": {"name": ...}}, Responses' {"type": "function",
    "name": ...} or Claude's {"type": "tool", "name": ...}"""
    choice = tool_choice
    if isinstance(tool_choice, dict):
        fields = cast(dict[str, object], tool_choice)
        choice = fields.get("type")
        if choice in ("function", "tool"):
            function = fields.get("function", fields)
            name = (
                cast(dict[str, object], function).get("name")
                if isinstance(function, dict)
                else None
            )
            if not isinstance(name, str) or not name:
                raise _refused("names no function")
            return "required", name
    if choice is not None and not isinstance(choice, str):
        raise _refused("must be a string or an object with a type")
    if choice not in _MODES:
        raise _refused(f"{choice!r} is not supported")
    return _MODES[choice], None


def with_tool_choice(
    params: TextGenerationTaskParams,
    tool_choice: object,
    parallel_tool_calls: bool | None = None,
) -> TextGenerationTaskParams:
    """The request with the tools the model may call, and told so if it must call one.
    Raises HTTPException (400) for a choice that can't be kept."""
    mode, name = _read_choice(tool_choice)
    params = params.model_copy(
        update={
            "tool_choice": mode,
            "parallel_tool_calls": parallel_tool_calls is not False,
        }
    )
    if mode == "auto":
        return params
    if mode == "none":
        return params.model_copy(update={"tools": None})

    tools = params.tools or []
    if not tools:
        raise _refused("requires a tool call, but the request has no tools")
    if name is None:
        instruction = (
            "You must call at least one of the available functions in this reply. "
            "Do not answer with text only."
        )
    else:
        tools = [tool for tool in tools if _function_name(tool) == name]
        if not tools:
            raise _refused(f"names a function that is not in tools: {name}")
        instruction = (
            f"You must call the function {name} in this reply. "
            "Do not answer with text only."
        )
    # Prompts are made from the messages if there are any, from the instructions if not.
    # System messages are joined at the start of the prompt, wherever they are.
    messages = params.chat_template_messages
    return params.model_copy(
        update={
            "tools": tools,
            "instructions": InputMessageContent(
                f"{params.instructions}\n{instruction}"
                if params.instructions
                else instruction
            ),
            "chat_template_messages": None
            if messages is None
            else [
                *messages,
                {"role": "system", "content": InputMessageContent(instruction)},
            ],
        }
    )


def _function_name(tool: dict[str, object]) -> object:
    function = tool.get("function")
    if not isinstance(function, dict):
        return None
    return cast(dict[str, object], function).get("name")


def _without_a_call(chunk: ToolCallChunk) -> TokenChunk:
    return TokenChunk(
        model=chunk.model,
        text="",
        token_id=0,
        usage=chunk.usage,
        stats=chunk.stats,
        finish_reason="length" if chunk.finish_reason == "length" else "stop",
    )


async def enforce_tool_choice(
    chunks: AsyncGenerator[TextChunk, None], params: TextGenerationTaskParams
) -> AsyncGenerator[TextChunk, None]:
    """The chunks of a reply, held to the request's tool_choice and parallel_tool_calls"""
    # A benchmark's text isn't parsed for calls
    mode = "auto" if params.bench else params.tool_choice
    one_call = not params.bench and not params.parallel_tool_calls
    allowed = (
        {_function_name(tool) for tool in params.tools or []}
        if mode == "required"
        else None
    )
    can_leave_out = allowed is not None or one_call
    # Calls let through while they are written: their id and their index for the client
    streamed: dict[str, int] = {}
    async with contextlib.aclosing(chunks):
        async for chunk in chunks:
            match chunk:
                case ToolCallDeltaChunk() if mode == "none":
                    continue
                case ToolCallDeltaChunk() if can_leave_out:
                    if (
                        chunk.name is not None
                        and (allowed is None or chunk.name in allowed)
                        and not (one_call and streamed)
                    ):
                        streamed[chunk.id] = len(streamed)
                    if chunk.id in streamed:
                        yield chunk.model_copy(update={"index": streamed[chunk.id]})
                case ToolCallChunk() if mode == "none":
                    logger.warning("Left out a tool call made despite tool_choice none")
                    yield _without_a_call(chunk)
                case ToolCallChunk():
                    calls = [
                        call
                        for call in chunk.tool_calls
                        if allowed is None or call.name in allowed
                    ]
                    if len(calls) < len(chunk.tool_calls):
                        logger.warning("Left out a call to a function not allowed")
                    if one_call and streamed:
                        kept = [call for call in calls if call.id in streamed]
                        yield chunk.model_copy(
                            update={
                                "tool_calls": kept,
                                "finish_reason": "tool_calls"
                                if kept
                                else chunk.finish_reason,
                            }
                        )
                    elif not calls and chunk.tool_calls and mode == "required":
                        if chunk.finish_reason == "length":
                            yield _without_a_call(chunk)
                        else:
                            yield ErrorChunk(
                                model=chunk.model, error_message=TOOL_NOT_CALLED
                            )
                    elif one_call and calls:
                        # Whole, even if the reply was cut off in a call after it
                        yield chunk.model_copy(
                            update={
                                "tool_calls": calls[:1],
                                "finish_reason": "tool_calls",
                            }
                        )
                    else:
                        yield chunk.model_copy(update={"tool_calls": calls})
                case TokenChunk(finish_reason="stop") if mode == "required":
                    logger.warning("The model answered without the tool call required")
                    yield ErrorChunk(model=chunk.model, error_message=TOOL_NOT_CALLED)
                case _:
                    yield chunk
