from collections.abc import Generator, Iterator
from typing import Any
from uuid import uuid4

from mlx_lm.tokenizer_utils import TokenizerWrapper

from exo.api.types import ToolCallItem
from exo.shared.types.chunks import (
    ErrorChunk,
    GenerationChunk,
    TokenChunk,
    ToolCallChunk,
    ToolCallDeltaChunk,
)
from exo.shared.types.common import ModelId
from exo.shared.types.worker.runner_response import (
    GenerationResponse,
    ToolCallDeltaResponse,
    ToolCallResponse,
)
from exo.worker.engines.mlx.models.registry import architecture_for_model_class
from exo.worker.engines.mlx.types import Model
from exo.worker.engines.mlx.utils_mlx import (
    detect_thinking_prompt_suffix,
)
from exo.worker.runner.bootstrap import logger
from exo.worker.runner.llm_inference.tool_call_tags import (
    tag_every_match,
    tag_function_calls,
)
from exo.worker.runner.llm_inference.tool_parsers import (
    ToolParser,
    XmlToolCallArgumentStream,
    coerce_tool_calls_to_schemas,
    tool_names,
)

ParsedResponse = GenerationResponse | ToolCallResponse | ToolCallDeltaResponse


def count_reasoning_tokens(
    responses: Generator[ParsedResponse | None],
) -> Generator[ParsedResponse | None]:
    """Count tokens with is_thinking=True and patch the total into Usage on the final response."""
    reasoning_tokens = 0
    for response in responses:
        if response is None or isinstance(response, ToolCallDeltaResponse):
            yield response
            continue
        if isinstance(response, GenerationResponse) and response.is_thinking:
            reasoning_tokens += 1
        if response.usage is not None and reasoning_tokens > 0:
            response = response.model_copy(
                update={
                    "usage": response.usage.model_copy(
                        update={
                            "completion_tokens_details": response.usage.completion_tokens_details.model_copy(
                                update={"reasoning_tokens": reasoning_tokens}
                            )
                        }
                    )
                }
            )
        yield response


def apply_all_parsers(
    receiver: Generator[GenerationResponse | None],
    prompt: str,
    tool_parser: ToolParser | None,
    tokenizer: TokenizerWrapper,
    model_type: type[Model],
    model_id: ModelId,
    tools: list[dict[str, Any]] | None,
    stream_tool_calls: bool = False,
) -> Iterator[GenerationChunk | None]:
    """The chunks of a reply. With stream_tool_calls, a tool call that is being written
    also goes out in parts (ToolCallDeltaChunk) for streaming clients, where the parser
    can follow it (see parse_tool_calls)."""
    generator = receiver

    normalized_id = model_id.normalize().lower()
    architecture = architecture_for_model_class(model_type)
    output_parser = None if architecture is None else architecture.output_parser
    if (
        output_parser is not None
        and output_parser.applies_to_model_id(normalized_id)
        and output_parser.applies_to_prompt(prompt)
    ):
        if output_parser.after_thinking_parser and tokenizer.has_thinking:
            generator = parse_thinking_models(
                generator,
                tokenizer.think_start,
                tokenizer.think_end,
                starts_in_thinking=detect_thinking_prompt_suffix(prompt, tokenizer),
            )
        if output_parser.parse_with_tool_names is not None and tools is not None:
            generator = output_parser.parse_with_tool_names(
                generator, tool_names(tools)
            )
        else:
            generator = output_parser.parse(generator)
        if output_parser.coerces_to_tool_schemas and tools:
            generator = coerce_tool_call_responses(generator, tools)
    else:
        if tokenizer.has_thinking:
            generator = parse_thinking_models(
                generator,
                tokenizer.think_start,
                tokenizer.think_end,
                starts_in_thinking=detect_thinking_prompt_suffix(prompt, tokenizer),
            )

        if tool_parser:
            generator = parse_tool_calls(
                generator, tool_parser, tools, stream_arguments=stream_tool_calls
            )

    generator = count_reasoning_tokens(generator)

    return map(lambda r: map_responses_to_chunks(r, model_id), generator)


def coerce_tool_call_responses(
    responses: Generator[GenerationResponse | ToolCallResponse | None],
    tools: list[dict[str, Any]],
) -> Generator[GenerationResponse | ToolCallResponse | None]:
    for response in responses:
        if isinstance(response, ToolCallResponse):
            response = response.model_copy(
                update={
                    "tool_calls": coerce_tool_calls_to_schemas(
                        response.tool_calls, tools
                    )
                }
            )
        yield response


def map_responses_to_chunks(
    response: ParsedResponse | None, model_id: ModelId
) -> GenerationChunk | None:
    match response:
        case None:
            return None
        case GenerationResponse():
            if response.finish_reason == "error":
                return ErrorChunk(
                    error_message=response.text,
                    model=model_id,
                )
            else:
                finish_reason = response.finish_reason
                assert finish_reason not in (
                    "error",
                    "tool_calls",
                    "function_call",
                )
                return TokenChunk(
                    model=model_id,
                    text=response.text,
                    token_id=response.token,
                    usage=response.usage,
                    finish_reason=finish_reason,
                    stats=response.stats,
                    logprob=response.logprob,
                    top_logprobs=response.top_logprobs,
                    is_thinking=response.is_thinking,
                )
        case ToolCallResponse():
            return ToolCallChunk(
                tool_calls=response.tool_calls,
                model=model_id,
                usage=response.usage,
                stats=response.stats,
                finish_reason=response.finish_reason,
            )
        case ToolCallDeltaResponse():
            return ToolCallDeltaChunk(
                model=model_id,
                index=response.index,
                id=response.id,
                name=response.name,
                arguments=response.arguments,
            )


def parse_thinking_models(
    responses: Generator[GenerationResponse | None],
    think_start: str | None,
    think_end: str | None,
    starts_in_thinking: bool = True,
) -> Generator[GenerationResponse | None]:
    """Route thinking tokens via is_thinking flag.

    Swallows think tag tokens, sets is_thinking on all others.
    Always yields tokens with finish_reason to avoid hanging the chunk stream.
    """
    is_thinking = starts_in_thinking
    accumulated = ""
    pending_buffer: list[GenerationResponse] = []

    def drain_pending(_is_thinking: bool):
        for buffered in pending_buffer:
            yield buffered.model_copy(update={"is_thinking": _is_thinking})
        pending_buffer.clear()

    for response in responses:
        if response is None:
            yield None
            continue

        accumulated += response.text

        if response.finish_reason is not None:
            yield from drain_pending(is_thinking)
            yield response.model_copy(update={"is_thinking": False})
            continue

        if accumulated == think_start and not is_thinking:
            is_thinking = True
            accumulated = ""
            pending_buffer.clear()
            continue
        if accumulated == think_end and is_thinking:
            is_thinking = False
            accumulated = ""
            pending_buffer.clear()
            continue

        if (think_start and accumulated == think_start[: len(accumulated)]) or (
            think_end and accumulated == think_end[: len(accumulated)]
        ):
            pending_buffer.append(response)
            continue

        accumulated = ""

        yield from drain_pending(is_thinking)
        yield response.model_copy(update={"is_thinking": is_thinking})


def _without_finish(response: GenerationResponse, text: str) -> GenerationResponse:
    """`text` in place of a last response's own; the ToolCallResponse that follows it
    carries the finish, usage and stats"""
    return response.model_copy(
        update={
            "text": text,
            "token": 0,
            "finish_reason": None,
            "usage": None,
            "stats": None,
        }
    )


def parse_tool_calls(
    responses: Generator[GenerationResponse | None],
    tool_parser: ToolParser,
    tools: list[dict[str, Any]] | None,
    stream_arguments: bool = False,
) -> Generator[ParsedResponse | None]:
    """Tool calls out of the model's text. A call is parsed once it is complete; with
    stream_arguments (and the request's tools), a Qwen3-Coder style call also goes out
    in parts as it is written (ToolCallDeltaResponse), so that a streaming client sees
    a large call grow instead of nothing for minutes."""
    in_tool_call = False
    tool_call_text_parts: list[str] = []
    accumulated_tool_calls: list[ToolCallItem] = []
    # The call being written, followed for streaming: its id, once it has been announced
    argument_stream: XmlToolCallArgumentStream | None = None
    streamed_call_id: str | None = None
    # Calls streamed in part that never parsed: the client has them at their index
    orphaned_calls = 0

    start, end = tool_parser.start_parsing, tool_parser.end_parsing
    if tool_parser.calls_are_function_tags:
        tagged_responses = tag_function_calls(
            responses, start, end, tool_names(tools or [])
        )
    else:
        tagged_responses = tag_every_match(responses, start, end)

    for tagged in tagged_responses:
        response = tagged.response
        if response is None:
            yield None
            continue

        if tagged.starts_call:
            in_tool_call = True
            if stream_arguments and tools:
                argument_stream = XmlToolCallArgumentStream(tools)
                streamed_call_id = None

        if not tagged.ends_call and response.text.endswith(end):
            # An end tag that is part of an argument: the rest of the call goes out once
            # it is complete, when it is certain what belongs to the argument
            argument_stream = None

        if (
            in_tool_call
            and argument_stream is not None
            and not tagged.ends_call
            and response.finish_reason is None
        ):
            text = response.text
            if not tool_call_text_parts:
                text = text.removeprefix(start)
            name, arguments = argument_stream.feed(text)
            if name is not None:
                streamed_call_id = str(uuid4())
                yield ToolCallDeltaResponse(
                    index=len(accumulated_tool_calls) + orphaned_calls,
                    id=streamed_call_id,
                    name=name,
                )
            if arguments and streamed_call_id is not None:
                yield ToolCallDeltaResponse(
                    index=len(accumulated_tool_calls) + orphaned_calls,
                    id=streamed_call_id,
                    arguments=arguments,
                )

        if (
            not in_tool_call
            and (accumulated_tool_calls or orphaned_calls)
            and (response.stats is not None or response.finish_reason is not None)
        ):
            yield ToolCallResponse(
                tool_calls=accumulated_tool_calls,
                usage=response.usage,
                stats=response.stats,
            )
            accumulated_tool_calls.clear()
            continue

        if not in_tool_call:
            yield response
            continue

        tool_call_text_parts.append(response.text)
        if tagged.ends_call:
            # parse the actual tool calls from the tool call text
            combined = "".join(tool_call_text_parts)
            parsed = tool_parser.parse(combined.strip(), tools=tools)
            logger.info(f"parsed {tool_call_text_parts=} into {parsed=}")
            in_tool_call = False
            tool_call_text_parts = []
            argument_stream = None
            if parsed and streamed_call_id is not None:
                # The client already has the call under this id
                parsed[0] = parsed[0].model_copy(update={"id": streamed_call_id})
            elif streamed_call_id is not None:
                # The client has the call in part and can't take it back: it stays as
                # it is, and the reply ends with the tool calls
                logger.warning(
                    f"tool call {streamed_call_id} was streamed but its text doesn't parse"
                )
                orphaned_calls += 1
                parsed = []
            streamed_call_id = None

            is_terminal = (
                response.finish_reason is not None or response.stats is not None
            )
            if parsed is None:
                # What the model wrote isn't a tool call we can read: give it back as text, as
                # other OpenAI-compatible servers do, rather than failing the request
                logger.warning(f"tool call parsing failed for text {combined}")
                if not ((accumulated_tool_calls or orphaned_calls) and is_terminal):
                    yield response.model_copy(update={"text": combined, "token": 0})
                    continue
                # Earlier calls in this turn parsed: without this they would be dropped when
                # the stream ends. The text goes out without the finish, and the
                # ToolCallResponse below carries the finish, usage and stats.
                yield _without_finish(response, combined)
            else:
                accumulated_tool_calls.extend(parsed)
            if (accumulated_tool_calls or orphaned_calls) and is_terminal:
                yield ToolCallResponse(
                    tool_calls=accumulated_tool_calls,
                    usage=response.usage,
                    stats=response.stats,
                )
                accumulated_tool_calls.clear()
            continue

        if response.finish_reason is not None:
            # The reply ended inside a call. What a streaming client has of the call stays
            # as it is; otherwise nobody has seen it, and its text goes out only if the
            # model itself ended there: cut off by max_tokens it is no answer, and the
            # finish reason tells the client.
            cut_off = response.finish_reason == "length"
            logger.info(f"tool call interrupted by {response.finish_reason}")
            unread = (
                ""
                if cut_off or streamed_call_id is not None
                else "".join(tool_call_text_parts)
            )
            if not accumulated_tool_calls:
                yield response.model_copy(update={"text": unread, "token": 0})
                continue
            # The calls before it are whole
            if unread:
                yield _without_finish(response, unread)
            yield ToolCallResponse(
                tool_calls=accumulated_tool_calls,
                usage=response.usage,
                stats=response.stats,
                finish_reason="length" if cut_off else "tool_calls",
            )
            accumulated_tool_calls.clear()

    if not accumulated_tool_calls:
        logger.warning("Tool calls should have all been emitted but were not")
