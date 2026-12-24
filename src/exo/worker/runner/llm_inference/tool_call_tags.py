"""Which of the tool-call tags a model writes start and end a call.

The tags are ordinary words to a model that writes about them: in its thinking, in its answer
or inside an argument (a file with a parser's test, say). FunctionCallTags tells those from
real ones for the calls of Qwen3-Coder's format, by what is written around them:

    <tool_call>
    <function=name>
    <parameter=key>
    value
    </parameter>
    </function>
    </tool_call>
"""

import re
from collections.abc import Generator, Iterable
from dataclasses import dataclass
from typing import final

from exo.shared.types.worker.runner_response import GenerationResponse
from exo.worker.runner.llm_inference.tool_parsers import (
    quoted_call_regex,
    xml_function_open_regex,
)

_FUNCTION = "<function="
_partial_function_open_regex = re.compile(r"<function=[^>\n]*")
_quoted_call_start_regex = re.compile(r"<tool_call>\s*<function=")


@dataclass(frozen=True)
class TaggedResponse:
    response: GenerationResponse | None
    starts_call: bool = False
    ends_call: bool = False


def tag_every_match(
    responses: Iterable[GenerationResponse | None], start: str, end: str
) -> Generator[TaggedResponse]:
    """Every start tag starts a call and the next end tag ends it."""
    in_call = False
    for response in responses:
        if response is None:
            yield TaggedResponse(None)
            continue
        starts = not in_call and response.text.startswith(start)
        ends = (in_call or starts) and response.text.endswith(end)
        in_call = (in_call or starts) and not ends
        yield TaggedResponse(response, starts, ends)


def tag_function_calls(
    responses: Iterable[GenerationResponse | None],
    start: str,
    end: str,
    names: frozenset[str],
) -> Generator[TaggedResponse]:
    """Only the tags of real calls. A tag is held back until what follows it decides."""
    tags = FunctionCallTags(start, end, names)
    for response in responses:
        if response is None:
            yield TaggedResponse(None)
        else:
            yield from tags.feed(response)


@final
class FunctionCallTags:
    def __init__(self, start: str, end: str, names: frozenset[str]) -> None:
        self._start = start
        self._end = end
        self._names = names
        self._in_call = False
        # The next response is the first of a call
        self._starting = False
        self._call: list[str] = []
        # A tag that may be real, and what came after it
        self._held: list[GenerationResponse] = []
        # The end tag held may end a call that the argument quotes
        self._in_quoted_call = False

    def feed(self, response: GenerationResponse) -> list[TaggedResponse]:
        if self._in_call:
            return self._inside(response)
        return self._outside(response)

    def _outside(self, response: GenerationResponse) -> list[TaggedResponse]:
        if not self._held and not response.text.startswith(self._start):
            return [TaggedResponse(response)]
        self._held.append(response)
        in_thinking = self._held[0].is_thinking
        written = "".join(held.text for held in self._held).removeprefix(self._start)
        starts = self._starts_call(written.lstrip(), in_thinking)
        if response.finish_reason is not None:
            if starts is None:
                # Cut off by the length limit it may have been a call: no text for the
                # client. A model that ends there itself meant the word.
                starts = response.finish_reason == "length"
        elif response.is_thinking != in_thinking:
            # The thinking ended right after the tag
            starts = False
        if starts is None:
            return []

        held, self._held = self._held, []
        if starts:
            self._in_call = self._starting = True
            self._call = []
            return self._feed_all(held)
        *before, last = held
        if not before:
            return [TaggedResponse(last)]
        # The last one, which decided it, may be a tag itself
        return [*map(TaggedResponse, before), *self._outside(last)]

    def _starts_call(self, written: str, in_thinking: bool) -> bool | None:
        """Whether a start tag with this after it starts a call; None if that is open"""
        if not written.startswith(_FUNCTION):
            return None if _FUNCTION.startswith(written) else False
        if not in_thinking or not self._names:
            return True
        # Models do call tools while still thinking, but they also recall the format there,
        # with a function that doesn't exist
        opening = xml_function_open_regex.match(written)
        if opening is not None:
            return opening.group(1).strip() in self._names
        return None if _partial_function_open_regex.fullmatch(written) else False

    def _inside(self, response: GenerationResponse) -> list[TaggedResponse]:
        if self._held:
            self._held.append(response)
            ends = self._held_tag_ends_call(response.finish_reason)
            if ends is None:
                return []
            (tag, *after), self._held = self._held, []
            self._in_call = not ends
            return [self._tagged(tag, ends=ends), *self._feed_all(after)]

        self._call.append(response.text)
        if not response.text.endswith(self._end):
            return [self._tagged(response)]
        # Without the calls it quotes, whose tags are text
        call = "".join(self._call).removesuffix(self._end)
        opening = call.find(_FUNCTION) + len(_FUNCTION)
        written = quoted_call_regex.sub("", call[opening:]).rstrip()
        self._in_quoted_call = _quoted_call_start_regex.search(written) is not None
        ends = not self._in_quoted_call and written.endswith(
            ("</function>", "</parameter>")
        )
        if not ends and response.finish_reason is None:
            self._held = [response]
            return []
        ends = ends or response.finish_reason != "length"
        self._in_call = not ends
        return [self._tagged(response, ends=ends)]

    def _held_tag_ends_call(self, finish_reason: str | None) -> bool | None:
        """An end tag that doesn't come after the call's other closing tags: the model left
        those out if the reply or another call follows, and else it is part of an argument.
        None if that is open."""
        after = "".join(held.text for held in self._held[1:]).lstrip()
        if finish_reason is not None:
            # At the length limit the argument may have gone on
            return not after and finish_reason != "length"
        if not after:
            return None
        if self._in_quoted_call:
            # What follows may be one more quoted call
            return False
        if after.startswith(self._start):
            return self._starts_call(
                after.removeprefix(self._start).lstrip(), in_thinking=False
            )
        return None if self._start.startswith(after) else False

    def _tagged(
        self, response: GenerationResponse, ends: bool = False
    ) -> TaggedResponse:
        starts, self._starting = self._starting, False
        return TaggedResponse(response, starts, ends)

    def _feed_all(self, responses: list[GenerationResponse]) -> list[TaggedResponse]:
        return [tagged for response in responses for tagged in self.feed(response)]
