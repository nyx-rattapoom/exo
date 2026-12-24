from collections.abc import Generator
from typing import Any, Literal

from exo.api.types import (
    FinishReason,
    GenerationStats,
    ImageGenerationStats,
    ToolCallItem,
    TopLogprobItem,
    Usage,
)
from exo.utils.pydantic_ext import TaggedModel


class BaseRunnerResponse(TaggedModel):
    pass


class GenerationResponse(BaseRunnerResponse):
    text: str
    token: int
    logprob: float | None = None
    top_logprobs: list[TopLogprobItem] | None = None
    finish_reason: FinishReason | None = None
    stats: GenerationStats | None = None
    usage: Usage | None
    is_thinking: bool = False


class ImageGenerationResponse(BaseRunnerResponse):
    image_data: bytes
    format: Literal["png", "jpeg", "webp"] = "png"
    stats: ImageGenerationStats | None = None
    image_index: int = 0

    def __repr_args__(self) -> Generator[tuple[str, Any], None, None]:
        for name, value in super().__repr_args__():  # pyright: ignore[reportAny]
            if name == "image_data":
                yield name, f"<{len(self.image_data)} bytes>"
            elif name is not None:
                yield name, value


class PartialImageResponse(BaseRunnerResponse):
    image_data: bytes
    format: Literal["png", "jpeg", "webp"] = "png"
    partial_index: int
    total_partials: int
    image_index: int = 0

    def __repr_args__(self) -> Generator[tuple[str, Any], None, None]:
        for name, value in super().__repr_args__():  # pyright: ignore[reportAny]
            if name == "image_data":
                yield name, f"<{len(self.image_data)} bytes>"
            elif name is not None:
                yield name, value


class ToolCallResponse(BaseRunnerResponse):
    """A reply's whole tool calls, which end it. "length": the reply was cut off in
    another call after these."""

    tool_calls: list[ToolCallItem]
    usage: Usage | None
    stats: GenerationStats | None = None
    finish_reason: Literal["tool_calls", "length"] = "tool_calls"


class ToolCallDeltaResponse(BaseRunnerResponse):
    """Part of a tool call while the model writes it, for streaming clients: the first
    carries the call's name, the rest the next part of its arguments (JSON). The
    ToolCallResponse that completes it carries the same id, and its arguments start
    with these parts."""

    index: int
    id: str
    name: str | None = None
    arguments: str = ""


class FinishedResponse(BaseRunnerResponse):
    pass


class ModelLoadingResponse(BaseRunnerResponse):
    layers_loaded: int
    total: int


class CancelledResponse(BaseRunnerResponse):
    pass


class HeldResponse(BaseRunnerResponse):
    """A token was generated, but the output parsers hold it back (a tool call being
    written): nothing to stream yet, though the request is making progress."""


class PrefillProgressResponse(BaseRunnerResponse):
    processed_tokens: int
    total_tokens: int
