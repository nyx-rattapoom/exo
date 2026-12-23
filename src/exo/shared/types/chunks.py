from collections.abc import Generator
from typing import Annotated, Any, Literal

from exo.api.types import (
    FinishReason,
    GenerationStats,
    ImageGenerationStats,
    ToolCallItem,
    TopLogprobItem,
    Usage,
)
from exo.shared.models.model_cards import ModelId
from exo.utils.pydantic_ext import ByTag, TaggedModel
from exo.worker.runner.diagnostics import KnownRunnerDiagnostic


class BaseChunk(TaggedModel):
    model: ModelId


class TokenChunk(BaseChunk):
    text: str
    token_id: int
    usage: Usage | None
    finish_reason: Literal["stop", "length", "content_filter"] | None = None
    stats: GenerationStats | None = None
    logprob: float | None = None
    top_logprobs: list[TopLogprobItem] | None = None
    is_thinking: bool = False


class ErrorChunk(BaseChunk):
    # One short sentence for the user (see exo.shared.request_errors); details go to the logs
    error_message: str
    finish_reason: Literal["error"] = "error"

    # NOTE: this is a bad place to put this, creates semantic overlap/confusion;
    #       at some point someone put this somewhere else, thanks :)
    diagnostics: list[KnownRunnerDiagnostic] = []


class ToolCallChunk(BaseChunk):
    tool_calls: list[ToolCallItem]
    usage: Usage | None
    # "length": the reply was cut off in another call after these
    finish_reason: Literal["tool_calls", "length"] = "tool_calls"
    stats: GenerationStats | None = None


class ToolCallDeltaChunk(BaseChunk):
    """Part of a tool call while the model writes it (see ToolCallDeltaResponse); the
    ToolCallChunk that ends the reply carries the whole call."""

    index: int
    id: str
    name: str | None = None
    arguments: str = ""


class ImageChunk(BaseChunk):
    data: str
    chunk_index: int
    total_chunks: int
    image_index: int
    is_partial: bool = False
    partial_index: int | None = None
    total_partials: int | None = None
    stats: ImageGenerationStats | None = None
    format: Literal["png", "jpeg", "webp"] | None = None
    finish_reason: FinishReason | None = None
    error_message: str | None = None

    def __repr_args__(self) -> Generator[tuple[str, Any], None, None]:
        for name, value in super().__repr_args__():  # pyright: ignore[reportAny]
            if name == "data" and hasattr(value, "__len__"):  # pyright: ignore[reportAny]
                yield name, f"<{len(self.data)} chars>"
            elif name is not None:
                yield name, value


class PrefillProgressChunk(BaseChunk):
    """Data class for prefill progress events during streaming."""

    processed_tokens: int
    total_tokens: int


StatusChunk = PrefillProgressChunk
GenerationChunk = (
    TokenChunk | ImageChunk | ToolCallChunk | ToolCallDeltaChunk | ErrorChunk
)
# Validated by tag (see ByTag): every token of a reply is one
Chunk = Annotated[StatusChunk | GenerationChunk, ByTag()]
