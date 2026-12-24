"""The start of the tool call that a request forces (tool_choice "required" or a named
function), written for the model.

The request's instruction to call a tool (api/tool_choice.py) is enough for a model that
thinks first. With thinking off it often answers in text all the same, so there the first
tokens of the reply are set: the opening of a call, up to the function's name if there is
one tool to call, or up to where the model picks among several. The model writes the rest,
so nothing guarantees a valid call.

The tokens are set as they are sampled, not added to the prompt: they are part of the reply
for the tool parsers, the token counts and max_tokens, and the prompt's cache is untouched.
"""

from typing import cast, final

import mlx.core as mx
from mlx_lm.tokenizer_utils import TokenizerWrapper

from exo.shared.types.text_generation import TextGenerationTaskParams
from exo.worker.engines.mlx.models.registry import architecture_for_model
from exo.worker.engines.mlx.types import Model


@final
class StartsWith:
    """A logits processor that makes the reply start with these tokens.

    It goes by how many tokens it is given: each decode loop starts from a few of the
    prompt's last tokens, so its first call, for the reply's first token, tells how many.
    Being asked again for an earlier token, after a wrong draft, is then no matter. Use one
    per request."""

    def __init__(self, tokens: tuple[int, ...]) -> None:
        self._tokens = tokens
        self._prompt_length: int | None = None

    def __call__(self, history: mx.array, logits: mx.array) -> mx.array:
        if self._prompt_length is None:
            self._prompt_length = history.size
        written = history.size - self._prompt_length
        if written >= len(self._tokens):
            return logits
        only = mx.full(logits.shape, -1e9, dtype=logits.dtype)
        only[..., self._tokens[written]] = 0.0
        return only


def forced_tool_call(
    model: Model,
    tokenizer: TokenizerWrapper,
    task: TextGenerationTaskParams,
    prompt: str,
) -> StartsWith | None:
    """What makes the reply start with a tool call; None for a request that doesn't force
    one, for a reply that starts with thinking and for a model whose format isn't known."""
    # A benchmark's reply isn't read for tool calls
    if task.tool_choice != "required" or not task.tools or task.bench:
        return None
    architecture = architecture_for_model(model)
    opening = None if architecture is None else architecture.tool_call_opening
    think_end = tokenizer.think_end
    if opening is None or think_end is None or not prompt.rstrip().endswith(think_end):
        return None
    # Without a name it stops before the `=`, which is one token with the start of most names
    if len(task.tools) == 1:
        function = cast(dict[str, object], task.tools[0]["function"])
        opening += f"={function['name']}>\n"
    return StartsWith(tuple(tokenizer.encode(opening, add_special_tokens=False)))
