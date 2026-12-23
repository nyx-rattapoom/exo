# pyright: reportPrivateUsage=false, reportAny=false
"""A picture in a tool's result (a screenshot, say) reaches the model.
(Needs MLX: the vision pipeline imports it.)"""

from typing import Any, cast

import jinja2
import pytest
from mlx_lm.tokenizer_utils import TokenizerWrapper

from exo.shared.types.common import ModelId
from exo.shared.types.text_generation import (
    InputMessage,
    InputMessageContent,
    TextGenerationTaskParams,
)
from exo.worker.engines.mlx.utils_mlx import apply_chat_template
from exo.worker.engines.mlx.vision import vision_prompt

IMAGE = "<|image_pad|>"

# Renders the parts of any message, as Qwen's own template does
QWEN_LIKE = """
{%- macro render(content) -%}
{%- if content is string -%}{{ content }}{%- else -%}
{%- for part in content -%}
{%- if part.type == 'image' -%}[<|image_pad|>]{%- else -%}{{ part.text }}{%- endif -%}
{%- endfor -%}{%- endif -%}
{%- endmacro -%}
{%- for m in messages -%}<{{ m.role }}>{{ render(m.content) }}</{{ m.role }}>{%- endfor -%}"""
# Takes only text from a tool
TEXT_ONLY_TOOLS = QWEN_LIKE.replace(
    "{%- for m in messages -%}",
    "{%- for m in messages -%}{%- if m.role == 'tool' and m.content is not string -%}"
    "{{ raise_exception('text only') }}{%- endif -%}",
)
# Silently leaves out a tool's pictures
DROPS_PICTURES = QWEN_LIKE.replace(
    "render(m.content)",
    "render(m.content if m.role != 'tool' or m.content is string else"
    " m.content | rejectattr('type', 'equalto', 'image') | list)",
)


class _Tokenizer:
    has_thinking = False
    think_start = None

    def __init__(self, template: str):
        def fail(message: str) -> None:
            raise jinja2.TemplateError(message)

        environment = jinja2.Environment()
        environment.globals["raise_exception"] = fail  # pyright: ignore[reportArgumentType]
        self._template = environment.from_string(template)
        self.chat_template = template

    def apply_chat_template(self, messages: list[dict[str, Any]], **_: object) -> str:
        return self._template.render(messages=messages)


def _tokenizer(template: str) -> TokenizerWrapper:
    return cast(TokenizerWrapper, cast(object, _Tokenizer(template)))


PICTURE = {"type": "image"}
MESSAGES: list[dict[str, Any]] = [
    {"role": "user", "content": [PICTURE, {"type": "text", "text": "Like this?"}]},
    {"role": "assistant", "content": "I'll look."},
    {
        "role": "tool",
        "tool_call_id": "c1",
        "content": [{"type": "text", "text": "Saved."}, PICTURE],
    },
    {"role": "tool", "tool_call_id": "c2", "content": "Closed."},
]
PARAMS = TextGenerationTaskParams(
    model=ModelId("test/vision"),
    input=[InputMessage(role="user", content=InputMessageContent("Like this?"))],
    enable_thinking=False,
    chat_template_messages=MESSAGES,
)


def _prompt(template: str) -> str:
    return vision_prompt(
        _tokenizer(template), MESSAGES, "qwen3_5", [2, 3], IMAGE, PARAMS
    )


def test_a_tool_results_picture_is_in_the_prompt_where_the_tool_put_it():
    assert _prompt(QWEN_LIKE) == (
        f"<user>[{IMAGE * 2}]Like this?</user><assistant>I'll look.</assistant>"
        f"<tool>Saved.[{IMAGE * 3}]</tool><tool>Closed.</tool>"
    )


@pytest.mark.parametrize("template", [TEXT_ONLY_TOOLS, DROPS_PICTURES])
def test_a_template_without_pictures_in_tool_results_gets_them_from_the_user(
    template: str,
):
    assert _prompt(template) == (
        f"<user>[{IMAGE * 2}]Like this?</user><assistant>I'll look.</assistant>"
        f"<tool>Saved.</tool><tool>Closed.</tool><user>[{IMAGE * 3}]</user>"
    )


def test_a_model_without_vision_is_told_that_there_was_a_picture():
    params = PARAMS.model_copy(update={"chat_template_messages": MESSAGES[1:]})

    prompt = apply_chat_template(_tokenizer(TEXT_ONLY_TOOLS), params)

    assert IMAGE not in prompt
    assert (
        "<tool>Saved.\n[image: not shown, this model reads only text]</tool>" in prompt
    )
    # The request itself is as it was
    assert params.chat_template_messages is not None
    assert isinstance(params.chat_template_messages[1]["content"], list)
