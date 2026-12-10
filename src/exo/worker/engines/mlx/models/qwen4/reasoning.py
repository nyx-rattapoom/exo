"""reasoning_effort for Qwen4 MoE's chat template (Qwen4-35B-A3B).

It takes "xhigh", "high" (its default), "low" and "off" and raises on any other value
("medium", "minimal"). With thinking off it ignores the effort.
"""

from exo.shared.types.text_generation import ReasoningEffort, TextGenerationTaskParams
from exo.worker.engines.mlx.models.family import ReasoningEffortHook

_TEMPLATE_EFFORT: dict[ReasoningEffort, str] = {
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "xhigh",
}


def applies_to(task_params: TextGenerationTaskParams) -> bool:
    model = task_params.model.lower()
    return "qwen4-" in model or "qwen-4-" in model


def template_effort(task_params: TextGenerationTaskParams) -> str | None:
    """exo's level mapped onto the template's; None (the template's default) when unset or
    when thinking is off."""
    effort = task_params.reasoning_effort
    if effort is None or task_params.enable_thinking is False:
        return None
    return _TEMPLATE_EFFORT.get(effort)


def thinking_off_suffix(_task_params: TextGenerationTaskParams) -> str | None:
    # The template turns thinking off itself (enable_thinking=false)
    return None


HOOK = ReasoningEffortHook(
    applies_to=applies_to,
    template_effort=template_effort,
    thinking_off_suffix=thinking_off_suffix,
)
