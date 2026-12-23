# pyright: reportAny=false, reportPrivateUsage=false, reportUnusedFunction=false
"""A tool call that a request forces (tool_choice "required" or a named function), with
thinking off: the reply starts with the call's opening on every decode path, and a request
that forces nothing writes what it always did."""

from collections.abc import Generator, Iterator
from pathlib import Path
from typing import Any, Literal, cast

import mlx.core as mx
import pytest
from mlx_lm.tokenizer_utils import TokenizerWrapper
from mlx_lm.tool_parsers import qwen3_coder
from tokenizers import Regex, Tokenizer
from tokenizers.decoders import Fuse
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Split
from transformers import PreTrainedTokenizerFast

from exo.shared.types.chunks import TokenChunk, ToolCallChunk, ToolCallDeltaChunk
from exo.shared.types.common import ModelId
from exo.shared.types.text_generation import (
    InputMessage,
    InputMessageContent,
    TextGenerationTaskParams,
)
from exo.shared.types.worker.runner_response import GenerationResponse
from exo.worker.engines.mlx.cache import KVPrefixCache
from exo.worker.engines.mlx.generator import generate, mtp_speculative
from exo.worker.engines.mlx.generator.forced_tool_call import forced_tool_call
from exo.worker.engines.mlx.models.qwen4.qwen4_exp import Model, Qwen4MoeModel
from exo.worker.engines.mlx.models.qwen4.tests.test_qwen4_exp_mtp import (
    _plain_greedy,
    _with_head,
)
from exo.worker.engines.mlx.types import Model as ExoModel
from exo.worker.runner.llm_inference.model_output_parsers import apply_all_parsers
from exo.worker.runner.llm_inference.tool_parsers import make_mlx_parser

ANY = "<tool_call>\n<function"
NAMED = "<tool_call>\n<function=get_weather>\n"
THINKING_OFF = "<|im_start|>assistant\n<think></think>"
THINKING_ON = "<|im_start|>assistant\n<think>"
PROMPT = f"<|im_start|>user\nHello! How are you?<|im_end|>\n{THINKING_OFF}"
Decoding = Literal["plain", "speculative"]


@pytest.fixture(autouse=True, scope="module")
def _on_the_cpu() -> Generator[None]:
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


@pytest.fixture(scope="module")
def tokenizer() -> TokenizerWrapper:
    """Tags are one token each, as in Qwen4's; anything else is a token a character."""
    tags = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]
    tags += ["<tool_call>", "</tool_call>", "?"]
    words = {chr(i): i for i in range(10, 127) if chr(i) != "?"}
    words |= {tag: 130 + i for i, tag in enumerate(tags)}
    model = Tokenizer(WordLevel(words, unk_token="?"))
    model.add_special_tokens(tags)  # pyright: ignore[reportUnknownMemberType]
    model.pre_tokenizer = Split(Regex(r"[\s\S]"), "isolated")
    model.decoder = Fuse()
    return TokenizerWrapper(
        PreTrainedTokenizerFast(tokenizer_object=model, unk_token="?"),
        eos_token_ids=[255],
    )


@pytest.fixture(scope="module")
def model(tmp_path_factory: pytest.TempPathFactory) -> Model:
    return _with_head(tmp_path_factory.mktemp("model"), Qwen4MoeModel)


def _tool(name: str) -> dict[str, Any]:
    city = {"type": "object", "properties": {"city": {"type": "string"}}}
    return {"type": "function", "function": {"name": name, "parameters": city}}


def _request(*tools: str, **fields: Any) -> TextGenerationTaskParams:
    return TextGenerationTaskParams(
        model=ModelId("tiny"),
        input=[InputMessage(role="user", content=InputMessageContent("Hello!"))],
        max_output_tokens=60,
        temperature=0.0,
        tools=[_tool(name) for name in tools] or None,
        **fields,
    )


def _reply(
    model: Model,
    tokenizer: TokenizerWrapper,
    request: TextGenerationTaskParams,
    prompt: str = PROMPT,
    cache: KVPrefixCache | None = None,
) -> list[GenerationResponse]:
    return list(
        generate.mlx_generate(
            cast(ExoModel, cast(object, model)), tokenizer, request, prompt, cache, None
        )
    )


def _how(decoding: Decoding, patch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Drafts in every step, or a request that decodes plainly"""
    patch.setattr(mtp_speculative, "_ADAPTIVE", False)
    patch.setattr(mtp_speculative, "_MIN_P1", 0.0)
    patch.setattr(mtp_speculative, "_CHAIN_P1", 0.0)
    patch.setattr(mtp_speculative, "_DEPTH2", 0.0)
    return {"logprobs": True} if decoding == "plain" else {}


@pytest.mark.parametrize("decoding", ["plain", "speculative"])
@pytest.mark.parametrize(
    ("tools", "opening"),
    [(("get_weather",), NAMED), (("get_weather", "write_file"), ANY)],
    ids=["one tool", "any tool"],
)
def test_a_forced_reply_starts_with_the_call(
    model: Model,
    tokenizer: TokenizerWrapper,
    monkeypatch: pytest.MonkeyPatch,
    decoding: Decoding,
    tools: tuple[str, ...],
    opening: str,
) -> None:
    extra = _how(decoding, monkeypatch)
    replies = _reply(
        model, tokenizer, _request(*tools, tool_choice="required", **extra)
    )
    start = tokenizer.encode(opening, add_special_tokens=False)
    assert [r.token for r in replies][: len(start)] == start
    # The model goes on by itself: what it would write after that prompt
    prompt = tokenizer.encode(PROMPT, add_special_tokens=False)
    after = _plain_greedy(model, [*prompt, *start], len(replies) - len(start))
    assert [r.token for r in replies][len(start) :] == after
    # Counted as written by the model, not as part of the prompt
    usage = replies[-1].usage
    assert usage is not None
    assert (usage.prompt_tokens, usage.completion_tokens) == (len(prompt), 60)


@pytest.mark.parametrize("decoding", ["plain", "speculative"])
@pytest.mark.parametrize(
    "request_fields",
    [{}, {"tool_choice": "auto"}, {"tool_choice": "none"}],
    ids=["not said", "auto", "none"],
)
def test_a_request_that_forces_nothing_is_unchanged(
    model: Model,
    tokenizer: TokenizerWrapper,
    monkeypatch: pytest.MonkeyPatch,
    decoding: Decoding,
    request_fields: dict[str, Any],
) -> None:
    given: list[int] = []
    real = generate.make_logits_processors

    def none_given(**settings: Any) -> list[Any]:
        processors = cast(list[Any], real(**settings))
        given.append(len(processors))
        return processors

    monkeypatch.setattr(generate, "make_logits_processors", none_given)
    extra = _how(decoding, monkeypatch)
    request = _request("get_weather", **request_fields, **extra)
    assert forced_tool_call(_exo(model), tokenizer, request, PROMPT) is None
    replies = _reply(model, tokenizer, request)
    prompt = tokenizer.encode(PROMPT, add_special_tokens=False)
    assert [r.token for r in replies] == _plain_greedy(model, prompt, len(replies))
    assert given == [0]


def _exo(model: object) -> ExoModel:
    return cast(ExoModel, model)


class _OtherModel:
    pass


def test_what_is_not_forced(model: Model, tokenizer: TokenizerWrapper) -> None:
    required = _request("get_weather", tool_choice="required")

    def forced(
        request: TextGenerationTaskParams = required,
        prompt: str = PROMPT,
        of: object = model,
    ) -> bool:
        return forced_tool_call(_exo(of), tokenizer, request, prompt) is not None

    assert forced()
    # Thinking comes first and reads the instruction, which is enough there
    assert not forced(prompt=THINKING_ON)
    # The client began the answer itself
    assert not forced(prompt=PROMPT + "Sure, ")
    # A benchmark's text isn't read for tool calls
    assert not forced(_request("get_weather", tool_choice="required", bench=True))
    # Written for Qwen4's format alone
    assert not forced(of=_OtherModel())


def test_the_prompt_cache_is_used_as_before(
    model: Model, tokenizer: TokenizerWrapper
) -> None:
    talk = "<|im_start|>user\n" + "word " * 60 + f"<|im_end|>\n{THINKING_OFF}"

    def reused(**fields: Any) -> int:
        cache = KVPrefixCache(None)
        request = _request("get_weather", **fields)
        _reply(model, tokenizer, request, talk, cache)
        usage = _reply(model, tokenizer, request, talk, cache)[-1].usage
        assert usage is not None
        return usage.prompt_tokens_details.cached_tokens

    assert reused(tool_choice="required") == reused() > 0


@pytest.mark.parametrize("tools", [("get_weather",), ("get_weather", "write_file")])
@pytest.mark.parametrize("streamed", [False, True])
def test_the_opening_reaches_the_parser_and_never_the_text(
    model: Model,
    tokenizer: TokenizerWrapper,
    monkeypatch: pytest.MonkeyPatch,
    tools: tuple[str, ...],
    streamed: bool,
) -> None:
    _how("speculative", monkeypatch)
    opening = NAMED if len(tools) == 1 else ANY
    size = len(tokenizer.encode(opening, add_special_tokens=False))
    request = _request(*tools, tool_choice="required")
    written = _reply(model, tokenizer, request)[:size]
    call = f"{NAMED}<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>"

    def reply() -> Generator[GenerationResponse | None]:
        yield from written
        # The rest as a trained model writes it
        for token in tokenizer.encode(call, add_special_tokens=False)[size:]:
            yield GenerationResponse(
                text=tokenizer.decode([token]), token=token, usage=None
            )
        yield GenerationResponse(text="", token=255, usage=None, finish_reason="stop")

    parser = make_mlx_parser("<tool_call>", "</tool_call>", qwen3_coder.parse_tool_call)
    chunks: Iterator[object] = apply_all_parsers(
        reply(),
        PROMPT,
        parser,
        tokenizer,
        cast(Any, Qwen4MoeModel),
        ModelId("local/qwen4-tiny"),
        request.tools,
        stream_tool_calls=streamed,
    )
    seen = list(chunks)
    assert not "".join(c.text for c in seen if isinstance(c, TokenChunk))
    (last,) = [c for c in seen if isinstance(c, ToolCallChunk)]
    assert [(c.name, c.arguments) for c in last.tool_calls] == [
        ("get_weather", '{"city": "Oslo"}')
    ]
    parts = [c for c in seen if isinstance(c, ToolCallDeltaChunk)]
    assert bool(parts) == streamed
    if streamed:
        assert "".join(c.name or "" for c in parts) == "get_weather"


def test_the_template_ends_as_the_check_expects(tokenizer: TokenizerWrapper) -> None:
    template = Path(__file__).parents[1] / "qwen4_chat_template.jinja"
    fast = cast(PreTrainedTokenizerFast, cast(object, tokenizer._tokenizer))
    for thinking, tail in ((False, THINKING_OFF), (True, THINKING_ON)):
        prompt = fast.apply_chat_template(  # pyright: ignore[reportUnknownMemberType]
            [{"role": "user", "content": "Hello!"}],
            chat_template=template.read_text(),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=thinking,
        )
        assert isinstance(prompt, str) and prompt.endswith(tail)
