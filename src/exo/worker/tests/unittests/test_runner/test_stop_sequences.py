# pyright: reportAny=false
"""A reply ends before its stop sequence, however the model splits that into tokens, and no part
of it reaches the client. The requests run through both engines, the output parsers and the API's
chat adapters; only the model is a stand-in, which writes the given tokens. (Needs MLX.)"""

import itertools
import json
from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass
from typing import Any, cast, final

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_lm.models.cache import KVCache
from mlx_lm.tokenizer_utils import TokenizerWrapper
from mlx_lm.tool_parsers import qwen3_coder
from tokenizers import Tokenizer, decoders
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

import exo.worker.runner.llm_inference.batch_generator as batch_generator
from exo.api.adapters.chat_completions import (
    collect_chat_response,
    generate_chat_stream,
)
from exo.shared.types.chunks import (
    GenerationChunk,
    TokenChunk,
    ToolCallChunk,
    ToolCallDeltaChunk,
)
from exo.shared.types.common import CommandId, ModelId
from exo.shared.types.events import RunnerEvent
from exo.shared.types.tasks import TaskId, TextGeneration
from exo.shared.types.text_generation import (
    InputMessage,
    InputMessageContent,
    TextGenerationTaskParams,
)
from exo.shared.types.worker.instances import InstanceId
from exo.shared.types.worker.runner_response import CancelledResponse, FinishedResponse
from exo.utils.channels import MpReceiver, MpSender
from exo.worker.engines.mlx.types import Model
from exo.worker.runner.llm_inference.batch_generator import (
    BatchGenerator,
    SequentialGenerator,
)
from exo.worker.runner.llm_inference.tool_parsers import make_mlx_parser

PROMPT = ["p0", "p1", "p2", "p3"]
END_OF_REPLY = "<|end|>"
Engine = type[SequentialGenerator] | type[BatchGenerator]
ENGINES: list[Engine] = [SequentialGenerator, BatchGenerator]
TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "write",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
            },
        },
    }
]
CALL = [
    "<tool_call>",
    "\n<function=write>\n",
    "<parameter=text>\n",
    "one ",
    "E",
    "N",
    "D two",
    "\n</parameter>\n",
    "</function>\n",
    "</tool_call>",
]


@final
class _Writes(nn.Module):
    """After token n comes token n + 1, up to the last one of the vocabulary."""

    def __init__(self, vocabulary: int) -> None:
        super().__init__()
        self.layers = [nn.Identity()]
        self._vocabulary = vocabulary
        self.calls = 0

    def make_cache(self) -> list[KVCache]:
        return [KVCache()]

    def __call__(self, inputs: mx.array, cache: list[KVCache]) -> mx.array:
        self.calls += 1
        entry = mx.zeros((inputs.shape[0], 1, inputs.shape[1], 4))
        cache[0].update_and_fetch(entry, entry)
        following = mx.minimum(inputs + 1, self._vocabulary - 1)
        written = mx.arange(self._vocabulary) == following[..., None]
        return mx.where(written, mx.array(50.0), mx.array(0.0))


@final
class _Cancels:
    """The runner's cancellations: this task's, once the model has been called so often"""

    def __init__(self, model: _Writes, task_id: TaskId, after: int | None) -> None:
        self._model, self._task_id, self._after = model, task_id, after
        self.asked = 0

    def collect(self) -> list[TaskId]:
        self.asked += 1
        if self._after is None or self._model.calls < self._after:
            return []
        self._after = None
        return [self._task_id]


@final
class _Events:
    def send(self, event: RunnerEvent) -> None:
        del event


@dataclass(frozen=True)
class _Reply:
    steps: list[list[GenerationChunk]]
    asked_for_cancellations: int

    @property
    def chunks(self) -> list[GenerationChunk]:
        return [chunk for step in self.steps for chunk in step]

    @property
    def tokens(self) -> list[TokenChunk]:
        return [chunk for chunk in self.chunks if isinstance(chunk, TokenChunk)]

    @property
    def text(self) -> str:
        return "".join(chunk.text for chunk in self.tokens)


def _tokenizer(pieces: Sequence[str]) -> TokenizerWrapper:
    words = [*PROMPT, *pieces, END_OF_REPLY]
    assert len(set(words)) == len(words)
    model = Tokenizer(
        WordLevel({word: i for i, word in enumerate(words)}, unk_token=END_OF_REPLY)
    )
    model.pre_tokenizer = WhitespaceSplit()
    model.decoder = decoders.Fuse()
    return TokenizerWrapper(
        PreTrainedTokenizerFast(
            tokenizer_object=model, clean_up_tokenization_spaces=False
        ),
        eos_token_ids=[len(words) - 1],
    )


@pytest.fixture(autouse=True)
def _prompt(  # pyright: ignore[reportUnusedFunction]
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def template(*_: object) -> str:
        return " ".join(PROMPT)

    monkeypatch.setattr(batch_generator, "apply_chat_template", template)


def _ask(
    engine_type: Engine,
    pieces: Sequence[str],
    stop: str | list[str] | None,
    *,
    cancel_after: int | None = None,
    **params: Any,
) -> _Reply:
    model = _Writes(len(PROMPT) + len(pieces) + 1)
    task = TextGeneration(
        instance_id=InstanceId("instance"),
        command_id=CommandId(),
        task_params=TextGenerationTaskParams(
            model=ModelId("test-model"),
            input=[InputMessage(role="user", content=InputMessageContent("go"))],
            temperature=0.0,
            stop=stop,
            **params,
        ),
    )
    cancels = _Cancels(model, task.task_id, cancel_after)
    engine = engine_type(
        model=cast(Model, cast(object, model)),
        tokenizer=_tokenizer(pieces),
        group=None,
        kv_prefix_cache=None,
        tool_parser=make_mlx_parser(
            qwen3_coder.tool_call_start,
            qwen3_coder.tool_call_end,
            qwen3_coder.parse_tool_call,
        ),
        model_id=ModelId("test-model"),
        device_rank=0,
        cancel_receiver=cast(MpReceiver[TaskId], cast(object, cancels)),
        event_sender=cast(MpSender[RunnerEvent], cast(object, _Events())),
        check_for_cancel_every=1,
    )
    engine.submit(task)
    steps: list[list[GenerationChunk]] = []
    for _ in range(100):
        results = [result for _, result in engine.step()]
        steps.append([r for r in results if isinstance(r, GenerationChunk)])
        if any(isinstance(r, FinishedResponse | CancelledResponse) for r in results):
            return _Reply(steps, cancels.asked)
    raise AssertionError("the reply never ended")


async def _chunks(reply: _Reply) -> AsyncGenerator[Any, None]:
    for chunk in reply.chunks:
        yield chunk


async def _client_texts(reply: _Reply) -> tuple[str, str]:
    """What a client reads of a streamed answer and of one in one piece"""
    streamed = ""
    async for event in generate_chat_stream(CommandId(), _chunks(reply)):
        if event.startswith("data: {"):
            for choice in json.loads(event.removeprefix("data: "))["choices"]:
                streamed += choice["delta"].get("content") or ""
    (whole,) = [
        json.loads(answer)
        async for answer in collect_chat_response(CommandId(), _chunks(reply))
    ]
    return streamed, whole["choices"][0]["message"]["content"]


def _splits(text: str) -> list[list[str]]:
    splits: list[list[str]] = []
    for cuts in itertools.product([False, True], repeat=len(text) - 1):
        places = [0, *(i + 1 for i, cut in enumerate(cuts) if cut), len(text)]
        splits.append([text[a:b] for a, b in itertools.pairwise(places)])
    return splits


def _tokens_until(pieces: list[str], end: int) -> int:
    """How many tokens the model wrote when the first `end` characters were there"""
    lengths = itertools.accumulate(len(piece) for piece in pieces)
    return next(n for n, length in enumerate(lengths, start=1) if length >= end)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    ("answer", "stop"),
    [("abc", "END"), ("กข", "จบแล้ว"), ("a", "👩‍🚀🛑")],
    ids=["latin", "thai", "emoji"],
)
async def test_no_split_of_the_stop_sequence_leaks(
    engine: Engine, answer: str, stop: str
) -> None:
    for pieces in _splits(answer[-1] + stop + "t"):
        pieces = [answer[:-1] + pieces[0], *pieces[1:], "unread"]
        reply = _ask(engine, pieces, stop)

        assert await _client_texts(reply) == (answer, answer), pieces
        assert [c.finish_reason for c in reply.tokens if c.finish_reason] == ["stop"]
        assert reply.tokens[-1].finish_reason == "stop"
        written = _tokens_until(pieces, len(answer + stop))
        assert len(reply.tokens) == written
        usage, stats = reply.tokens[-1].usage, reply.tokens[-1].stats
        assert usage is not None and usage.completion_tokens == written
        assert stats is not None and stats.generation_tokens == written


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    ("pieces", "stop", "answer"),
    [
        (["a", "xSTOPyENDz"], ["END", "STOP"], "ax"),
        (["a", "xS", "TyE", "ND", "z"], ["STOP", "END"], "axSTy"),
        (["E", "NEN", "D", "z"], ["END"], "EN"),
        (["aE", "N", "DS", "z"], ["ENDSTOP", "ND"], "aE"),
    ],
    ids=["both in one token", "one starts first", "starts again", "one in the other"],
)
async def test_it_is_cut_at_the_first_complete_sequence(
    engine: Engine, pieces: list[str], stop: list[str], answer: str
) -> None:
    assert await _client_texts(_ask(engine, pieces, stop)) == (answer, answer)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    ("pieces", "limit"),
    [
        (["ab", "cE", "N", "X", "d"], None),
        (["ab", "cE", "N"], None),
        (["ab", "cE", "N", "D", "d"], 3),
        (["ลา", "ก่อนE", "🙂", "N"], None),
    ],
    ids=["false start", "ends in it", "length limit in it", "thai and emoji"],
)
def test_a_reply_without_the_whole_sequence_is_unchanged(
    engine: Engine, pieces: list[str], limit: int | None
) -> None:
    params: dict[str, Any] = {
        "max_output_tokens": limit,
        "logprobs": True,
        "top_logprobs": 2,
    }
    plain = _ask(engine, pieces, None, **params)
    held = _ask(engine, pieces, ["END"], **params)

    def without_times(reply: _Reply) -> list[TokenChunk]:
        return [chunk.model_copy(update={"stats": None}) for chunk in reply.tokens]

    assert held.text == "".join(pieces[:limit])
    assert without_times(held) == without_times(plain)
    assert held.asked_for_cancellations == plain.asked_for_cancellations
    assert held.tokens[-1].finish_reason == ("length" if limit else "stop")


@pytest.mark.parametrize("engine", ENGINES)
def test_only_what_may_become_the_stop_sequence_waits(engine: Engine) -> None:
    pieces = ["ab", "c", "E", "X", "d"]

    def texts(stop: str | None) -> list[str]:
        steps = _ask(engine, pieces, stop).steps
        texts = ["".join(c.text for c in s if isinstance(c, TokenChunk)) for s in steps]
        return [text for text in texts if text]

    assert texts(None) == pieces
    assert texts("Z") == pieces
    assert texts("END")[:2] == ["ab", "c"]
    assert "".join(texts("END")) == "".join(pieces)


@pytest.mark.parametrize("engine", ENGINES)
def test_thinking_and_log_probabilities_keep_their_tokens(engine: Engine) -> None:
    pieces = ["<think>", "hm E", "N", "X", "</think>", "abc", "E", "ND", "z"]
    plain = _ask(engine, pieces, None, logprobs=True, top_logprobs=2)
    reply = _ask(engine, pieces, "END", logprobs=True, top_logprobs=2)

    assert "".join(c.text for c in reply.tokens if c.is_thinking) == "hm ENX"
    assert "".join(c.text for c in reply.tokens if not c.is_thinking) == "abc"
    usage = reply.tokens[-1].usage
    assert usage is not None
    assert usage.completion_tokens == 8
    assert usage.completion_tokens_details.reasoning_tokens == 3
    assert [(c.token_id, c.logprob, c.top_logprobs) for c in reply.tokens] == [
        (c.token_id, c.logprob, c.top_logprobs)
        for c in plain.tokens[: len(reply.tokens)]
    ]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("stop", [None, "ENDLESS", "</function>\n</tool_call>!"])
def test_a_tool_call_stays_whole(engine: Engine, stop: str | None) -> None:
    reply = _ask(engine, CALL, stop, tools=TOOLS, stream_tool_calls=True)

    (call,) = [chunk for chunk in reply.chunks if isinstance(chunk, ToolCallChunk)]
    assert json.loads(call.tool_calls[0].arguments) == {"text": "one END two"}
    assert call.finish_reason == "tool_calls"
    assert reply.text == ""


@pytest.mark.parametrize("engine", ENGINES)
def test_a_stop_sequence_in_tool_arguments_does_not_leak(engine: Engine) -> None:
    reply = _ask(engine, CALL, "END", tools=TOOLS, stream_tool_calls=True)

    deltas = [c for c in reply.chunks if isinstance(c, ToolCallDeltaChunk)]
    assert "".join(c.arguments for c in deltas).startswith('{"text": "one')
    assert "E" not in "".join(c.arguments for c in deltas)
    assert "E" not in reply.text
    assert [c.finish_reason for c in reply.tokens if c.finish_reason] == ["stop"]


@pytest.mark.parametrize("engine", ENGINES)
def test_a_request_is_cancelled_while_text_is_held(engine: Engine) -> None:
    pieces = ["ab", *"STOPHERNW", "z"]
    reply = _ask(engine, pieces, "STOPHERNW!", cancel_after=8)

    assert reply.text == "ab"
    assert all(chunk.finish_reason is None for chunk in reply.tokens)
