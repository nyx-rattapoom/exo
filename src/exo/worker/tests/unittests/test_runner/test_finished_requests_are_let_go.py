"""Both engines end a request exactly once, never start one that every Mac agreed to cancel,
and keep nothing of it afterwards. Two engines run in step here as two Macs do: a Mac that
decides differently makes another exchange than its peer, which fails. (Needs MLX.)"""

import gc
import weakref
from collections import Counter
from collections.abc import Callable, Generator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Barrier, BrokenBarrierError
from typing import Literal, cast, final

import pytest
from jinja2 import TemplateError

import exo.worker.runner.llm_inference.batch_generator as batch_generator
from exo.shared.models.model_cards import ModelId
from exo.shared.types.chunks import TokenChunk
from exo.shared.types.common import CommandId
from exo.shared.types.events import RunnerEvent
from exo.shared.types.tasks import CANCEL_ALL_TASKS, TaskId, TextGeneration
from exo.shared.types.text_generation import (
    InputMessage,
    InputMessageContent,
    TextGenerationTaskParams,
)
from exo.shared.types.worker.instances import InstanceId
from exo.shared.types.worker.runner_response import (
    CancelledResponse,
    FinishedResponse,
    GenerationResponse,
)
from exo.utils.channels import MpReceiver, MpSender
from exo.worker.engines.mlx.generator.generate import PrefillCancelled
from exo.worker.runner.context_length import ContextLengthExceededError
from exo.worker.runner.llm_inference.batch_generator import (
    BatchGenerator,
    SequentialGenerator,
)

MODEL = ModelId("test-model")
MACS = 2

type EngineKind = Literal["sequential", "batch"]
type End = Literal["finished", "cancelled"]
both_engines = pytest.mark.parametrize("kind", ["sequential", "batch"])


@final
class _Link:
    """What the Macs exchange. Each must make the same exchanges in the same order."""

    def __init__(self) -> None:
        self.barrier = Barrier(MACS, timeout=5)
        self.said: list[tuple[str, list[object]]] = [("", [])] * MACS

    def exchange(self, mac: int, what: str, mine: list[object]) -> list[list[object]]:
        self.said[mac] = (what, mine)
        self.barrier.wait()
        said = list(self.said)
        self.barrier.wait()
        assert {name for name, _ in said} == {what}, "the Macs went different ways"
        return [value for _, value in said]


@dataclass
class _Mac:
    """Stands in for the engine's group, its cancel receiver and its event sender"""

    number: int
    link: _Link
    # What the supervisor cancels, by how many times the engine has looked before
    cancels: Mapping[int, Sequence[TaskId]]
    looked: int = 0
    rendered: list[str] = field(default_factory=list)

    def collect(self) -> list[TaskId]:
        self.looked += 1
        return list(self.cancels.get(self.looked - 1, ()))

    def send(self, event: RunnerEvent) -> None:
        pass


def _any(mine: bool, mac: _Mac) -> bool:
    return any(said[0] for said in mac.link.exchange(mac.number, "any", [mine]))


def _gather_tasks(
    tasks: list[TextGeneration], mac: _Mac
) -> tuple[list[TextGeneration], list[TextGeneration]]:
    ids = [task.task_id for task in tasks]
    said = mac.link.exchange(mac.number, "tasks", list(ids))
    agreed = set(ids).intersection(*said)
    by_id = {task.task_id: task for task in tasks}
    return (
        [by_id[task_id] for task_id in sorted(agreed)],
        [task for task in tasks if task.task_id not in agreed],
    )


def _render(mac: _Mac, params: TextGenerationTaskParams, model_type: object) -> str:
    del model_type
    prompt = str(params.input[0].content)
    mac.rendered.append(prompt)
    if prompt.startswith("bad"):
        raise TemplateError("Conversation roles must alternate user/assistant")
    return prompt


def _tokens(prompt: str) -> Generator[GenerationResponse]:
    """A prompt is a name and how many tokens its reply has"""
    name, length = prompt.split()
    if name == "long":
        raise ContextLengthExceededError("the prompt is too long")
    for index in range(int(length)):
        yield GenerationResponse(
            text=f"{name}{index} ",
            token=index,
            finish_reason="stop" if index == int(length) - 1 else None,
            usage=None,
        )


def _generate(
    *,
    prompt: str,
    distributed_prompt_progress_callback: Callable[[], None],
    on_generation_token: Callable[[], None],
    **_: object,
) -> Generator[GenerationResponse]:
    distributed_prompt_progress_callback()
    for response in _tokens(prompt):
        on_generation_token()
        yield response


class _FakeBatch:
    """ExoBatchGenerator without a model: every request writes one token a step"""

    def __init__(self, **_: object) -> None:
        self.running: dict[
            int, tuple[Generator[GenerationResponse], Callable[[], None]]
        ] = {}
        self.submitted = 0

    @property
    def has_work(self) -> bool:
        return bool(self.running)

    def submit(
        self,
        *,
        prompt: str,
        distributed_prompt_progress_callback: Callable[[], None],
        on_generation_token: Callable[[], None],
        **_: object,
    ) -> int:
        if prompt.startswith("long"):
            raise ContextLengthExceededError("the prompt is too long")
        distributed_prompt_progress_callback()
        self.submitted += 1
        self.running[self.submitted] = (_tokens(prompt), on_generation_token)
        return self.submitted

    def step(self) -> list[tuple[int, GenerationResponse]]:
        results: list[tuple[int, GenerationResponse]] = []
        for uid, (tokens, on_generation_token) in list(self.running.items()):
            response = next(tokens)
            on_generation_token()
            results.append((uid, response))
            if response.finish_reason is not None:
                del self.running[uid]
        return results

    def cancel(self, uids: list[int]) -> None:
        for uid in uids:
            self.running.pop(uid, None)


@pytest.fixture(autouse=True)
def fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_model_type(_model: object) -> None:
        return None

    monkeypatch.setattr(batch_generator, "mx_any", _any)
    monkeypatch.setattr(batch_generator, "mx_all_gather_tasks", _gather_tasks)
    monkeypatch.setattr(batch_generator, "apply_chat_template", _render)
    monkeypatch.setattr(batch_generator, "model_type_of", no_model_type)
    monkeypatch.setattr(batch_generator, "mlx_generate", _generate)
    monkeypatch.setattr(batch_generator, "ExoBatchGenerator", _FakeBatch)
    monkeypatch.setattr(batch_generator, "EXO_MAX_CONCURRENT_REQUESTS", 1)


def _request(prompt: str, number: int) -> TextGeneration:
    """Requests that arrive together are queued in the order of their ids"""
    return TextGeneration(
        task_id=TaskId(f"{number:036d}"),
        instance_id=InstanceId("instance"),
        command_id=CommandId(),
        task_params=TextGenerationTaskParams(
            model=MODEL,
            input=[InputMessage(role="user", content=InputMessageContent(prompt))],
            bench=True,
        ),
    )


def _engine(kind: EngineKind, mac: _Mac) -> SequentialGenerator | BatchGenerator:
    engine = SequentialGenerator if kind == "sequential" else BatchGenerator
    return engine(
        model=cast(batch_generator.Model, cast(object, None)),
        tokenizer=cast(batch_generator.TokenizerWrapper, cast(object, mac)),
        group=cast(batch_generator.mx.distributed.Group, cast(object, mac)),
        kv_prefix_cache=None,
        tool_parser=None,
        model_id=MODEL,
        device_rank=mac.number,
        cancel_receiver=cast(MpReceiver[TaskId], cast(object, mac)),
        event_sender=cast(MpSender[RunnerEvent], cast(object, mac)),
        check_for_cancel_every=1,
    )


@dataclass
class _Outcome:
    ends: list[tuple[TaskId, End]]
    text: dict[TaskId, str]
    rendered: list[str]
    # Of the requests the engine was given, those still in memory
    kept: int


def _run_mac(
    kind: EngineKind, mac: _Mac, arrivals: Mapping[int, Sequence[tuple[str, int]]]
) -> _Outcome:
    """What the runner does: it steps the engine until every request it was given has ended"""
    engine = _engine(kind, mac)
    waiting = dict(arrivals)
    open_requests: set[TaskId] = set()
    given: list[weakref.ref[TextGeneration]] = []
    outcome = _Outcome([], {}, mac.rendered, 0)
    step = 0
    try:
        while waiting or open_requests:
            if not open_requests:
                step = max(step, min(waiting))
            for prompt, number in waiting.pop(step, ()):
                request = _request(prompt, number)
                engine.submit(request)
                open_requests.add(request.task_id)
                given.append(weakref.ref(request))
                del request
            for task_id, result in engine.step():
                match result:
                    case FinishedResponse():
                        outcome.ends.append((task_id, "finished"))
                        open_requests.discard(task_id)
                    case CancelledResponse():
                        outcome.ends.append((task_id, "cancelled"))
                        open_requests.discard(task_id)
                    case TokenChunk():
                        outcome.text[task_id] = (
                            outcome.text.get(task_id, "") + result.text
                        )
                    case _:
                        raise AssertionError(f"unexpected {result}")
            step += 1
            assert step < 5000, f"{len(open_requests)} requests never ended"
    except BaseException:
        mac.link.barrier.abort()
        raise
    gc.collect()
    outcome.kept = sum(request() is not None for request in given)
    return outcome


def _run(
    kind: EngineKind,
    arrivals: Sequence[Mapping[int, Sequence[tuple[str, int]]]],
    cancels: Sequence[Mapping[int, Sequence[TaskId]]] = ({}, {}),
) -> _Outcome:
    """Both Macs with their own arrivals (by step) and cancellations (by check). They must
    end the same requests in the same way and order."""
    link = _Link()
    with ThreadPoolExecutor(MACS) as pool:
        running = [
            pool.submit(_run_mac, kind, _Mac(mac, link, cancels[mac]), arrivals[mac])
            for mac in range(MACS)
        ]
    failures = [error for run in running if (error := run.exception()) is not None]
    for error in failures:
        if not isinstance(error, BrokenBarrierError):
            raise error
    assert not failures, "the Macs waited for each other"
    first, second = (run.result() for run in running)
    assert first.ends == second.ends
    assert first.rendered == second.rendered
    assert not second.text
    first.kept += second.kept
    return first


def _id(number: int) -> TaskId:
    return TaskId(f"{number:036d}")


def _everywhere[T](value: T) -> tuple[T, T]:
    return value, value


A, B, C, D = 1, 2, 3, 4


@both_engines
def test_a_thousand_requests_leave_nothing_behind(kind: EngineKind) -> None:
    names = ("fine", "bad", "long")
    requests = [(f"{names[number % 3]} 2", number) for number in range(1000)]
    outcome = _run(kind, _everywhere({0: requests}))
    assert outcome.ends == [(_id(number), "finished") for number in range(1000)]
    assert outcome.kept == 0


@both_engines
@pytest.mark.parametrize("second", [2, 99], ids=["both Macs", "one Mac"])
def test_a_cancellation_leaves_nothing_behind(kind: EngineKind, second: int) -> None:
    outcome = _run(
        kind,
        _everywhere({0: [("A 9", A), ("B 9", B)]}),
        ({2: [_id(A), _id(B)]}, {second: [_id(A), _id(B)]}),
    )
    assert outcome.kept == 0


@both_engines
@pytest.mark.parametrize("late", [0, 3], ids=["same check", "second Mac later"])
def test_a_waiting_request_that_is_cancelled_never_starts(
    kind: EngineKind, late: int
) -> None:
    alone = _run(kind, _everywhere({0: [("C 4", C)]}))
    outcome = _run(
        kind,
        _everywhere({0: [("A 50", A), ("B 50", B), ("C 4", C)]}),
        ({2: [_id(B)], 10: [_id(A)]}, {2 + late: [_id(B)], 10 + late: [_id(A)]}),
    )
    assert outcome.rendered == ["A 50", "C 4"]
    assert outcome.ends == [
        (_id(B), "cancelled"),
        (_id(A), "cancelled"),
        (_id(C), "finished"),
    ]
    assert outcome.text[_id(C)] == alone.text[_id(C)]


@both_engines
def test_a_waiting_request_cancelled_while_a_prompt_is_read_never_starts(
    kind: EngineKind,
) -> None:
    outcome = _run(
        kind,
        _everywhere({0: [("A 3", A), ("B 3", B), ("C 3", C)]}),
        _everywhere({0: [_id(A), _id(B)]}),
    )
    assert outcome.rendered == ["A 3", "C 3"]
    assert Counter(outcome.ends) == Counter(
        [(_id(A), "cancelled"), (_id(B), "cancelled"), (_id(C), "finished")]
    )


@both_engines
@pytest.mark.parametrize("check", range(8))
def test_a_request_cancelled_at_any_moment_ends_once(
    kind: EngineKind, check: int
) -> None:
    """Also at its last token, after its end, and by one Mac only"""
    requests = [("A 3", A), ("B 3", B)]
    cancel = {check: [_id(A)]}
    never: dict[int, list[TaskId]] = {}
    for cancels in ((cancel, cancel), (cancel, never)):
        outcome = _run(kind, _everywhere({0: requests}), cancels)
        assert Counter(task_id for task_id, _ in outcome.ends) == {_id(A): 1, _id(B): 1}
        assert outcome.ends[-1] == (_id(B), "finished")


@both_engines
@pytest.mark.parametrize("check", [0, 4], ids=["while read", "while written"])
def test_cancel_all_ends_every_request_once_and_a_new_one_runs(
    kind: EngineKind, check: int
) -> None:
    outcome = _run(
        kind,
        _everywhere({0: [("A 50", A), ("B 50", B)], 1: [("C 50", C)], 8: [("D 3", D)]}),
        ({check: [CANCEL_ALL_TASKS]}, {}),
    )
    if check == 0:
        # C came after it
        assert Counter(outcome.ends[:2]) == Counter(
            [(_id(A), "cancelled"), (_id(B), "cancelled")]
        )
        assert outcome.ends[2:] == [(_id(C), "finished"), (_id(D), "finished")]
    else:
        assert Counter(outcome.ends) == Counter(
            [(_id(number), "cancelled") for number in (A, B, C)]
            + [(_id(D), "finished")]
        )
    assert outcome.text[_id(D)] == "D0 D1 D2 "


@both_engines
def test_a_request_only_one_mac_knows_at_cancel_all_is_decided_the_same(
    kind: EngineKind,
) -> None:
    outcome = _run(
        kind,
        ({0: [("A 50", A)], 1: [("D 3", D)]}, {0: [("A 50", A)], 6: [("D 3", D)]}),
        _everywhere({4: [CANCEL_ALL_TASKS]}),
    )
    assert outcome.ends == [(_id(A), "cancelled"), (_id(D), "finished")]


def test_a_cancel_unwinds_the_request_that_is_written() -> None:
    """The prefix cache takes its entry back as the request's generator ends"""
    ended: list[type[BaseException] | None] = []

    def watched(**arguments: object) -> Generator[GenerationResponse]:
        try:
            yield from _generate(**arguments)  # pyright: ignore[reportArgumentType]
        except PrefillCancelled:
            ended.append(PrefillCancelled)
            raise

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(batch_generator, "mlx_generate", watched)
        _run(
            "sequential",
            _everywhere({0: [("A 50", A)]}),
            _everywhere({3: [_id(A)]}),
        )
    assert ended == [PrefillCancelled] * MACS
