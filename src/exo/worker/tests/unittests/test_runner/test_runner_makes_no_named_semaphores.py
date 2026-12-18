"""A runner and the node's log sinks make no POSIX named semaphores.

multiprocessing's Lock, Event and Queue are named semaphores, which macOS caps at 10,000 for
the whole machine. One outlives its processes until multiprocessing's resource tracker unlinks
it, and a tracker killed with its node never does: each launch of a node killed that way leaked
about 40 (16 for its log sinks, 23 for a runner's three channels), and after 39 days of
relaunches exo could no longer start (ENOSPC in SemLock) until the machines restarted."""

import sys
from collections.abc import Iterator
from multiprocessing import synchronize
from multiprocessing.context import BaseContext

import pytest
from loguru import logger

from exo.shared.logging import logger_setup
from exo.shared.models.model_cards import ModelId
from exo.shared.types.common import NodeId
from exo.shared.types.events import Event
from exo.shared.types.worker.instances import InstanceId
from exo.shared.types.worker.runners import RunnerId
from exo.utils.channels import channel
from exo.worker.runner.supervisor import RunnerSupervisor
from exo.worker.tests.unittests.conftest import get_bound_mlx_ring_instance


@pytest.fixture
def named_semaphores(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[int]]:
    """Records each named semaphore made in this process: multiprocessing makes every one in
    SemLock."""
    made: list[int] = []
    make = synchronize.SemLock.__init__

    def counting(
        self: synchronize.SemLock,
        kind: int,
        value: int,
        maxvalue: int,
        *,
        ctx: BaseContext | None,
    ) -> None:
        made.append(kind)
        make(self, kind, value, maxvalue, ctx=ctx)

    monkeypatch.setattr(synchronize.SemLock, "__init__", counting)
    yield made


@pytest.mark.anyio
async def test_a_runners_channels_make_no_named_semaphore(
    named_semaphores: list[int],
) -> None:
    event_sender, _ = channel[Event]()
    await RunnerSupervisor.create(
        bound_instance=get_bound_mlx_ring_instance(
            instance_id=InstanceId("instance-semaphores"),
            model_id=ModelId("mlx-community/Llama-3.2-1B-Instruct-4bit"),
            runner_id=RunnerId("runner-semaphores"),
            node_id=NodeId("node-semaphores"),
        ),
        event_sender=event_sender,
    )
    assert named_semaphores == []


def test_the_log_sinks_runners_log_through_make_no_named_semaphore(
    named_semaphores: list[int],
) -> None:
    try:
        for verbosity in (0, 1):
            logger_setup(None, verbosity)
            logger.info("through the queue")
            logger.complete()
    finally:
        logger.remove()
        logger.add(sys.stderr)
    assert named_semaphores == []
