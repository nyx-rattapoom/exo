import ctypes
import multiprocessing as mp
import time
from collections.abc import Iterator
from multiprocessing import synchronize
from multiprocessing.context import BaseContext

import pytest
from anyio import WouldBlock

from exo.utils.channels import MpReceiver, MpSender, mp_channel
from exo.utils.pipe_synchronize import (
    PIPE_SEMAPHORE_MAX,
    PipeEvent,
    PipeSemaphore,
    pipe_context,
)


@pytest.fixture
def named_semaphores(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[int]]:
    """Records each POSIX named semaphore made in this process (by its kind): every
    multiprocessing Lock, Semaphore, Event, Condition and Queue makes them in SemLock."""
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


def test_the_count_sees_multiprocessings_own_semaphores(named_semaphores: list[int]):
    mp.Lock()
    mp.Queue()
    assert len(named_semaphores) >= 4


@pytest.mark.parametrize(
    ("max_buffer_size", "send_immediately"),
    [(float("inf"), False), (8, False), (float("inf"), True)],
)
def test_an_mp_channel_makes_no_named_semaphore(
    named_semaphores: list[int], max_buffer_size: float, send_immediately: bool
):
    send, recv = mp_channel[int](max_buffer_size, send_immediately=send_immediately)
    send.send(1)
    assert recv.receive() == 1
    send.close()
    send.join()
    recv.close()
    assert named_semaphores == []


def test_the_pipe_context_makes_no_named_semaphore(named_semaphores: list[int]):
    pipe_context.Lock()
    pipe_context.Event()
    pipe_context.BoundedSemaphore(3)
    pipe_context.SimpleQueue()
    pipe_context.Queue()
    pipe_context.Queue(3)
    assert named_semaphores == []


def test_a_bounded_channel_holds_back_a_send_once_full():
    send, recv = mp_channel[int](2)
    send.send_nowait(1)
    send.send_nowait(2)
    # The queue's feeder thread writes items out later; the count is taken at once
    with pytest.raises(WouldBlock):
        send.send_nowait(3)
    assert recv.receive() == 1
    send.send_nowait(3)
    assert [recv.receive(), recv.receive()] == [2, 3]
    send.close()
    recv.close()


def test_a_channel_too_large_for_a_pipe_semaphore_is_refused():
    with pytest.raises(ValueError):
        mp_channel[int](PIPE_SEMAPHORE_MAX + 1)


def test_a_semaphore_counts_its_tokens():
    semaphore = PipeSemaphore(2)
    assert semaphore.acquire(block=False)
    assert semaphore.acquire(block=False)
    assert not semaphore.acquire(block=False)
    started = time.monotonic()
    assert not semaphore.acquire(timeout=0.1)
    assert time.monotonic() - started >= 0.09
    semaphore.release()
    assert semaphore.acquire(timeout=0.1)


def _add_under_lock(
    lock: PipeSemaphore, total: ctypes.c_int, times: int, start: PipeEvent
) -> None:
    start.wait()
    for _ in range(times):
        with lock:
            # A read, a pause and a write: an increment that only a lock keeps whole
            value = total.value
            time.sleep(0)
            total.value = value + 1


def test_a_lock_excludes_other_processes():
    lock = PipeSemaphore(1)
    start = PipeEvent()
    total = mp.RawValue(ctypes.c_int, 0)
    workers = [
        mp.Process(target=_add_under_lock, args=(lock, total, 200, start))
        for _ in range(3)
    ]
    for worker in workers:
        worker.start()
    start.set()
    for worker in workers:
        worker.join(60)
    assert [worker.exitcode for worker in workers] == [0, 0, 0]
    assert total.value == 600


def _set_then_wait(ours: PipeEvent, theirs: PipeEvent) -> None:
    ours.set()
    if not theirs.wait(10):
        raise SystemExit(1)


def test_an_event_is_seen_across_processes():
    ours, theirs = PipeEvent(), PipeEvent()
    other = mp.Process(target=_set_then_wait, args=(theirs, ours))
    other.start()
    assert theirs.wait(10)
    assert not ours.is_set()
    ours.set()
    other.join(10)
    assert other.exitcode == 0
    ours.clear()
    assert not ours.is_set()
    assert theirs.is_set()


def _echo(recv: MpReceiver[int], send: MpSender[int], count: int) -> None:
    for _ in range(count):
        send.send(recv.receive())


@pytest.mark.parametrize("send_immediately", [False, True])
def test_a_channel_keeps_order_across_processes(send_immediately: bool):
    to_echo, echo_recv = mp_channel[int]()
    echo_send, echoed = mp_channel[int](send_immediately=send_immediately)
    echo = mp.Process(target=_echo, args=(echo_recv, echo_send, 1000))
    echo.start()
    for item in range(1000):
        to_echo.send(item)
    assert [echoed.receive() for _ in range(1000)] == list(range(1000))
    echo.join(10)
    assert echo.exitcode == 0
    to_echo.close()
    echoed.close()
