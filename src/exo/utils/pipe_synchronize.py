"""Locks, semaphores and events shared between processes that hold no POSIX named semaphores.

multiprocessing builds its Lock, Semaphore, Event and Queue on named POSIX semaphores, and a
named semaphore outlives the processes that use it until something unlinks it. multiprocessing's
resource tracker does that once they are gone, but a tracker that dies with them (a process
group killed with SIGKILL, a crash) leaves them until the machine restarts, and macOS allows
10,000 in all. A node created about 40 at each launch (16 for its log sinks, 23 for a runner's
channels), and after 39 days of relaunches exo could no longer start: ENOSPC in SemLock.

These keep their state in a pipe instead. A pipe goes with the last process that holds it,
however that process ends.
"""

import math
import multiprocessing as mp
import os
import select
import time
from multiprocessing import queues, synchronize
from multiprocessing.context import BaseContext
from types import TracebackType
from typing import Any, cast, final, override

# The most tokens a PipeSemaphore holds: they must all fit in its pipe's buffer (16 KiB at
# least on macOS, 64 KiB on Linux), or releasing one would block
PIPE_SEMAPHORE_MAX = 4096
_TOKEN = b"\0"
_DRAIN_SIZE = 4096


def _wait_readable(fd: int, timeout: float | None) -> bool:
    """Whether `fd` has something to read (or is at its end) within `timeout` seconds (None:
    without limit). poll, as select can't take descriptors numbered above 1023."""
    poller = select.poll()
    poller.register(fd, select.POLLIN)
    wait_ms = None if timeout is None else max(0, math.ceil(timeout * 1000))
    return bool(poller.poll(wait_ms))


@final
class PipeSemaphore:
    """A semaphore across processes, held as tokens in a pipe: acquire reads one and release
    writes one back. Reading a byte from a pipe is atomic, so a token goes to one acquirer,
    whichever process it is in. Like multiprocessing's, a process that dies holding a token
    takes it with it."""

    def __init__(self, value: int = 1) -> None:
        if not 0 <= value <= PIPE_SEMAPHORE_MAX:
            raise ValueError(
                f"a pipe semaphore holds from 0 to {PIPE_SEMAPHORE_MAX} tokens, not {value}"
            )
        self._reader, self._writer = mp.Pipe(duplex=False)
        # Every process shares this flag (it belongs to the pipe, not the descriptor): an
        # acquirer woken for a token another took first finds none rather than blocking
        os.set_blocking(self._reader.fileno(), False)
        if value:
            os.write(self._writer.fileno(), _TOKEN * value)

    def acquire(self, block: bool = True, timeout: float | None = None) -> bool:
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            try:
                if os.read(self._reader.fileno(), 1):
                    return True
            except BlockingIOError:
                pass
            if not block:
                return False
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                return False
            _wait_readable(self._reader.fileno(), remaining)

    def release(self) -> None:
        os.write(self._writer.fileno(), _TOKEN)

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.release()


@final
class _NoLimit:
    """The semaphore of an unbounded queue: it never runs out"""

    def acquire(self, block: bool = True, timeout: float | None = None) -> bool:
        return True

    def release(self) -> None:
        pass


@final
class PipeEvent:
    """An event across processes: set while its pipe holds a byte."""

    def __init__(self) -> None:
        self._reader, self._writer = mp.Pipe(duplex=False)
        os.set_blocking(self._reader.fileno(), False)

    def is_set(self) -> bool:
        return _wait_readable(self._reader.fileno(), 0)

    def set(self) -> None:
        # Two processes setting it at once may both write: still set, and clear reads all
        if not self.is_set():
            os.write(self._writer.fileno(), _TOKEN)

    def clear(self) -> None:
        while True:
            try:
                if not os.read(self._reader.fileno(), _DRAIN_SIZE):
                    return
            except BlockingIOError:
                return

    def wait(self, timeout: float | None = None) -> bool:
        return _wait_readable(self._reader.fileno(), timeout)


@final
class PipeContext(BaseContext):
    """A multiprocessing context whose Lock, BoundedSemaphore and Event hold no named
    semaphores, nor so the Queue and SimpleQueue built on them. Its other members are
    multiprocessing's own. For a library that takes a context (loguru), or a queue built
    with it as `queues.Queue(maxsize, ctx=pipe_context)`.

    Callers use what multiprocessing's types have in common with these (acquire, release, set,
    is_set, wait, clear), not their SemLock internals: Queue.qsize and Queue.full don't work.
    The stubs type BaseContext's members as multiprocessing's own classes, hence the casts."""

    @override
    def Lock(self) -> synchronize.Lock:  # noqa: N802 - multiprocessing's name
        return cast(synchronize.Lock, PipeSemaphore(1))  # pyright: ignore[reportInvalidCast]

    @override
    def BoundedSemaphore(self, value: int = 1) -> synchronize.BoundedSemaphore:  # noqa: N802
        # An unbounded multiprocessing Queue asks for SEM_VALUE_MAX (32767 on macOS), more
        # tokens than a pipe holds and a count it never needs, so a count above what a pipe
        # holds is no limit (Queue below rejects a bounded size that large)
        semaphore = PipeSemaphore(value) if value <= PIPE_SEMAPHORE_MAX else _NoLimit()
        return cast(synchronize.BoundedSemaphore, semaphore)  # pyright: ignore[reportInvalidCast]

    @override
    def Event(self) -> synchronize.Event:  # noqa: N802
        return cast(synchronize.Event, PipeEvent())  # pyright: ignore[reportInvalidCast]

    @override
    def Queue(self, maxsize: int = 0) -> queues.Queue[Any]:  # noqa: N802
        if maxsize > PIPE_SEMAPHORE_MAX:
            raise ValueError(
                f"a bounded pipe queue holds at most {PIPE_SEMAPHORE_MAX} items, not {maxsize}"
            )
        return queues.Queue(maxsize, ctx=self)

    @override
    def SimpleQueue(self) -> queues.SimpleQueue[Any]:  # noqa: N802
        return queues.SimpleQueue(ctx=self)


pipe_context = PipeContext()
