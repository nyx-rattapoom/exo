from collections.abc import Iterator
from multiprocessing import synchronize
from multiprocessing.context import BaseContext

import pytest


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
