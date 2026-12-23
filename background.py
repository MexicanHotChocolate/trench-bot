"""Background jobs that cannot vanish.

asyncio itself only keeps a weak reference to a running task: a job nobody holds on to can be thrown away halfway through, and when it
fails, its error shows up late or never. ``Jobs`` holds every job until it is done and logs what went wrong right away.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Coroutine
from typing import Any


class Jobs:
    def __init__(self, logger: logging.Logger) -> None:
        self._logger = logger
        self._running: set[asyncio.Task[Any]] = set()

    def __len__(self) -> int:
        return len(self._running)

    def start(self, job: Coroutine[Any, Any, Any]) -> asyncio.Task[Any]:
        task = asyncio.create_task(job)
        self._running.add(task)
        task.add_done_callback(self._done)
        return task

    def _done(self, task: asyncio.Task[Any]) -> None:
        self._running.discard(task)
        if not task.cancelled() and task.exception() is not None:
            self._logger.error("Background job %s failed", getattr(task.get_coro(), "__qualname__", task.get_name()), exc_info=task.exception())
