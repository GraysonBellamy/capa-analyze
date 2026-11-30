"""Run long jobs in a worker process.

A job runs in its own process, so a crash in native code cannot take down the
window that started it. The runner reports progress, the result, a failure or
a cancel through an observer. The GUI turns those calls into Qt signals; the
command line prints them.

Observer methods are called from a monitor thread, not the caller's thread.

This module imports only the standard library at the top: a worker process
imports it before anything else, and sets the BLAS and Polars thread counts to
1 before numpy or polars load.
"""

from __future__ import annotations

import multiprocessing
import os
import queue
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from multiprocessing.process import BaseProcess
from typing import Any, Protocol

CANCEL_GRACE_S = 10.0
"""How long a cancelled job may take to stop before its process is ended."""

_THREAD_LIMITS = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",  # Accelerate, numpy's and scipy's BLAS on macOS
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "POLARS_MAX_THREADS": "1",
}


UNEXPECTED = "The job failed: "
"""How a failure message starts when the error was not one the package raises on purpose."""


class JobState(StrEnum):
    """Where a job is."""

    RUNNING = "running"
    FINISHED = "finished"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobObserver(Protocol):
    """Receives what a job reports. Called from a monitor thread."""

    def job_progress(self, done: int, total: int, message: str) -> None:
        """Progress: ``done`` of ``total`` units, and what is being done."""
        ...

    def job_finished(self, result: dict[str, Any]) -> None:
        """The job succeeded."""
        ...

    def job_failed(self, message: str, detail: str) -> None:
        """The job failed. ``message`` is for people; ``detail`` is the traceback."""
        ...

    def job_cancelled(self) -> None:
        """The job stopped because it was cancelled."""
        ...


@dataclass(frozen=True)
class JobSpec:
    """A job to run.

    Attributes:
        task: Name in :data:`capa_analyze.app.tasks.TASKS`.
        params: Plain parameters for the task.
        title: What the job is, for people.
    """

    task: str
    params: dict[str, Any] = field(default_factory=dict)
    title: str = ""


def _worker_main(task: str, params: dict[str, Any], out: Any, cancel: Any) -> None:
    """Entry point of a worker process."""
    os.environ.update(_THREAD_LIMITS)
    # Imported here, after the thread limits, so numpy and polars see them.
    from capa_analyze.app.tasks import TASKS  # noqa: PLC0415
    from capa_analyze.core.errors import CapaAnalyzeError, JobCancelledError  # noqa: PLC0415

    last = [0.0]

    def report(done: int, total: int, message: str) -> None:
        now = time.monotonic()
        if done >= total or now - last[0] > 0.1:
            last[0] = now
            out.put(("progress", done, total, message))

    try:
        result = TASKS[task](params, report, cancel.is_set)
    except JobCancelledError:
        out.put(("cancelled",))
    except CapaAnalyzeError as exc:
        out.put(("failed", str(exc), traceback.format_exc()))
    except Exception as exc:
        out.put(("failed", f"{UNEXPECTED}{type(exc).__name__}: {exc}", traceback.format_exc()))
    else:
        out.put(("finished", result))


class JobHandle:
    """A submitted job."""

    def __init__(
        self,
        spec: JobSpec,
        process: BaseProcess,
        messages: Any,
        cancel: Any,
        observer: JobObserver,
    ) -> None:
        self.spec = spec
        self.state = JobState.RUNNING
        self.result: dict[str, Any] | None = None
        self.error: str | None = None
        self._process = process
        self._messages = messages
        self._cancel = cancel
        self._cancel_at: float | None = None
        self._observer = observer
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._monitor, name="job-monitor", daemon=True)
        self._thread.start()

    @property
    def done(self) -> bool:
        """True once the job has ended in any way."""
        return self._done.is_set()

    def cancel(self) -> None:
        """Ask the job to stop. It ends its process if it does not stop in time."""
        if not self.done:
            self._cancel.set()
            self._cancel_at = time.monotonic()

    def kill(self) -> None:
        """End the worker process at once, as a crash would."""
        self._process.kill()

    def wait(self, timeout: float | None = None) -> JobState:
        """Wait for the job to end and return its state."""
        self._done.wait(timeout)
        return self.state

    def _end(self, state: JobState, call: Callable[[], None]) -> None:
        self.state = state
        try:
            call()
        finally:
            self._done.set()

    def _handle(self, msg: tuple[Any, ...]) -> bool:
        kind = msg[0]
        obs = self._observer
        if kind == "progress":
            obs.job_progress(int(msg[1]), int(msg[2]), str(msg[3]))
            return False
        if kind == "finished":
            self.result = msg[1]
            self._end(JobState.FINISHED, lambda: obs.job_finished(msg[1]))
        elif kind == "cancelled":
            self._end(JobState.CANCELLED, obs.job_cancelled)
        else:
            self.error = str(msg[1])
            self._end(JobState.FAILED, lambda: obs.job_failed(str(msg[1]), str(msg[2])))
        return True

    def _monitor(self) -> None:
        try:
            while True:
                try:
                    msg = self._messages.get(timeout=0.1)
                except queue.Empty:
                    if not self._process.is_alive():
                        self._after_exit()
                        return
                    if self._cancel_at and time.monotonic() - self._cancel_at > CANCEL_GRACE_S:
                        self._process.terminate()
                    continue
                if self._handle(msg):
                    return
        finally:
            self._process.join(timeout=5)
            if not self.done:
                self._done.set()

    def _after_exit(self) -> None:
        try:
            while True:
                if self._handle(self._messages.get(timeout=0.5)):
                    return
        except queue.Empty:
            pass
        if self._cancel.is_set():
            self._end(JobState.CANCELLED, self._observer.job_cancelled)
            return
        code = self._process.exitcode
        message = (
            f"The job's worker stopped unexpectedly (exit code {code}). Nothing was saved; "
            "the previous result is unchanged."
        )
        self.error = message
        self._end(JobState.FAILED, lambda: self._observer.job_failed(message, ""))


class JobRunner:
    """Starts jobs in worker processes."""

    def __init__(self) -> None:
        self._context = multiprocessing.get_context("spawn")

    def submit(self, spec: JobSpec, observer: JobObserver) -> JobHandle:
        """Start a job and return its handle."""
        messages = self._context.Queue()
        cancel = self._context.Event()
        process = self._context.Process(
            target=_worker_main,
            args=(spec.task, spec.params, messages, cancel),
            name=f"capa-analyze job: {spec.title or spec.task}",
            daemon=True,
        )
        process.start()
        return JobHandle(spec, process, messages, cancel, observer)
