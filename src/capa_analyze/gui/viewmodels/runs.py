"""The project's runs: their status for the run list, and the queue that processes them.

:class:`ProcessQueue` processes runs in worker processes, a few at a time
(the ``process_jobs`` preference). Every processing in the window goes through
it: Apply and Process on the open run (put at the front), and Process what
needs it and Process selected in the run list. A run is processed with what is
saved for it, and its new revision is accepted unless someone accepted another
meanwhile. A failure does not stop the others; when the queue empties it
reports every outcome at once, after averaging the groups it was asked to
(as ``capa-analyze batch`` does).

:class:`RunsModel` is what the run list shows: the project's status
(:mod:`capa_analyze.app.status`), whether each bundle is where the project saw
it (checked in a background thread, since a network share can be slow), and
the queue's state of each run.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Signal

from capa_analyze.app import processing
from capa_analyze.app import scan as runs_scan
from capa_analyze.app.batch import open_known_run
from capa_analyze.app.groups import GroupOutcome, average
from capa_analyze.app.jobs import JobHandle
from capa_analyze.app.session import AcceptOnFinish, Session
from capa_analyze.app.status import ProjectStatus, bundle_state, project_status
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.gui.jobs import QtJobObserver
from capa_analyze.project import Project


@dataclass
class _Item:
    run_id: str
    project: Project
    block: int = 64


@dataclass
class _Active:
    item: _Item
    handle: JobHandle
    observer: QtJobObserver
    percent: int | None = None
    message: str = ""


@dataclass
class Summary:
    """What one stretch of processing did, from the first run queued to the queue emptying.

    Attributes:
        total: Runs queued.
        processed: Runs processed and accepted.
        not_accepted: Run id to why its new revision was not accepted.
        failed: Run id to why it failed.
        cancelled: Runs cancelled.
        averaged: Groups averaged.
        not_averaged: Group id to why it was not averaged.
        groups: The groups to average when the queue empties.
        project: The project the runs were queued in.
    """

    total: int = 0
    processed: list[str] = field(default_factory=list)
    not_accepted: dict[str, str] = field(default_factory=dict)
    failed: dict[str, str] = field(default_factory=dict)
    cancelled: list[str] = field(default_factory=list)
    averaged: list[str] = field(default_factory=list)
    not_averaged: dict[str, str] = field(default_factory=dict)
    groups: set[str] = field(default_factory=set)
    project: Project | None = None

    @property
    def done(self) -> int:
        """Runs that have ended in any way."""
        return len(self.processed) + len(self.not_accepted) + len(self.failed) + len(self.cancelled)

    def text(self) -> str:
        """One line for the status bar."""
        parts = [f"Processed {len(self.processed)} of {self.total} runs"]
        if self.failed:
            parts.append(f"{len(self.failed)} failed")
        if self.not_accepted:
            parts.append(f"{len(self.not_accepted)} not accepted")
        if self.cancelled:
            parts.append(f"{len(self.cancelled)} cancelled")
        if self.averaged:
            parts.append(f"averaged {len(self.averaged)} groups")
        return "; ".join(parts) + "."


class ProcessQueue(QObject):
    """Runs waiting to be processed and the ones processing, a few at a time.

    Signals:
        changed: A run was queued, started or ended.
        started: ``(run_id)`` a run's job started.
        progress: ``(run_id, done, total, message)``.
        finished: ``(run_id, result)``: processed; ``result["accepted"]`` says
            whether it became the accepted revision.
        failed: ``(run_id, message)``.
        cancelled: ``(run_id)``.
        drained: ``(summary)``: the queue emptied (after averaging, when asked).
    """

    changed = Signal()
    started = Signal(str)
    progress = Signal(str, object, object, str)
    finished = Signal(str, dict)
    failed = Signal(str, str)
    cancelled = Signal(str)
    drained = Signal(object)
    _averaged = Signal(object)

    def __init__(self, session: Session, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.session = session
        self.limit = session.settings.process_jobs()
        self.pending: list[_Item] = []
        self.running: dict[str, _Active] = {}
        self.failures: dict[str, str] = {}
        self.summary: Summary | None = None
        self._averaging = False
        self._averaged.connect(self._after_average)

    # State

    @property
    def busy(self) -> bool:
        """True while runs are queued, processing or being averaged after."""
        return bool(self.pending or self.running or self._averaging)

    def active(self, run_id: str) -> bool:
        """True when the run is queued or processing."""
        return run_id in self.running or any(i.run_id == run_id for i in self.pending)

    def handle(self, run_id: str) -> JobHandle | None:
        """The job of a run that is processing, or None."""
        active = self.running.get(run_id)
        return None if active is None else active.handle

    def state(self, run_id: str) -> tuple[str, str] | None:
        """``(state, detail)``: ``queued``; ``processing`` with what it is doing; ``failed``
        with why; or None when the queue has nothing to say about the run."""
        active = self.running.get(run_id)
        if active is not None:
            return "processing", active.message
        if any(i.run_id == run_id for i in self.pending):
            return "queued", ""
        if run_id in self.failures:
            return "failed", self.failures[run_id]
        return None

    def percent(self, run_id: str) -> int | None:
        """How far a processing run is, or None."""
        active = self.running.get(run_id)
        return None if active is None else active.percent

    # Queueing

    def enqueue(
        self,
        run_ids: Iterable[str],
        *,
        project: Project | None = None,
        front: bool = False,
        average: Iterable[str] | None = None,
        block: int = 64,
    ) -> list[str]:
        """Queue runs to be processed with what is saved for them.

        Args:
            run_ids: Runs of the project; one already queued or processing is left
                where it is.
            project: The project (by default the session's).
            front: Put them before the runs already waiting.
            average: Groups to average when the queue empties.
            block: Frames per block of the IR pass.

        Returns:
            The runs queued.

        Raises:
            CapaAnalyzeError: No project is open.
        """
        project = project or self.session.project
        if project is None:
            raise CapaAnalyzeError("Open a project first.")
        items = [_Item(r, project, block) for r in dict.fromkeys(run_ids) if not self.active(r)]
        if self.summary is None:
            self.summary = Summary(project=project)
        self.summary.total += len(items)
        if average is not None:
            self.summary.groups |= set(average)
        for item in items:
            self.failures.pop(item.run_id, None)
        self.pending = items + self.pending if front else self.pending + items
        self.changed.emit()
        self._fill()
        if not self.busy:
            self._drain()
        return [i.run_id for i in items]

    def _fill(self) -> None:
        while self.pending and len(self.running) < max(1, self.limit):
            item = self.pending.pop(0)
            try:
                self._start(item)
            except (CapaAnalyzeError, OSError) as exc:
                self._end(item.run_id, "failed", str(exc), started=False)

    def _start(self, item: _Item) -> None:
        project, run_id = item.project, item.run_id
        run = open_known_run(project, run_id)
        recipe, _ = processing.run_recipe(project, run_id)
        processing.require_capabilities(recipe)
        store = project.revisions(run_id)
        database = processing.specimen_database_path(project, self.session.settings)
        spec = processing.job_spec(run, project, database, block=item.block)
        observer = QtJobObserver(self)
        observer.progress.connect(lambda d, t, m, r=run_id: self._progress(r, d, t, m))
        observer.finished.connect(lambda result, r=run_id: self._finished(r, result))
        observer.failed.connect(lambda message, _d, r=run_id: self._end(r, "failed", message))
        observer.cancelled.connect(
            lambda r=run_id: self._end(r, "cancelled", "Cancelled; nothing was saved.")
        )
        handle = self.session.runner.submit(
            spec, AcceptOnFinish(store, store.current(), observer, run_id)
        )
        self.running[run_id] = _Active(item, handle, observer)
        self.started.emit(run_id)
        self.changed.emit()

    def _progress(self, run_id: str, done: int, total: int, message: str) -> None:
        active = self.running.get(run_id)
        if active is None:
            return
        active.percent = None if total <= 0 else min(100, round(100 * done / total))
        active.message = message
        self.progress.emit(run_id, done, total, message)

    def _finished(self, run_id: str, result: dict[str, Any]) -> None:
        if self.summary is not None:
            if result.get("accepted"):
                self.summary.processed.append(run_id)
            else:
                self.summary.not_accepted[run_id] = str(result.get("conflict", ""))
        self.running.pop(run_id, None)
        self.finished.emit(run_id, result)
        self._next()

    def _end(self, run_id: str, state: str, message: str, *, started: bool = True) -> None:
        if started:
            self.running.pop(run_id, None)
        if self.summary is not None:
            if state == "failed":
                self.summary.failed[run_id] = message
            else:
                self.summary.cancelled.append(run_id)
        if state == "failed":
            self.failures[run_id] = message
            self.failed.emit(run_id, message)
        else:
            self.cancelled.emit(run_id)
        if started:
            self._next()

    def _next(self) -> None:
        self._fill()
        self.changed.emit()
        if not self.pending and not self.running:
            self._drain()

    # Cancelling

    def cancel(self, run_id: str) -> None:
        """Take a run out of the queue, or stop it while it processes."""
        waiting = [i for i in self.pending if i.run_id == run_id]
        if waiting:
            self.pending = [i for i in self.pending if i.run_id != run_id]
            self._end(run_id, "cancelled", "Cancelled before it started.", started=False)
            self.changed.emit()
            if not self.pending and not self.running:
                self._drain()
            return
        active = self.running.get(run_id)
        if active is not None:
            active.handle.cancel()

    def cancel_all(self) -> None:
        """Drop the runs waiting and stop the ones processing; nothing is saved for them."""
        for item in list(self.pending):
            self.cancel(item.run_id)
        for active in list(self.running.values()):
            active.handle.cancel()

    # The end of a stretch of processing

    def _drain(self) -> None:
        summary = self.summary
        if summary is None or self._averaging:
            return
        groups = sorted(summary.groups)
        project = summary.project
        if not groups or project is None:
            self._report()
            return
        self._averaging = True
        self.changed.emit()

        def work() -> None:
            outcomes: list[tuple[str, GroupOutcome | None, str | None]] = []
            for group_id in groups:
                try:
                    group = project.group(group_id)
                    missing = [r for r in group.members if project.revisions(r).current() is None]
                    if missing:
                        outcomes.append((group_id, None, f"no result yet for {', '.join(missing)}"))
                        continue
                    outcomes.append((group_id, average(project, group_id), None))
                except CapaAnalyzeError as exc:
                    outcomes.append((group_id, None, str(exc)))
            self._averaged.emit(outcomes)

        threading.Thread(target=work, name="average-groups", daemon=True).start()

    def _after_average(self, outcomes: list[tuple[str, GroupOutcome | None, str | None]]) -> None:
        self._averaging = False
        summary = self.summary
        if summary is not None:
            for group_id, outcome, why in outcomes:
                if outcome is not None:
                    summary.averaged.append(group_id)
                else:
                    summary.not_averaged[group_id] = why or "not averaged"
        self._report()

    def _report(self) -> None:
        summary, self.summary = self.summary, None
        self.changed.emit()
        if summary is not None:
            self.drained.emit(summary)

    def wait_idle(self, timeout_s: float = 30.0) -> None:
        """Wait for the running jobs to end (closing the window)."""
        for active in list(self.running.values()):
            active.handle.wait(timeout_s)


class RunsModel(QObject):
    """What the run list shows, and the actions it offers.

    Signals:
        changed: The status was read again: rebuild the list.
        runChanged: ``(run_id)``: only that run's queue state changed.
        bundlesChecked: Where each bundle is has been checked.
    """

    changed = Signal()
    runChanged = Signal(str)
    bundlesChecked = Signal()
    _bundles_found = Signal(int, dict)

    def __init__(
        self, session: Session, queue: ProcessQueue, parent: QObject | None = None
    ) -> None:
        super().__init__(parent)
        self.session = session
        self.queue = queue
        self.status: ProjectStatus | None = None
        self.bundles: dict[str, str] = {}
        self._generation = 0
        self._bundles_found.connect(self._take_bundles)
        queue.progress.connect(lambda run_id, *_: self.runChanged.emit(run_id))
        queue.started.connect(self.runChanged)
        for signal in (queue.finished, queue.failed, queue.cancelled):
            signal.connect(lambda run_id, *_: self.refresh())
        queue.changed.connect(self._queue_changed)
        queue.drained.connect(lambda _summary: self.refresh())

    @property
    def project(self) -> Project | None:
        """The open project."""
        return self.session.project

    def refresh(self) -> None:
        """Read the project's status again, then check the bundles in the background."""
        project = self.project
        if project is None:
            self.status = None
            self.bundles = {}
            self.changed.emit()
            return
        try:
            self.status = project_status(project)
        except CapaAnalyzeError:
            self.status = None
        self.changed.emit()
        self._check_bundles(project)

    def _check_bundles(self, project: Project) -> None:
        self._generation += 1
        generation = self._generation
        run_ids = project.run_ids()

        def work() -> None:
            found = {run_id: bundle_state(project, run_id) for run_id in run_ids}
            self._bundles_found.emit(generation, found)

        threading.Thread(target=work, name="bundle-check", daemon=True).start()

    def _take_bundles(self, generation: int, found: dict[str, str]) -> None:
        if generation != self._generation:
            return  # a later check is on its way
        self.bundles = found
        self.bundlesChecked.emit()

    def _queue_changed(self) -> None:
        for run_id in self.queue.running:
            self.runChanged.emit(run_id)
        for item in self.queue.pending:
            self.runChanged.emit(item.run_id)

    # What needs processing

    def needed(self, groups: Iterable[str] | None = None) -> list[str]:
        """Members of the groups (every group by default) that need processing and can
        be: not processing already, and their bundle not known to be missing."""
        status = self.status
        if status is None:
            return []
        chosen = list(status.groups) if groups is None else list(groups)
        members = sorted(
            {r for g in chosen if g in status.groups for r in status.groups[g].members}
        )
        return [
            r
            for r in members
            if r in status.runs
            and status.runs[r].needs_processing
            and not self.queue.active(r)
            and self.bundles.get(r, "found") == "found"
        ]

    def process(self, run_ids: Iterable[str], average: Iterable[str] | None = None) -> list[str]:
        """Queue runs; ``average`` the groups when the queue empties.

        Raises:
            CapaAnalyzeError: No project is open.
        """
        return self.queue.enqueue(run_ids, average=average)

    def estimate(self, run_ids: Iterable[str], jobs: int) -> float | None:
        """Seconds the runs take at most, ``jobs`` at a time (a first processing; reused
        products are faster), or None when it cannot be told."""
        project = self.project
        if project is None:
            return None
        threads = self.session.settings.ir_threads()
        total = 0.0
        for run_id in run_ids:
            try:
                run = open_known_run(project, run_id)
                recipe, _ = processing.run_recipe(project, run_id)
            except CapaAnalyzeError:
                continue
            cost = processing.cost(run, recipe, threads)
            total += 60.0 if cost is None else float(cost["seconds"])
        return total / max(1, jobs)

    def average(self, group_id: str) -> GroupOutcome:
        """Average a group now from its members' accepted results.

        Raises:
            CapaAnalyzeError: No project, or a member has no accepted result.
        """
        project = self.project
        if project is None:
            raise CapaAnalyzeError("Open a project first.")
        outcome = average(project, group_id)
        self.refresh()
        return outcome

    def location(self, run_id: str) -> Path | None:
        """Where the project last saw a run's bundle."""
        project = self.project
        found = None if project is None else project.location(run_id)
        return None if found is None else Path(found.path)

    # Adding runs

    def scan(
        self,
        folder: Path,
        progress: Callable[[int, int, str], None] | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> runs_scan.Scan:
        """Search a folder for runs (writes nothing).

        Raises:
            CapaAnalyzeError: No project is open.
            NotADirectoryError: Not a folder.
        """
        project = self.project
        if project is None:
            raise CapaAnalyzeError("Open a project first.")
        return runs_scan.scan(project, folder, progress, cancelled)

    def add(self, chosen: Iterable[runs_scan.Found]) -> list[runs_scan.Found]:
        """Add the chosen bundles to the project.

        Raises:
            CapaAnalyzeError: No project, or a bundle that cannot be added.
        """
        project = self.project
        if project is None:
            raise CapaAnalyzeError("Open a project first.")
        added = runs_scan.add(project, chosen)
        self.refresh()
        return added


__all__ = ["ProcessQueue", "RunsModel", "Summary"]
