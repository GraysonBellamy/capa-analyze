"""View-model of the open run, shared by every run workspace.

Wraps the application :class:`~capa_analyze.app.session.Session` and exposes
what the widgets show as signals: the run, its IR frames and the frame in view,
the region, the accepted result, the changes not applied yet and the running
job. It holds the view state (frame in view, undo history of region edits); the
scientific state (decisions, revisions) stays in the session.

Every workspace edits the same set of changes (:attr:`RunModel.changes`); one
:meth:`RunModel.apply` saves them together and puts the run at the front of the
window's processing queue (:attr:`RunModel.queue`), which processes it once.
The queue's news about the open run comes out of this model as ``jobStarted``,
``jobProgress`` and ``jobEnded``, as for any job of the run.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QUndoCommand, QUndoStack

from capa_analyze.app import services
from capa_analyze.app.jobs import JobHandle
from capa_analyze.app.results import Result
from capa_analyze.app.session import Changes, Session, default_roi
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.core.frames import ClockGap
from capa_analyze.core.geometry import EllipseRoi
from capa_analyze.core.windows import Window
from capa_analyze.gui import names
from capa_analyze.gui.jobs import QtJobObserver
from capa_analyze.gui.viewmodels.runs import ProcessQueue
from capa_analyze.gui.widgets.addendum_dialog import AdditionInput
from capa_analyze.pipeline.process import PRODUCT

RegionState = tuple[EllipseRoi | None, bool, EllipseRoi | None]
"""A region change: the region drawn by hand, back-to-detected, the detector's preview."""


class _RegionCommand(QUndoCommand):
    def __init__(self, model: RunModel, old: RegionState, new: RegionState) -> None:
        super().__init__("region change")  # the menu reads "Undo region change"
        self.model = model
        self.old = old
        self.new = new

    def redo(self) -> None:
        self.model._set_region_state(self.new)

    def undo(self) -> None:
        self.model._set_region_state(self.old)


class RunModel(QObject):
    """State and actions of the open run, shared by the run workspaces.

    Signals:
        cursorChanged: The shared time cursor moved; carries run seconds. Every
            time-based workspace shows it and can move it; the IR frame in view
            follows it (the timed frame nearest to it), and moving the IR frame
            moves it to that frame's time.
        pendingChanged: The changes not applied yet changed.
        roiChanged: The region shown changed (an ``EllipseRoi`` or None).
        projectChanged: A project was opened or created (also when opening a run
            picks up the recent project that holds it).
    """

    runOpened = Signal()
    runChanged = Signal()
    irProgress = Signal(int, int)
    irReady = Signal()
    irFailed = Signal(str)
    frameChanged = Signal(int)
    cursorChanged = Signal(float)
    roiChanged = Signal(object)
    resultChanged = Signal()
    jobStarted = Signal(str)
    jobProgress = Signal(object, object, str)  # may be byte counts beyond a Qt int
    jobEnded = Signal(str, str)
    conflict = Signal(dict)
    pendingChanged = Signal()
    projectChanged = Signal()
    _irDone = Signal(int, str)

    def __init__(self, session: Session | None = None, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.session = session or Session()
        self.undo_stack = QUndoStack(self)
        self.frame: int | None = None
        self.cursor_s: float | None = None
        """The shared time cursor, run seconds (None before a run is open)."""
        self._cursor_moved = False
        self.job: JobHandle | None = None
        self._observer: QtJobObserver | None = None
        self._ir_ready = False
        self._gaps_by_frame: dict[int, ClockGap] | None = None
        self._ir_thread: threading.Thread | None = None
        self._cancel_ir = threading.Event()
        self._ir_generation = 0
        self._result_region: dict[str, Any] | None = None
        self._detected_preview: EllipseRoi | None = None
        self.irReady.connect(self._ir_loaded)
        self._irDone.connect(self._ir_done)
        self.failures_reported: set[str] = set()
        """Runs whose failure or conflict this model passed on while they were open."""
        self.queue = ProcessQueue(self.session, self)
        self.queue.started.connect(self._queue_started)
        self.queue.progress.connect(self._queue_progress)
        self.queue.finished.connect(self._queue_finished)
        self.queue.failed.connect(self._queue_failed)
        self.queue.cancelled.connect(self._queue_cancelled)

    # Run

    @property
    def has_run(self) -> bool:
        """True when a run is open."""
        return self.session.run is not None

    def open_bundle(self, path: str | Path) -> None:
        """Open a run and start indexing its IR frames in the background.

        With no project open, the most recent project that already holds the run
        is opened with it.

        Raises:
            CapaAnalyzeError: The folder cannot be opened as a bundle.
        """
        self._stop_ir_thread()
        self.session.open_bundle(path)
        opened_project = False
        if self.session.project is None:
            found = self.session.recent_project_for_run()
            if found is not None:
                try:
                    self.session.open_project(found)
                    opened_project = True
                except CapaAnalyzeError:
                    pass
        self.undo_stack.clear()
        self.job = self.queue.handle(self.session.run.run_id) if self.session.run else None
        self.frame = None
        self.cursor_s = None
        self._cursor_moved = False
        self._ir_ready = False
        self._gaps_by_frame = None
        self._detected_preview = None
        self._load_result_region()
        self.runOpened.emit()
        self.resultChanged.emit()
        self.pendingChanged.emit()
        self.roiChanged.emit(self.roi)
        if opened_project:
            self.projectChanged.emit()
        self._move_cursor(0.0)
        self._start_ir_thread()

    def _start_ir_thread(self) -> None:
        self._cancel_ir.clear()
        self._ir_generation += 1
        generation = self._ir_generation

        def work() -> None:
            try:
                self.session.open_ir(
                    progress=lambda d, t: self.irProgress.emit(int(d >> 20), int(t >> 20)),
                    cancelled=self._cancel_ir.is_set,
                )
            except (CapaAnalyzeError, OSError, KeyError) as exc:
                if not self._cancel_ir.is_set():
                    self._irDone.emit(generation, str(exc))
                return
            if not self._cancel_ir.is_set():
                self._irDone.emit(generation, "")

        self._ir_thread = threading.Thread(target=work, name="ir-index", daemon=True)
        self._ir_thread.start()

    def _ir_done(self, generation: int, error: str) -> None:
        """The indexing thread's answer, in the window's thread. An answer for a run
        that was closed or replaced since is dropped."""
        if generation != self._ir_generation or self.session.run is None:
            return
        if error:
            self.irFailed.emit(error)
        else:
            self.irReady.emit()

    def _stop_ir_thread(self) -> None:
        self._ir_generation += 1  # an answer still on its way is for a run no longer open
        if self._ir_thread is not None and self._ir_thread.is_alive():
            self._cancel_ir.set()
            self._ir_thread.join(timeout=30)
        self._ir_thread = None

    def _ir_loaded(self) -> None:
        self._ir_ready = True
        self.roiChanged.emit(self.roi)
        index = self.timed_frames
        if not index.size:
            return
        if self._cursor_moved and self.cursor_s is not None:
            self.set_time(self.cursor_s)  # keep the time chosen while the IR was loading
        else:
            self.set_frame(int(index[0]))

    @property
    def ir_ready(self) -> bool:
        """True once the IR frames are indexed."""
        return self._ir_ready and self.session.ir is not None

    def facts(self) -> dict[str, Any]:
        """Run facts as plain data."""
        assert self.session.run is not None
        return services.run_facts(self.session.run)

    def health(self) -> dict[str, Any]:
        """Bundle health as plain data."""
        assert self.session.health is not None
        return services.health_report(self.session.health)

    def banner(self) -> str | None:
        """A warning line for an unusual run, or None."""
        return None if self.session.health is None else self.session.health.banner

    def can_process(self) -> bool:
        """True when the run may be processed."""
        return self.session.health is not None and self.session.health.can_process

    def ir_summary(self) -> dict[str, Any] | None:
        """IR frame facts once indexed."""
        src = self.session.ir
        if not self.ir_ready or src is None:
            return None
        return {
            "physical": src.index.n_physical,
            "timed": src.index.n_timed,
            "gaps": len(src.index.gaps()),
            "qualified": "factory_constants" in src.capabilities,
            "qa": [q.to_dict() for q in src.qa],
        }

    def mass(
        self,
    ) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.bool_]] | None:
        """The raw mass record and its balance spikes, or None when the run has none."""
        assert self.session.run is not None
        try:
            return services.mass_record(self.session.run)
        except (KeyError, CapaAnalyzeError):
            return None

    def windows(self) -> list[Window]:
        """Method windows."""
        assert self.session.run is not None
        try:
            return list(self.session.run.windows)
        except CapaAnalyzeError:
            return []

    def contact(self) -> list[Window]:
        """Contact-switch closures."""
        assert self.session.run is not None
        try:
            return list(services.contact_closures(self.session.run))
        except (KeyError, CapaAnalyzeError):
            return []

    def run_end_s(self) -> float:
        """Run length in seconds (or the last window end)."""
        run = self.session.run
        assert run is not None
        if run.duration_ns is not None:
            return run.duration_ns / 1e9
        ends = [w.end_ns for w in self.windows() if w.end_ns is not None]
        return max(ends) / 1e9 if ends else 0.0

    # Frames

    @property
    def timed_frames(self) -> NDArray[np.int64]:
        """Physical indices of the frames with a clock row."""
        src = self.session.ir
        return np.zeros(0, np.int64) if src is None else src.index.timed

    def gaps(self) -> tuple[ClockGap, ...]:
        """IR clock gaps."""
        src = self.session.ir
        return () if src is None else src.index.gaps()

    def gap_before(self, frame: int) -> ClockGap | None:
        """The clock gap that ends at this frame, or None."""
        if self._gaps_by_frame is None:
            self._gaps_by_frame = {g.after_frame: g for g in self.gaps()}
        return self._gaps_by_frame.get(frame)

    def frame_time_s(self, frame: int) -> float | None:
        """Run time of a physical frame, or None without a clock row."""
        src = self.session.ir
        t = None if src is None else src.index.time_of(frame)
        return None if t is None else t / 1e9

    def set_frame(self, frame: int) -> None:
        """Show a physical frame; the time cursor moves to its time."""
        src = self.session.ir
        if src is None:
            return
        frame = int(np.clip(frame, 0, src.index.n_physical - 1))
        if frame != self.frame:
            self.frame = frame
            self.frameChanged.emit(frame)
        t = self.frame_time_s(frame)
        if t is not None:
            self._move_cursor(t)

    def exposure_origin_s(self) -> float | None:
        """When the exposure starts, run seconds, from the accepted result; None without."""
        result = self.mass_result()
        if result is None:
            return None
        value = result.summary.get("exposure_origin_run_s")
        return None if value is None else float(value)

    def time_text(self, run_s: float) -> str:
        """A time as run time and, once processed, exposure time too."""
        origin = self.exposure_origin_s() if self.has_run else None
        text = f"run {run_s:.1f} s"
        return text if origin is None else f"{text} · exposure {run_s - origin:.1f} s"

    def set_time(self, seconds: float) -> None:
        """Move the time cursor to a run time; the IR frame in view follows it."""
        self._cursor_moved = True
        self._move_cursor(seconds)
        src = self.session.ir
        if src is not None and src.index.n_timed and self._ir_ready:
            frame = src.index.nearest(round(seconds * 1e9))
            if frame != self.frame:
                self.frame = frame
                self.frameChanged.emit(frame)

    def _move_cursor(self, seconds: float) -> None:
        run = self.session.run
        if run is None:
            return
        t = float(np.clip(seconds, 0.0, max(self.run_end_s(), 0.0)))
        if t != self.cursor_s:
            self.cursor_s = t
            self.cursorChanged.emit(t)

    def counts(self) -> NDArray[np.uint16] | None:
        """Counts of the frame in view."""
        src = self.session.ir
        if src is None or self.frame is None:
            return None
        return src.counts(self.frame)

    # Region

    @property
    def roi(self) -> EllipseRoi | None:
        """The region shown: a change not applied, the saved hand-drawn one, or the
        accepted result's detected one; None when none is known yet."""
        s = self.session
        if s.changes.roi is not None:
            return s.changes.roi
        if s.changes.detected_roi:
            return self._detected_preview or self._detected_result_roi()
        if s.saved_roi is not None:
            return s.saved_roi
        return self._detected_result_roi()

    def _detected_result_roi(self) -> EllipseRoi | None:
        region = self._result_region
        if not region or region.get("source") == "drawn" or not region.get("roi"):
            return None
        return EllipseRoi.model_validate(region["roi"])

    @property
    def roi_source(self) -> str:
        """``edited``, ``detect`` (both not applied), ``saved`` or ``none`` (detected)."""
        return self.session.roi_source

    def region_state(self) -> str:
        """Where the region shown comes from, in words."""
        source = self.session.roi_source
        if source == "edited":
            return "drawn by hand, not applied"
        if source == "detect":
            return "back to the detected region, not applied"
        if source == "saved":
            return "drawn by hand"
        if self._detected_result_roi() is not None:
            return "detected"
        return "detected when the run is processed"

    def _region(self) -> RegionState:
        c = self.session.changes
        return (c.roi, c.detected_roi, self._detected_preview)

    def _set_region_state(self, state: RegionState) -> None:
        roi, detected, preview = state
        self.session.restore_roi(roi, detected)
        self._detected_preview = preview
        self.roiChanged.emit(self.roi)
        self.pendingChanged.emit()

    def _push_region(self, old: RegionState) -> None:
        new = self._region()
        if new == old:
            self.roiChanged.emit(self.roi)
            return
        self.undo_stack.push(_RegionCommand(self, old, new))

    def edit_roi(self, roi: EllipseRoi) -> None:
        """A region drawn or edited by hand; undoable, saved on :meth:`apply`."""
        old = self._region()
        self.session.set_roi(roi)
        self._push_region(old)

    def start_region(self) -> None:
        """Start a region by hand: a centred circle to drag into place."""
        src = self.session.ir
        if src is not None:
            self.edit_roi(default_roi(src.shape))

    def use_detected_roi(self, preview: EllipseRoi | None = None) -> None:
        """Go back to the detected region; ``preview`` is the detector's answer to show."""
        old = self._region()
        self.session.use_detected_roi()
        self._detected_preview = preview if self.session.changes.detected_roi else None
        self._push_region(old)

    # Changes not applied yet

    @property
    def changes(self) -> Changes:
        """The changes not applied yet."""
        return self.session.changes

    def set_window(self, window: tuple[float, float] | None) -> None:
        """Set the exposure window by hand (run seconds); None drops the change."""
        self.session.set_window(window)
        self.pendingChanged.emit()

    def use_detected_window(self) -> None:
        """Go back to the detected exposure window."""
        self.session.use_detected_window()
        self.pendingChanged.emit()

    def set_setting(self, path: str, value: Any | None) -> None:
        """Change one recipe setting for this run; None drops the change."""
        self.session.set_setting(path, value)
        self.pendingChanged.emit()

    def discard(self) -> None:
        """Drop every change not applied."""
        self.session.discard()
        self.undo_stack.clear()
        self._detected_preview = None
        self.roiChanged.emit(self.roi)
        self.pendingChanged.emit()

    # Results

    def result(self) -> tuple[NDArray[np.int64], NDArray[np.float64], str] | None:
        """``(t_ns, mean_counts, rev_id)`` of the accepted revision, or None."""
        try:
            revision = self.session.current_revision()
        except CapaAnalyzeError:
            return None
        if revision is None or PRODUCT not in revision.manifest.get("files", {}):
            return None
        table = revision.table(PRODUCT)
        column = "mean_counts" if "mean_counts" in table.columns else "mean_roi"
        return (
            table["t_ns"].to_numpy().astype(np.int64),
            table[column].to_numpy().astype(np.float64),
            revision.rev_id,
        )

    def temperature(self) -> tuple[NDArray[np.int64], NDArray[np.float64]] | None:
        """``(t_ns, back-face K)`` of the accepted revision, or None without a temperature."""
        try:
            revision = self.session.current_revision()
        except CapaAnalyzeError:
            return None
        if revision is None or PRODUCT not in revision.manifest.get("files", {}):
            return None
        table = revision.table(PRODUCT)
        if "t_back_k" not in table.columns:
            return None
        return (
            table["t_ns"].to_numpy().astype(np.int64),
            table["t_back_k"].to_numpy().astype(np.float64),
        )

    def _load_result_region(self) -> None:
        try:
            found = self.session.current_result()
        except CapaAnalyzeError:
            found = None
        region = None if found is None else found.summary.get("region")
        self._result_region = region if isinstance(region, dict) else None

    def mass_result(self) -> Result | None:
        """The accepted revision when it holds a mass result, else None."""
        try:
            found = self.session.current_result()
        except CapaAnalyzeError:
            return None
        return found if found is not None and found.has_mass else None

    def result_findings(self) -> list[dict[str, Any]] | None:
        """The accepted result's findings, or None when the run has no result."""
        try:
            found = self.session.current_result()
        except CapaAnalyzeError:
            return None
        return None if found is None else [dict(q) for q in found.qa.items]

    def has_result(self) -> bool:
        """True when the open run has an accepted revision."""
        try:
            return self.session.current_revision() is not None
        except CapaAnalyzeError:
            return False

    def has_project(self) -> bool:
        """True when a project is open."""
        return self.session.project is not None

    def create_project(self, folder: Path) -> None:
        """Create and use a project folder."""
        self.session.create_project(folder)
        self._project_changed()

    def open_project(self, folder: Path) -> None:
        """Open a project folder."""
        self.session.open_project(folder)
        self._project_changed()

    def _project_changed(self) -> None:
        self._load_result_region()
        self.roiChanged.emit(self.roi)
        self.resultChanged.emit()
        self.pendingChanged.emit()
        self.projectChanged.emit()

    def busy(self) -> bool:
        """True while the open run is queued or processing, or a job of it runs."""
        run = self.session.run
        if run is not None and self.queue.active(run.run_id):
            return True
        return self.job is not None and not self.job.done

    def apply(self, reason: str | None = None, block: int = 64) -> None:
        """Save the changes not applied yet and process the run once.

        The run goes to the front of the processing queue; it starts at once
        unless as many runs as allowed are processing already. With no changes
        this processes the run with its saved decisions.

        Raises:
            CapaAnalyzeError: The run is processing already, or the session refused
                (no project, an invalid setting, ...).
        """
        run = self.session.run
        if run is None:
            raise CapaAnalyzeError("No run is open.")
        if self.busy():
            raise CapaAnalyzeError(f"{run.run_id} is being processed; wait for it to end.")
        self.session.save_changes(reason=reason)
        self.undo_stack.clear()
        self._detected_preview = None
        self.pendingChanged.emit()
        self.roiChanged.emit(self.roi)
        self.queue.enqueue([run.run_id], front=True, block=block)

    def process(
        self,
        *,
        reason: str | None = None,
        window: tuple[float, float] | None = None,
        clear_window: bool = False,
        settings: dict[str, Any] | None = None,
    ) -> None:
        """Add these changes to the ones not applied yet, then apply them all.

        Raises:
            CapaAnalyzeError: The session refused (no project, a missing extra, ...).
        """
        if window is not None:
            self.session.set_window(window)
        elif clear_window:
            self.session.use_detected_window()
        for path, value in (settings or {}).items():
            self.session.set_setting(path, value)
        self.apply(reason=reason)

    def _is_open(self, run_id: str) -> bool:
        return self.session.run is not None and self.session.run.run_id == run_id

    def _queue_started(self, run_id: str) -> None:
        if self._is_open(run_id):
            self.job = self.queue.handle(run_id)
            self.jobStarted.emit(f"Processing {run_id}")

    def _queue_progress(self, run_id: str, done: int, total: int, message: str) -> None:
        if self._is_open(run_id):
            self.jobProgress.emit(done, total, message)

    def _queue_failed(self, run_id: str, message: str) -> None:
        if self._is_open(run_id):
            self.failures_reported.add(run_id)
            self.jobEnded.emit("failed", message)

    def _queue_cancelled(self, run_id: str) -> None:
        if self._is_open(run_id):
            self.jobEnded.emit("cancelled", "Cancelled; nothing was saved.")

    def pack_ir(self) -> None:
        """Pack the open run's IR file beside the original, as a job.

        Raises:
            CapaAnalyzeError: A job is running, no run is open, or the file is
                already packed or missing.
        """
        if self.busy():
            raise CapaAnalyzeError("A job of this run is already running.")
        observer = QtJobObserver(self)
        observer.progress.connect(self.jobProgress)
        observer.finished.connect(self._pack_finished)
        observer.failed.connect(lambda message, _detail: self.jobEnded.emit("failed", message))
        observer.cancelled.connect(
            lambda: self.jobEnded.emit(
                "cancelled",
                "Cancelled; the partial file was removed and the original is untouched.",
            )
        )
        self._observer = observer
        self.job = self.session.pack_ir(observer)
        self.jobStarted.emit(self.job.spec.title)

    def _pack_finished(self, result: dict[str, Any]) -> None:
        rec = result["record"]
        ratio = rec["original"]["size"] / rec["packed"]["size"]
        self.jobEnded.emit(
            "finished",
            f"Packed the IR file {ratio:.2f}× smaller in {result['seconds']:.0f} s; the original "
            "bytes rebuilt from the copy match the seal. The original stays in the run folder.",
        )
        self.runChanged.emit()

    def cancel_job(self) -> None:
        """Stop the open run's processing (or take it out of the queue), or its job."""
        run = self.session.run
        if run is not None and self.queue.active(run.run_id):
            self.queue.cancel(run.run_id)
        elif self.job is not None:
            self.job.cancel()

    def _queue_finished(self, run_id: str, result: dict[str, Any]) -> None:
        if not self._is_open(run_id):
            return
        if result.get("accepted"):
            parts = [f"Processed {names.run_name(self.session.project, run_id)}"]
            summary = result.get("summary") or {}
            if summary.get("peak_mlr_kg_m2_s") is not None:
                parts.append(
                    f"peak MLR {summary['peak_mlr_kg_m2_s']:.5f} kg/m²/s at "
                    f"{summary['peak_mlr_time_s']:.0f} s of exposure"
                )
            if result.get("frames") is not None:
                parts.append(f"{result['frames']} frames, {result['pixels']} pixels in the region")
            self._load_result_region()
            self.jobEnded.emit("finished", "; ".join(parts) + ".")
            self.resultChanged.emit()
            self.roiChanged.emit(self.roi)
        else:
            self.failures_reported.add(run_id)
            self.jobEnded.emit("conflict", str(result.get("conflict", "")))
            self.conflict.emit(result)

    def keep_mine(self, result: dict[str, Any]) -> None:
        """After a conflict, accept this session's revision over the other one."""
        self.session.accept(result["rev_id"], result.get("current"), result.get("run_id"))
        self._load_result_region()
        self.resultChanged.emit()
        self.roiChanged.emit(self.roi)

    def adoptable(self) -> list[str]:
        """Files in the run folder that no seal covers."""
        assert self.session.run is not None
        return services.adoptable_files(self.session.run)

    def add_to_bundle(self, value: AdditionInput) -> str:
        """Add to the run after the test; returns the new addition's id.

        Raises:
            CapaAnalyzeError: The bundle refused the addition.
        """
        record = self.session.add_to_bundle(
            reason=value.reason,
            files=value.files,
            adopt=value.adopt,
            measurements=value.measurements,
            observations=value.observations,
        )
        self.runChanged.emit()
        return record.id

    def close(self) -> None:
        """Stop background work and close the session."""
        self._stop_ir_thread()
        self.queue.cancel_all()
        if self.job is not None and not self.job.done:
            self.job.cancel()
        self.session.close()
