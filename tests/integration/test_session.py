"""A whole session on a synthetic bundle: open, scrub, region, apply, export.

Jobs run in real worker processes here.
"""

from __future__ import annotations

import csv
import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from capa_analyze.app.jobs import JobState
from capa_analyze.app.session import Session
from capa_analyze.app.settings import Settings
from capa_analyze.core.errors import BundleError, CapaAnalyzeError, ProjectError
from capa_analyze.core.geometry import EllipseRoi
from capa_analyze.testing import BundleSpec, field_counts
from capa_analyze.testing.snapshot import differences, snapshot
from tests.conftest import BundleFactory

ROI = EllipseRoi(cx=150.0, cy=110.0, a=50.0, b=35.0, theta_rad=0.4)
TIMEOUT = 120


class Recorder:
    """Collects what a job reports."""

    def __init__(self, on_progress: Any = None) -> None:
        self.progress: list[tuple[int, int, str]] = []
        self.result: dict[str, Any] | None = None
        self.failure: str | None = None
        self.cancelled = False
        self.on_progress = on_progress
        self.ended = threading.Event()

    def job_progress(self, done: int, total: int, message: str) -> None:
        self.progress.append((done, total, message))
        if self.on_progress is not None:
            self.on_progress()

    def job_finished(self, result: dict[str, Any]) -> None:
        self.result = result
        self.ended.set()

    def job_failed(self, message: str, detail: str) -> None:
        self.failure = message
        self.ended.set()

    def job_cancelled(self) -> None:
        self.cancelled = True
        self.ended.set()


def _header(path: Path) -> list[str]:
    with path.open(newline="") as fh:
        return next(csv.reader(fh))


@pytest.fixture
def session(tmp_path: Path) -> Session:
    return Session(Settings(data_dir=tmp_path / "user/data", cache_dir=tmp_path / "user/cache"))


def test_full_session_leaves_the_bundle_unchanged(
    session: Session, bundle: Path, tmp_path: Path
) -> None:
    """Exit test (synthetic): hash and list the bundle before and after a full session."""
    before = snapshot(bundle)

    run = session.open_bundle(bundle)
    assert session.health is not None and session.health.can_process
    source = session.open_ir()
    assert session.roi_source == "none"  # no region yet: detected when processed
    for frame in (0, 20, 39):
        assert np.array_equal(source.counts(frame), field_counts(BundleSpec(), frame))
    session.set_roi(ROI)

    with pytest.raises(ProjectError, match="project"):
        session.apply(Recorder())
    session.create_project(tmp_path / "project with space")
    recorder = Recorder()
    handle = session.apply(recorder)
    assert handle.wait(TIMEOUT) is JobState.FINISHED, recorder.failure
    assert recorder.result is not None and recorder.result["accepted"]
    assert recorder.progress[-1][0] == recorder.progress[-1][1]
    revision = session.current_revision()
    assert revision is not None and revision.rev_id == recorder.result["rev_id"]

    files = session.export_as(formats=["csv"])
    names = sorted(p.name for p in files)
    assert names == [f"{run.run_id}_detailed.csv", f"{run.run_id}_detailed.csv.provenance.json"]
    detailed = files[0] if files[0].suffix == ".csv" else files[1]
    assert _header(detailed)[:3] == ["Time (s)", "Mass (g)", "MLR (kg/m2/s)"]
    sidecar = json.loads(Path(str(detailed) + ".provenance.json").read_text())
    assert sidecar["revision"] == revision.rev_id

    # Reopening the run in the project brings back the saved region.
    session.close_run()
    session.open_bundle(bundle)
    assert session.roi == ROI and session.roi_source == "saved"
    session.close()

    assert differences(before, snapshot(bundle)) == []


def test_killed_job_leaves_no_partial_revision(
    session: Session, bundle_factory: BundleFactory, tmp_path: Path
) -> None:
    """Exit test: kill the job mid-run; no partial revision, ``current`` unchanged."""
    bundle = bundle_factory(ir_frames=300)
    session.open_bundle(bundle)
    session.create_project(tmp_path / "project")
    session.open_ir()
    session.set_roi(ROI)
    first = session.apply(Recorder())
    assert first.wait(TIMEOUT) is JobState.FINISHED
    store = session.store()
    kept = store.current()
    assert kept is not None and store.ids() == [kept]

    handles: list[Any] = []
    recorder = Recorder(on_progress=lambda: handles[0].kill() if handles else None)
    session.set_roi(ROI.model_copy(update={"a": 40.0}))
    handles.append(session.apply(recorder, block=1))
    handles[0].kill()
    assert handles[0].wait(TIMEOUT) is JobState.FAILED
    assert recorder.failure is not None and "stopped unexpectedly" in recorder.failure
    assert store.ids() == [kept]
    assert store.current() == kept


def test_cancel_and_failure_publish_nothing(
    session: Session, bundle_factory: BundleFactory, tmp_path: Path
) -> None:
    session.open_bundle(bundle_factory(ir_frames=300))
    session.create_project(tmp_path / "project")
    session.open_ir()

    session.set_roi(ROI)
    holder: list[Any] = []
    recorder = Recorder(on_progress=lambda: holder[0].cancel() if holder else None)
    holder.append(session.apply(recorder, block=1))
    holder[0].cancel()
    assert holder[0].wait(TIMEOUT) is JobState.CANCELLED
    assert recorder.cancelled
    assert session.store().ids() == [] and session.store().current() is None
    assert session.store().staging_leftovers() == []

    session.set_roi(EllipseRoi(cx=-500, cy=-500, a=5, b=5))
    failing = Recorder()
    assert session.apply(failing).wait(TIMEOUT) is JobState.FAILED
    assert failing.failure is not None and "covers no pixel" in failing.failure
    assert session.store().ids() == []


def test_refusals(session: Session, bundle_factory: BundleFactory, tmp_path: Path) -> None:
    session.open_bundle(bundle_factory(sealed=False))
    session.create_project(tmp_path / "project")
    session.set_roi(ROI)
    with pytest.raises(BundleError, match="not sealed"):
        session.apply(Recorder())
    with pytest.raises(CapaAnalyzeError, match="no result to export"):
        session.export_as()
    session.open_bundle(bundle_factory(run_id="other"))
    session.set_roi(ROI)
    with pytest.raises(BundleError, match="inside the run bundle"):
        session.create_project(bundle_factory(run_id="third") / "results")


def test_someone_else_accepting_is_reported(session: Session, bundle: Path, tmp_path: Path) -> None:
    session.open_bundle(bundle)
    session.create_project(tmp_path / "project")
    session.set_roi(ROI)
    recorder = Recorder()

    # Another person's revision is accepted while this job runs.
    other = Session(session.settings)
    other.open_project(tmp_path / "project")
    other.open_bundle(bundle)
    other.set_roi(ROI.model_copy(update={"b": 20.0}))
    assert other.apply(Recorder()).wait(TIMEOUT) is JobState.FINISHED

    with pytest.raises(Exception, match="changed by someone else"):
        session.apply(recorder)
    session.open_bundle(bundle)  # reload their override, then try again
    session.set_roi(ROI)
    handle = session.apply(recorder)
    assert handle.wait(TIMEOUT) is JobState.FINISHED
    assert recorder.result is not None and recorder.result["accepted"]


def test_changes_collect_and_apply_together(session: Session, bundle: Path, tmp_path: Path) -> None:
    """A region, a window and a setting changed separately are saved and processed once."""
    session.open_bundle(bundle)
    session.create_project(tmp_path / "project")
    session.open_ir()
    assert not session.changes
    first = Recorder()
    assert session.apply(first).wait(TIMEOUT) is JobState.FINISHED, first.failure  # no changes
    assert session.overrides() is None  # the detected window and region save nothing
    detected = session.current_result()
    assert detected is not None and detected.summary["region"]["source"] != "drawn"
    start, end = detected.summary["exposure"]["start_s"], detected.summary["exposure"]["end_s"]

    session.set_roi(ROI)
    session.set_window((start, end - 3.0))
    session.set_setting("mass.smooth.segments", 40)
    assert session.changes.describe() == [
        "region drawn by hand",
        f"exposure window {start:.2f} to {end - 3.0:.2f} s",
        "smoothing segments 40",
    ]
    session.discard()
    assert not session.changes and session.roi_source == "none"

    session.set_roi(ROI)
    session.set_window((start, end - 3.0))
    session.set_setting("mass.smooth.segments", 40)
    recorder = Recorder()
    assert session.apply(recorder).wait(TIMEOUT) is JobState.FINISHED, recorder.failure
    assert not session.changes and len(session.store().ids()) == 2
    saved = session.overrides()
    assert saved is not None and saved.ir.roi is not None and saved.exposure.manual is not None
    assert saved.ir.roi.shape == ROI and saved.exposure.manual.end_s == end - 3.0
    assert saved.settings["mass.smooth.segments"].value == 40
    result = session.current_result()
    assert result is not None and result.summary["region"]["source"] == "drawn"
    assert result.recipe.mass.smooth.segments == 40

    # Back to the detected region and window: the saved ones are forgotten on apply.
    session.use_detected_roi()
    session.use_detected_window()
    assert session.roi_source == "detect"
    assert session.changes.describe() == [
        "back to the detected region",
        "back to the detected exposure window",
    ]
    assert session.apply(Recorder()).wait(TIMEOUT) is JobState.FINISHED
    saved = session.overrides()
    assert saved is not None and saved.ir.roi is None and saved.exposure.manual is None
    assert saved.settings["mass.smooth.segments"].value == 40  # untouched
    again = session.current_result()
    assert again is not None and again.summary["region"]["source"] != "drawn"
    assert again.summary["exposure"]["start_s"] == start


def test_the_recent_project_that_holds_a_run(
    session: Session, bundle_factory: BundleFactory, tmp_path: Path
) -> None:
    first = bundle_factory(run_id="2026-01-05_120000_SYN_A-01")
    other = bundle_factory(run_id="2026-01-05_130000_SYN_B-01")
    session.open_bundle(first)
    assert session.recent_project_for_run() is None
    session.create_project(tmp_path / "one")
    assert session.project is not None and session.run is not None
    session.project.add(session.run)
    session.create_project(tmp_path / "two")
    assert session.settings.recent_projects() == [tmp_path / "two", tmp_path / "one"]
    assert session.recent_project_for_run() == tmp_path / "one"
    session.open_bundle(other)
    assert session.recent_project_for_run() is None
