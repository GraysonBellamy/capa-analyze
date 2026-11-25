"""The Review workspace and the changes bar, driven as a user would, offscreen."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")

from pytestqt.qtbot import QtBot

from capa_analyze.app.session import Session
from capa_analyze.app.settings import Settings
from capa_analyze.core.geometry import EllipseRoi
from capa_analyze.gui.main_window import MainWindow
from capa_analyze.gui.widgets.addendum_dialog import AdditionDialog, AdditionInput
from capa_analyze.gui.widgets.roi_items import roi_to_state, state_to_roi
from capa_analyze.project import Project
from capa_analyze.testing import BundleSpec, field_counts
from capa_analyze.testing.snapshot import differences, snapshot
from tests.conftest import BundleFactory

WAIT_MS = 120_000


@pytest.fixture
def window(qtbot: QtBot, tmp_path: Path) -> MainWindow:
    session = Session(Settings(data_dir=tmp_path / "user/data", cache_dir=tmp_path / "user/cache"))
    win = MainWindow(session)
    qtbot.addWidget(win)
    win.show()
    return win


def _open(qtbot: QtBot, window: MainWindow, bundle: Path) -> None:
    assert window.open_bundle(bundle)
    qtbot.waitUntil(
        lambda: window.model.ir_ready and window.model.frame is not None, timeout=WAIT_MS
    )


def _no_region_item(window: MainWindow) -> bool:
    """True when the IR image shows no region (a call, so mypy keeps no narrowing)."""
    return window.ir.image.roi_item is None


def _process(
    qtbot: QtBot, window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Press Process this run (a project is made on the way) and wait."""
    monkeypatch.setattr(window, "ask_project_folder", lambda: tmp_path / "project")
    errors: list[str] = []
    monkeypatch.setattr(window, "show_error", lambda title, message: errors.append(message))
    model = window.model
    before = model.session.current_revision() if model.has_project() else None
    # Process this run: the bar's before a result, Review's afterwards.
    bar = window.changes
    (bar.apply_button if bar.isVisible() else window.review.process_button).click()
    qtbot.waitUntil(
        lambda: model.job is not None and model.job.done and not model.busy(), timeout=WAIT_MS
    )
    qtbot.waitUntil(
        lambda: (
            (rev := model.session.current_revision()) is not None
            and (before is None or rev.rev_id != before.rev_id)
        ),
        timeout=WAIT_MS,
    )
    assert errors == []


def test_roi_state_round_trip() -> None:
    roi = EllipseRoi(cx=101.3, cy=77.8, a=33.5, b=12.25, theta_rad=0.6)
    state = roi_to_state(roi)
    back = state_to_roi(state["pos"], state["size"], state["angle"])
    for name in ("cx", "cy", "a", "b", "theta_rad"):
        assert getattr(back, name) == pytest.approx(getattr(roi, name), abs=1e-9)


def test_open_shows_facts_mass_and_offers_to_process(
    qtbot: QtBot, window: MainWindow, bundle: Path
) -> None:
    _open(qtbot, window, bundle)
    review = window.review
    assert window.pages.currentWidget() is window.main_page
    assert window.tabs.currentWidget() is review
    text = review.facts.text.toPlainText()
    assert bundle.name in text and "sealed, completed" in text
    assert "40 in the file, 40 with a clock row" in text
    assert not review.facts.banner.isVisible()
    x, _ = review.plots.mass_curve.getData()
    assert x is not None and x.size > 1000
    # The whole run is in view, from 0 s.
    left, right = review.plots.mass.viewRange()[0]
    assert left <= 0.0 and 60.0 <= right < 62.0
    assert len(review.plots._decorations) > 7
    assert not review.plots.result_widget.isVisible()  # no result yet
    assert review.result_label.text() == "Not processed yet."
    # One Process button for the open run: the bar's; Review offers it again once processed.
    assert review.process_button.isHidden()
    assert not review.export_button.isEnabled()
    # Review edits nothing: no image, no region.
    assert not hasattr(review, "image") and not hasattr(review, "apply_button")
    # The bar above the tabs offers to process the new run.
    bar = window.changes
    assert bar.isVisible() and "Not processed yet" in bar.label.text()
    assert bar.apply_button.text() == "Process this run" and not bar.discard_button.isVisible()
    # Raw is said on screen.
    assert "raw" in review.plots.mass.getAxis("left").labelText
    # The frame itself is on the IR tab, raw and uncalibrated.
    window.tabs.setCurrentWidget(window.ir)
    frame = window.ir.image.frame
    assert frame is not None and np.array_equal(frame, field_counts(BundleSpec(), 0))
    assert "uncalibrated" in window.ir.image.title.text()


def test_scrub_and_the_shared_cursor(qtbot: QtBot, window: MainWindow, bundle: Path) -> None:
    _open(qtbot, window, bundle)
    review, ir, model = window.review, window.ir, window.model
    window.tabs.setCurrentWidget(ir)
    ir.slider.setValue(17)
    assert model.frame == 17
    shown = ir.image.frame
    assert shown is not None and np.array_equal(shown, field_counts(BundleSpec(), 17))
    assert ir.time_label.text() == "t = 17.700 s"
    assert review.plots.cursor_s() == pytest.approx(17.7)
    ir.next_button.click()
    assert model.frame == 18
    # Dragging the cursor on the Review plots moves the frame to the nearest timed frame.
    line = review.plots.time_cursor.lines[0]
    line.setValue(19.04)
    review.plots.time_cursor._dragged(line)
    # The line is on all three plots: mass, mass loss rate and the result.
    assert len(review.plots.time_cursor.lines) == 3
    assert model.frame == 30
    assert ir.slider.value() == 30
    ir.frame_box.setValue(5)
    assert model.frame == 5 and ir.time_label.text() == "t = 16.500 s"


def test_colour_scale_follows_frames_unless_kept(
    qtbot: QtBot, window: MainWindow, bundle_factory: BundleFactory
) -> None:
    _open(qtbot, window, bundle_factory(ir_scene="pattern"))
    ir = window.ir
    window.tabs.setCurrentWidget(ir)
    first = ir.image.levels()
    ir.slider.setValue(39)  # the synthetic field is 117 counts warmer here
    assert ir.image.levels()[0] == pytest.approx(first[0] + 117, abs=1)
    ir.image.keep_levels.setChecked(True)
    ir.image.image.setLevels((7000.0, 7500.0))
    ir.slider.setValue(5)
    assert ir.image.levels() == (7000.0, 7500.0)
    ir.image.fit_button.click()
    assert ir.image.levels()[0] == pytest.approx(first[0] + 15, abs=1)


def test_draw_a_region_with_undo_redo_and_discard(
    qtbot: QtBot, window: MainWindow, bundle: Path
) -> None:
    _open(qtbot, window, bundle)
    ir, model, bar = window.ir, window.model, window.changes
    window.tabs.setCurrentWidget(ir)
    # Nothing processed and nothing drawn: no region yet, it is detected when processed.
    assert model.roi_source == "none" and _no_region_item(window)
    assert "detected when the run is processed" in ir.region_label.text()
    assert ir.draw_button.isEnabled() and not ir.detect_button.isEnabled()
    ir.draw_button.click()
    start = model.roi
    assert start is not None and model.roi_source == "edited"
    assert "region drawn by hand" in bar.label.text() and bar.discard_button.isVisible()
    item = ir.image.roi_item
    assert item is not None
    pos = item.pos()
    item.setPos([pos.x() + 10, pos.y() - 4])  # a drag of the centre
    moved = model.roi
    assert moved is not None and (moved.cx, moved.cy) == pytest.approx(
        (start.cx + 10, start.cy - 4)
    )
    assert f"centre ({moved.cx:.1f}, {moved.cy:.1f})" in ir.region_label.text()
    item.setAngle(30.0, center=[0.5, 0.5])  # the rotate handle
    turned = model.roi
    assert turned is not None and math.degrees(turned.theta_rad) == pytest.approx(30.0)
    assert ir.undo_button.isEnabled()
    ir.undo_button.click()
    assert model.roi == moved
    ir.undo_button.click()
    assert model.roi == start
    assert item.region().cx == pytest.approx(start.cx)
    ir.redo_button.click()
    assert model.roi == moved
    ir.detect_button.click()  # back to the detected region: nothing is saved, so no change
    assert model.roi_source == "none" and not model.changes
    ir.undo_button.click()
    assert model.roi == moved
    # Discard forgets the drawn region; the bar goes back to offering Process.
    bar.discard_button.click()
    assert model.roi_source == "none" and not model.changes and _no_region_item(window)
    assert bar.apply_button.text() == "Process this run" and not ir.undo_button.isEnabled()


def test_process_and_export_leave_the_bundle_unchanged(
    qtbot: QtBot, window: MainWindow, bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = snapshot(bundle)
    _open(qtbot, window, bundle)
    review = window.review
    _process(qtbot, window, tmp_path, monkeypatch)
    qtbot.waitUntil(lambda: "Processed" in review.result_label.text(), timeout=WAIT_MS)
    assert "Peak MLR" in review.result_label.text()
    assert "Region detected; 40 frames" in review.result_label.text()
    x, _ = review.plots.result_curve.getData()
    assert x is not None and x.size == 40
    assert review.plots.result_widget.isVisible() and review.plots.mlr_widget.isVisible()
    assert review.plots.result.viewRange()[0] == pytest.approx(review.plots.mass.viewRange()[0])
    assert review.process_button.text() == "Process this run again"
    assert review.export_button.isEnabled()
    assert not window.changes.isVisible()  # processed and nothing pending
    # Processing with the detected region saves no decision.
    project = Project.open(tmp_path / "project")
    assert project.overrides.load(window.model.session.run.run_id)[0] is None  # type: ignore[union-attr]

    # Export opens the Export tab with this run chosen: one way to export.
    review.export_button.click()
    exports = window.exports
    assert window.tabs.currentWidget() is exports
    target = exports.target()
    assert target is not None and target.kind == "run"
    out = tmp_path / "exports"
    exports.folder.setText(str(out))
    exports.set_chosen(data=["results"], formats=["excel", "csv"], also=[])
    exports.start_export()
    qtbot.waitUntil(lambda: not window.export_model.busy, timeout=WAIT_MS)
    qtbot.waitUntil(lambda: "Wrote" in exports.status.text(), timeout=10_000)
    assert not exports.show_folder_button.isHidden()  # Show in folder, once written
    names = [p.name for p in out.iterdir()]
    assert any(n.endswith("_detailed.csv") for n in names) and any(
        n.endswith(".xlsx") for n in names
    )

    window.close()
    assert differences(before, snapshot(bundle)) == []


def test_changes_from_two_tabs_apply_together(
    qtbot: QtBot, window: MainWindow, bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _open(qtbot, window, bundle)
    model, bar, mass, ir = window.model, window.changes, window.mass, window.ir
    _process(qtbot, window, tmp_path, monkeypatch)
    store = model.session.store()
    first = store.current()
    detected = model.roi
    assert detected is not None and model.region_state() == "detected"

    # A region edit on the IR tab and a window edit on the Mass & MLR tab.
    window.tabs.setCurrentWidget(ir)
    edited = detected.model_copy(update={"a": detected.a - 2.0})
    ir.image.set_roi(edited)
    ir.image.roiEdited.emit(edited)
    window.tabs.setCurrentWidget(mass)
    assert mass.view is not None
    end = mass.view.window[1] - 3.0
    mass.end_box.setValue(end)
    assert "Set by hand, not applied" in mass.window_state.text()
    assert bar.isVisible()
    assert "region drawn by hand" in bar.label.text() and "exposure window" in bar.label.text()

    # One Apply saves both and makes one revision.
    bar.apply_button.click()
    qtbot.waitUntil(
        lambda: model.job is not None and model.job.done and not model.busy(), timeout=WAIT_MS
    )
    qtbot.waitUntil(lambda: store.current() != first, timeout=WAIT_MS)
    assert len(store.ids()) == 2 and not model.changes and not bar.isVisible()
    saved = model.session.overrides()
    assert saved is not None and saved.ir.roi is not None and saved.exposure.manual is not None
    assert saved.ir.roi.shape == edited
    assert saved.exposure.manual.end_s == pytest.approx(end, abs=0.01)
    assert model.region_state() == "drawn by hand"

    # A change that is discarded leaves the controls as they were.
    segments = mass.segments_box.value()
    mass.segments_box.setValue(segments + 5)
    assert model.changes.settings == {"mass.smooth.segments": segments + 5}
    assert "smoothing segments" in bar.label.text()
    bar.discard_button.click()
    assert not model.changes and mass.segments_box.value() == segments


def test_cancel_from_the_status_bar(
    qtbot: QtBot, window: MainWindow, bundle_factory: BundleFactory, tmp_path: Path
) -> None:
    _open(qtbot, window, bundle_factory(ir_frames=300))
    model = window.model
    model.create_project(tmp_path / "project")
    model.apply(block=1)
    window.jobs.cancel_button.click()
    qtbot.waitUntil(lambda: model.job is not None and model.job.done, timeout=WAIT_MS)
    assert model.job is not None and model.job.state == "cancelled"
    assert model.result() is None
    # The panel hides when the cancellation reaches the window, just after the job is done.
    qtbot.waitUntil(lambda: not window.jobs.isVisible(), timeout=WAIT_MS)


def test_unusual_runs_are_marked(
    qtbot: QtBot,
    window: MainWindow,
    bundle_factory: BundleFactory,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _open(qtbot, window, bundle_factory(sealed=False))
    review = window.review
    assert review.facts.banner.isVisible()
    assert "not sealed" in review.facts.banner.text()
    assert not review.process_button.isEnabled()
    assert not window.changes.isVisible()
    assert "BUNDLE_NOT_SEALED" in review.facts.text.toPlainText()

    warnings: list[str] = []
    monkeypatch.setattr(
        "capa_analyze.gui.main_window.QMessageBox.warning",
        lambda *args: warnings.append(str(args[2])),
    )
    assert not window.open_bundle(tmp_path / "not a bundle")
    assert warnings and "not a CAPA run bundle" in warnings[0]


def _accepted(dialog: AdditionDialog) -> AdditionInput | None:
    return dialog.result_input


def test_add_photos_masses_and_notes_after_the_test(
    qtbot: QtBot,
    window: MainWindow,
    bundle_factory: BundleFactory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle = bundle_factory(extra_file=True)
    before = snapshot(bundle)
    _open(qtbot, window, bundle)
    review = window.review
    assert review.facts.add_button.isEnabled()
    assert "photos/after.jpg" in review.facts.text.toPlainText()

    photo = tmp_path / "phone" / "back face.jpg"
    photo.parent.mkdir()
    photo.write_bytes(b"\xff\xd8 photo")
    dialog = AdditionDialog(window.model.adoptable())
    qtbot.addWidget(dialog)
    dialog.reason.setText("post-test photos and residue")
    dialog.add_files([photo])
    dialog.add_measurement_row("residue mass", "4.1234", "g", "0.0002")
    dialog.add_note_row("312", "flaming ignition")
    dialog.add_note_row("", "char cracked in the middle")
    dialog.add_measurement_row("broken", "four", "g")
    dialog.accept()
    assert dialog.result_input is None and "not a number" in dialog.error.text()
    dialog.measurements.removeRow(1)
    dialog.accept()
    value = _accepted(dialog)
    assert value is not None and value.adopt == ["photos/after.jpg"]
    assert value.measurements[0].value == 4.1234 and value.observations[0].run_time_s == 312.0

    monkeypatch.setattr(review, "ask_addition", lambda adoptable: value)
    shown: list[str] = []
    monkeypatch.setattr(review, "show_info", lambda title, message: shown.append(message))
    review.facts.add_button.click()
    assert shown and "addenda/" in shown[0]
    text = review.facts.text.toPlainText()
    assert "Added after the run" in text and "residue mass: 4.1234 ± 0.0002 g" in text
    assert "at 312 s: flaming ignition" in text
    assert "BUNDLE_EXTRA_FILES" not in text  # the photo is now covered by the addition's seal

    window.close()
    changes = differences(before, snapshot(bundle))
    assert changes and all(c.startswith("added addenda") for c in changes)


def test_progress_in_bytes_of_a_large_file(qtbot: QtBot) -> None:
    from capa_analyze.gui.jobs import QtJobObserver
    from capa_analyze.gui.widgets.job_panel import JobPanel

    panel = JobPanel()
    qtbot.addWidget(panel)
    observer = QtJobObserver()
    observer.progress.connect(panel.progress)
    observer.job_progress(7_477_482_710, 14_954_965_420, "Reading the IR frame index")
    assert panel.bar.value() == 500
    assert panel.label.text() == "Reading the IR frame index"


def test_show_menu_controls_what_the_plots_show(
    qtbot: QtBot, window: MainWindow, bundle_factory: BundleFactory
) -> None:
    _open(qtbot, window, bundle_factory(balance_spikes=(10.0, 30.0), clock_gap=True))
    plots = window.review.plots
    for plot in (plots.mass, plots.result):
        menu = plot.getViewBox().menu
        show = next(a.menu() for a in menu.actions() if a.text() == "Show")
        assert [a.text() for a in show.actions()] == [
            "Method steps",
            "Contact switch closure",
            "Balance spikes (2)",
            "IR clock gaps",
        ]
    # Balance spikes are hidden by default; the values themselves are untouched.
    _, y = plots.mass_curve.getData()
    assert y is not None and float(np.nanmax(y)) < 200
    plots.layer_actions["spikes"].trigger()
    _, y = plots.mass_curve.getData()
    assert y is not None and float(np.nanmax(y)) > 400
    # Layers hide and show their marks.
    by_layer: dict[str, list[bool]] = {}
    for _, item, layer in plots._decorations:
        by_layer.setdefault(layer, []).append(item.isVisible())
    assert all(by_layer["steps"]) and all(by_layer["contact"])
    assert len(by_layer["gaps"]) == 2 and not any(by_layer["gaps"])
    plots.layer_actions["gaps"].trigger()
    plots.layer_actions["steps"].trigger()
    states = {layer: item.isVisible() for _, item, layer in plots._decorations}
    assert states["gaps"] and not states["steps"] and states["contact"]


def test_gaps_in_the_frame_readout_and_the_result_curve(
    qtbot: QtBot,
    window: MainWindow,
    bundle_factory: BundleFactory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _open(qtbot, window, bundle_factory(clock_gap=True))
    ir, review = window.ir, window.review
    window.tabs.setCurrentWidget(ir)
    ir.slider.setValue(20)  # the first frame after the 1.5 s gap
    assert "1.60 s after the previous frame: shutter recalibration" in ir.time_label.text()
    ir.slider.setValue(21)
    assert "after the previous frame" not in ir.time_label.text()

    _process(qtbot, window, tmp_path, monkeypatch)
    window.tabs.setCurrentWidget(review)
    qtbot.waitUntil(review.plots.result_widget.isVisible, timeout=WAIT_MS)
    x, y = review.plots.result_curve.getData()
    assert x is not None and y is not None
    breaks = np.flatnonzero(np.isnan(y))
    assert any(x[b] == pytest.approx(17.9) for b in breaks)


def test_pack_the_ir_file_from_the_review_workspace(
    qtbot: QtBot, window: MainWindow, bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = (bundle / "video/ir_cam0.csq").read_bytes()
    _open(qtbot, window, bundle)
    review, model = window.review, window.model
    ended: list[tuple[str, str]] = []
    model.jobEnded.connect(lambda state, message: ended.append((state, message)))
    monkeypatch.setattr(review, "ask_pack", lambda: False)
    review.request_pack()
    assert model.job is None or model.job.done  # declined: nothing started
    monkeypatch.setattr(review, "ask_pack", lambda: True)
    window.pack_action.trigger()
    qtbot.waitUntil(lambda: bool(ended), timeout=WAIT_MS)
    assert ended[0][0] == "finished" and "match the seal" in ended[0][1]
    assert (bundle / "video/ir_cam0.irpack.h5").is_file() and (bundle / "repack.json").is_file()
    assert (bundle / "video/ir_cam0.csq").read_bytes() == original  # no replace in the app
    errors: list[str] = []
    monkeypatch.setattr(review, "show_error", lambda title, message: errors.append(message))
    review.request_pack()
    assert errors and "already packed" in errors[0]


def test_a_later_window_picks_up_the_project_that_holds_the_run(
    qtbot: QtBot, window: MainWindow, bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _open(qtbot, window, bundle)
    _process(qtbot, window, tmp_path, monkeypatch)
    project = tmp_path / "project"
    settings = window.model.session.settings
    run_id = window.model.session.run.run_id  # type: ignore[union-attr]
    assert settings.recent_projects() == [project]
    assert window.windowTitle() == f"{run_id} — project — CAPA Analyzer"

    later = MainWindow(Session(settings))  # another day, the same user
    qtbot.addWidget(later)
    later.show()
    assert later.open_bundle(bundle)
    opened = later.model.session.project
    assert opened is not None and opened.root == project
    assert later.windowTitle() == f"{run_id} — project — CAPA Analyzer"
    assert later.tabs.isTabEnabled(later.tabs.indexOf(later.compare))
    assert later.model.has_result() and not later.changes.isVisible()
    later._fill_recent_projects()
    assert [a.text() for a in later.recent_menu.actions()] == [f"project    {project}"]
    later.close()


def test_processing_offers_the_last_project_and_refuses_one_inside_it(
    qtbot: QtBot,
    window: MainWindow,
    bundle_factory: BundleFactory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    campaign = tmp_path / "campaign"
    Project.create(campaign)
    window.model.session.settings.remember_project(campaign)
    _open(qtbot, window, bundle_factory(run_id="2026-01-05_130000_SYN_B-01"))
    assert not window.model.has_project()  # the campaign does not hold this run yet
    errors: list[str] = []
    monkeypatch.setattr(window, "show_error", lambda title, message: errors.append(message))

    monkeypatch.setattr(window, "ask_which_project", lambda: ("create", campaign / "capa-analysis"))
    window.apply_changes()
    assert errors and "inside the project" in errors[0]
    assert not window.model.has_project() and not (campaign / "capa-analysis").exists()

    monkeypatch.setattr(window, "ask_which_project", lambda: ("open", campaign))
    window.apply_changes()
    opened = window.model.session.project
    assert opened is not None and opened.root == campaign
    assert "campaign" in window.windowTitle()
    qtbot.waitUntil(
        lambda: window.model.job is not None and window.model.job.done and not window.model.busy(),
        timeout=WAIT_MS,
    )
    assert window.model.session.run is not None
    assert window.model.session.run.run_id in Project.open(campaign).config.runs


def test_closing_while_a_job_runs_asks_first(
    qtbot: QtBot,
    window: MainWindow,
    bundle_factory: BundleFactory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _open(qtbot, window, bundle_factory(ir_frames=300))
    model = window.model
    model.create_project(tmp_path / "project")
    model.apply(block=1)
    asked: list[str] = []
    answers = [False, True]

    def answer(title: str) -> bool:
        asked.append(title)
        return answers.pop(0)

    monkeypatch.setattr(window, "ask_quit_while_running", answer)
    window.close()
    if asked:  # the job was still running: the window stays open
        assert asked[0].startswith("Processing") and window.isVisible()
        window.close()
    assert not window.isVisible()
    qtbot.waitUntil(lambda: model.job is not None and model.job.done, timeout=WAIT_MS)


def test_closing_or_discarding_several_changes_asks_first(
    qtbot: QtBot, window: MainWindow, bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _open(qtbot, window, bundle)
    model, mass = window.model, window.mass
    mass.segments_box.setValue(mass.segments_box.value() + 5)
    model.set_window((10.0, 20.0))
    assert len(model.changes.describe()) == 2

    # Closing asks; going back keeps the window and the changes.
    quit_answers = [False, True]
    asked_quit: list[list[str]] = []

    def quit_answer(run_id: str, changes: list[str]) -> bool:
        asked_quit.append(changes)
        return quit_answers.pop(0)

    monkeypatch.setattr(window, "ask_quit_with_changes", quit_answer)
    window.close()
    assert asked_quit and window.isVisible() and model.changes

    # Discard asks when it would drop more than one change; keeping them keeps them.
    discard_answers = [False, True]
    monkeypatch.setattr(window, "ask_discard", lambda changes: discard_answers.pop(0))
    window.changes.discard_button.click()
    assert len(model.changes.describe()) == 2
    window.changes.discard_button.click()
    assert not model.changes

    # With nothing pending, closing does not ask.
    window.close()
    assert len(asked_quit) == 1 and not window.isVisible()


def test_no_axis_rescales_itself_and_mlr_is_in_kg_per_m2_s(
    qtbot: QtBot, window: MainWindow, bundle: Path
) -> None:
    import pyqtgraph as pg

    from capa_analyze.gui.viewmodels.compare import QUANTITIES

    _open(qtbot, window, bundle)
    window.tabs.setCurrentWidget(window.channels)
    axes = [
        item
        for view in window.findChildren(pg.GraphicsView)
        for item in view.scene().items()
        if isinstance(item, pg.AxisItem)
    ]
    assert len(axes) > 20
    assert not [a.labelText for a in axes if a.autoSIPrefix]
    titles = {a.labelText for a in axes if a.labelText}
    assert "MLR (kg/m²/s)" in titles and not [t for t in titles if "g/m²/s" in t and "kg" not in t]
    assert not [t for t in titles if not t[:1].isupper()]
    assert ("mlr", "MLR (kg/m²/s)", "mlr", "mlr_sem", 1.0) in QUANTITIES


def test_one_findings_list_holds_the_recording_and_the_result(
    qtbot: QtBot, window: MainWindow, bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _open(qtbot, window, bundle)
    review = window.review
    text = review.facts.text.toPlainText()
    assert "Findings" in text and "Processing checks more" in text
    _process(qtbot, window, tmp_path, monkeypatch)
    findings = window.model.result_findings()
    assert findings  # the synthetic run's dry mass comes from the bundle: a warning
    text = review.facts.text.toPlainText()
    assert "None." not in text and "Processing checks more" not in text
    for q in findings:
        assert q["message"] in text
    # The sentence comes first, the code after it.
    first = findings[0]
    assert text.index(first["message"]) < text.index(first["code"])
    worst = "warning" if any(q["severity"] == "warning" for q in findings) else "info"
    assert f"Worst finding: {worst}" in review.result_label.text()
    assert "see Findings" in review.result_label.text()


def test_the_region_moves_from_the_keyboard(qtbot: QtBot, window: MainWindow, bundle: Path) -> None:
    from capa_analyze.gui import colours

    _open(qtbot, window, bundle)
    ir, model = window.ir, window.model
    window.tabs.setCurrentWidget(ir)
    ir.draw_button.click()
    start = model.roi
    assert start is not None and not ir.region_hint.isHidden()
    ir.nudge_region(10, 0)
    ir.nudge_region(0, -1)
    moved = model.roi
    assert moved is not None and (moved.cx, moved.cy) == pytest.approx(
        (start.cx + 10, start.cy - 1)
    )
    window.model.undo_stack.undo()  # a nudge is undone like a drag
    assert model.roi is not None and model.roi.cy == pytest.approx(start.cy)
    # State colours come from one table with a light and a dark set.
    assert set(colours.STATES) == {"error", "warning", "quiet"}
    assert colours.state("error") in colours.STATES["error"]


def test_the_time_line_says_run_and_exposure_time(
    qtbot: QtBot, window: MainWindow, bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _open(qtbot, window, bundle)
    model = window.model
    assert model.time_text(21.9) == "run 21.9 s"  # not processed: run time only
    _process(qtbot, window, tmp_path, monkeypatch)
    origin = model.exposure_origin_s()
    assert origin is not None
    assert model.time_text(origin + 5.0) == f"run {origin + 5.0:.1f} s · exposure 5.0 s"
    model.set_time(origin + 5.0)
    label = window.mass.time_cursor.lines[0].childItems()
    texts = [c.toPlainText() for c in label if hasattr(c, "toPlainText")]
    assert any("exposure 5.0 s" in t for t in texts), texts


def test_one_temperature_unit_for_the_whole_app(
    qtbot: QtBot, window: MainWindow, bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from capa_analyze.gui.units import TEMPERATURE

    _open(qtbot, window, bundle)
    _process(qtbot, window, tmp_path, monkeypatch)
    plots = window.review.plots
    _, kelvin = plots.result_curve.getData()
    assert "(K)" in plots.result.getAxis("left").labelText
    window.unit_actions[False].trigger()  # View, Temperatures, in °C
    assert TEMPERATURE.symbol == "°C" and window.channels.celsius.isChecked()
    _, celsius = plots.result_curve.getData()
    assert kelvin is not None and celsius is not None
    assert np.nanmax(celsius) == pytest.approx(np.nanmax(kelvin) - 273.15)
    assert "(°C)" in plots.result.getAxis("left").labelText
    assert "°C" in window.review.result_label.text()
    assert "(°C)" in window.ir.temperature.getPlotItem().getAxis("left").labelText
    window.channels.kelvin.setChecked(True)  # the Channels switch sets it for every tab
    assert TEMPERATURE.symbol == "K" and window.unit_actions[True].isChecked()
