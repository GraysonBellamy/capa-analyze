"""The IR and Video workspaces, driven as a user would, offscreen."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("av")

from pytestqt.qtbot import QtBot

from capa_analyze.app.session import Session
from capa_analyze.app.settings import Settings
from capa_analyze.gui.main_window import MainWindow
from capa_analyze.gui.viewmodels.ir import CAVITY_MODES, MODE_HELP, OVERVIEW_MODES
from capa_analyze.gui.workspaces.ir import IrWorkspace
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


def _process(qtbot: QtBot, window: MainWindow) -> None:
    model = window.model
    before = model.mass_result()
    model.process()
    qtbot.waitUntil(
        lambda: model.job is not None and model.job.done and not model.busy(), timeout=WAIT_MS
    )

    def new_result() -> bool:
        now = model.mass_result()
        return now is not None and (before is None or now.rev_id != before.rev_id)

    qtbot.waitUntil(new_result, timeout=WAIT_MS)


def _offered(ir: IrWorkspace) -> dict[str, tuple[bool, str]]:
    """Each display mode: whether it can be picked, and its tooltip."""
    items = ir.mode.model()
    out = {}
    for i in range(ir.mode.count()):
        item = items.item(i)  # type: ignore[attr-defined]
        out[str(ir.mode.itemData(i))] = (item.isEnabled(), item.toolTip())
    return out


def test_ir_and_video_workspaces(
    qtbot: QtBot, window: MainWindow, bundle_factory: BundleFactory, tmp_path: Path
) -> None:
    """Exit test (synthetic): open, process, see temperature and budget, switch views and
    layers, scrub, see the detected region, and see the video follow."""
    bundle = bundle_factory(ir_frames=320, real_video=True)
    before = snapshot(bundle)
    assert window.open_bundle(bundle)
    qtbot.waitUntil(lambda: window.model.ir_ready, timeout=WAIT_MS)
    ir = window.ir
    window.tabs.setCurrentWidget(ir)
    # The layers are the region, the filter's preview, saturated pixels and cavity circles.
    assert set(ir.layer_boxes) == {"region", "filter", "saturated", "cavity"}
    assert not hasattr(ir, "resegment_button")
    # Before processing only counts and apparent temperature can be picked; the others
    # are greyed out and say why.
    offered = _offered(ir)
    assert offered["counts"][0] and offered["apparent"][0]
    for key in ("object", *OVERVIEW_MODES):
        assert offered[key] == (False, "Available once the run is processed."), key
    for key in CAVITY_MODES:
        assert not offered[key][0] and offered[key][1], key
    assert not ir.layer_boxes["cavity"].isEnabled()
    ir.mode.setCurrentIndex(ir.mode.findData("apparent"))
    assert ir.image._unit == "K (apparent)"

    window.model.create_project(tmp_path / "project")
    _process(qtbot, window)
    qtbot.waitUntil(lambda: ir.model.result is not None, timeout=WAIT_MS)
    assert ir.temperature.getPlotItem().listDataItems()
    assert ir.budget.getPlotItem().listDataItems()
    assert ir.curve.getPlotItem().listDataItems()
    # Plain names, in keys outside the plots: nothing covers the curves.
    names = [item.name() for item in ir.temperature.getPlotItem().listDataItems()]
    assert "Back-face temperature (IR)" in names and "TC back 1" not in names
    assert ir.temperature.getPlotItem().legend is None and ir.budget.getPlotItem().legend is None
    assert "Calibration" in ir.budget_key.text() and "Surroundings" in ir.budget_key.toolTip()
    offered = _offered(ir)
    assert all(
        enabled for key, (enabled, _) in offered.items() if key not in ("filter", *CAVITY_MODES)
    )
    assert not offered["filter"][0] and "Show map" in offered["filter"][1]
    # A plain synthetic scene has no cavity holder edge, so cavity modes stay disabled.
    for key in CAVITY_MODES:
        assert not offered[key][0] and "did not fit" in offered[key][1], key
    assert not ir.layer_boxes["cavity"].isEnabled()

    # Scrub to the middle of the exposure: the cursor follows on exposure time.
    ir.slider.setValue(200)
    frame = window.model.frame
    assert frame == int(window.model.timed_frames[200])
    origin = ir.model.result.summary["exposure_origin_run_s"]  # type: ignore[union-attr]
    t = window.model.frame_time_s(frame)
    assert t is not None and ir.time_cursor.lines[0].value() == pytest.approx(t - origin)
    # Dragged on the IR plots (exposure time), the shared cursor moves on run time.
    ir.time_cursor.moved.emit(t - origin - 2.0)
    assert window.model.cursor_s == pytest.approx(t - 2.0)
    window.model.set_frame(frame)
    assert window.model.cursor_s == pytest.approx(t)

    # Display modes.
    for key, unit in (("apparent", "K (apparent)"), ("object", "K"), ("variance", "K²")):
        ir.mode.setCurrentIndex(ir.mode.findData(key))
        assert ir.image._unit == unit, key
        # The prompt under the image names what it shows, not raw counts.
        assert "counts" not in ir.image.readout.text() and unit in ir.image.readout.text(), key
    obj = ir.model.image("object")
    assert obj is not None
    centre = obj.values[120, 160]
    result = ir.model.result
    assert result is not None and result.frames is not None
    truth_row = result.frames.filter(result.frames["frame"] == frame)
    assert centre == pytest.approx(truth_row["t_back_k"][0], abs=0.05)
    shares = ir.model.signal_shares(160, 120)
    assert (
        shares is not None and shares["object"] > 0.8 and sum(shares.values()) == pytest.approx(1)
    )

    # Layers: the region shows as an overlay.
    ir.mode.setCurrentIndex(ir.mode.findData("counts"))
    ir.layer_boxes["region"].setChecked(True)
    overlay = ir.image.overlay.image
    assert overlay is not None and overlay[..., 3].any()

    # The region shown is the one the processing detected (production's detector).
    roi = window.model.roi
    assert roi is not None and roi.cx == pytest.approx(159.5, abs=0.5)
    assert window.model.region_state() == "detected" and "detected" in ir.region_label.text()
    assert not ir.detect_button.isEnabled() and not ir.draw_button.isEnabled()
    # Dragging it is a change; Use detected region takes it back (nothing was saved).
    window.model.edit_roi(roi.model_copy(update={"cx": roi.cx + 5}))
    assert window.model.roi_source == "edited" and ir.detect_button.isEnabled()
    ir.detect_button.click()
    assert window.model.roi == roi and not window.model.changes

    # Video: the visible frame nearest the IR frame's time.
    video = window.video
    window.tabs.setCurrentWidget(video)
    window.model.set_frame(int(window.model.timed_frames[0]))
    qtbot.waitUntil(lambda: video.visible_frame is not None, timeout=WAIT_MS)
    assert "visible frame" in video.status.text()
    image = video.picture.image
    assert image is not None and image.shape == (48, 64, 3)
    assert np.isfinite(image.astype(float)).all()

    assert differences(before, snapshot(bundle)) == []


def test_video_opens_in_the_background(
    qtbot: QtBot, window: MainWindow, bundle_factory: BundleFactory
) -> None:
    """The Video tab switches at once and says the video is loading; the frame follows.
    A video that cannot be read says why instead of loading for ever."""
    assert window.open_bundle(bundle_factory(ir_frames=320, real_video=True))
    qtbot.waitUntil(lambda: window.model.ir_ready, timeout=WAIT_MS)
    video = window.video
    window.tabs.setCurrentWidget(video)
    assert window.tabs.currentWidget() is video
    assert video.loading and video.video_pages.currentWidget() is not video.graphics
    assert "Loading" in video.status.text() and video.visible_frame is None
    qtbot.waitUntil(lambda: video.visible_frame is not None, timeout=WAIT_MS)
    assert video.video_pages.currentWidget() is video.graphics
    assert "visible frame" in video.status.text()

    window.tabs.setCurrentWidget(window.review)
    assert window.open_bundle(bundle_factory(run_id="2026-01-06_120000_SYN_RO-02"))
    assert video.visible_frame is None
    window.tabs.setCurrentWidget(video)
    qtbot.waitUntil(lambda: not video.loading, timeout=WAIT_MS)
    assert "cannot be read as a video" in video.loading_label.text()
    assert video.loading_bar.isHidden() and video.visible_frame is None


def test_ir_modes_without_statistic_images(
    qtbot: QtBot, window: MainWindow, bundle_factory: BundleFactory, tmp_path: Path
) -> None:
    """A run processed with a region drawn by hand has no statistic images: those modes are
    greyed out with the reason. A mode the next run cannot show goes back to counts."""
    bundle = bundle_factory()
    assert window.open_bundle(bundle)
    qtbot.waitUntil(
        lambda: window.model.ir_ready and window.model.frame is not None, timeout=WAIT_MS
    )
    ir = window.ir
    window.tabs.setCurrentWidget(ir)
    window.model.create_project(tmp_path / "project")
    window.model.start_region()
    _process(qtbot, window)
    qtbot.waitUntil(lambda: ir.model.result is not None, timeout=WAIT_MS)

    offered = _offered(ir)
    assert offered["object"] == (True, MODE_HELP["object"])  # its description, no reason
    for key in OVERVIEW_MODES:
        enabled, why = offered[key]
        assert not enabled and "drawn by hand" in why, key
    ir.mode.setCurrentIndex(ir.mode.findData("object"))
    assert ir.image._unit == "K"

    # Another run, not processed: object temperature cannot be shown there, so the view
    # goes back to its counts instead of keeping the last run's image.
    window.tabs.setCurrentWidget(window.review)
    assert window.open_bundle(bundle_factory(run_id="2026-01-06_120000_SYN_RO-02"))
    qtbot.waitUntil(
        lambda: window.model.ir_ready and window.model.frame is not None, timeout=WAIT_MS
    )
    window.tabs.setCurrentWidget(ir)
    assert ir.current_mode() == "counts" and not _offered(ir)["object"][0]
    shown = ir.image.frame
    counts = window.model.counts()
    assert shown is not None and counts is not None and np.array_equal(shown, counts)


def test_one_frame_bar_with_keys_and_speed(qtbot: QtBot) -> None:
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QWidget

    from capa_analyze.gui.widgets.frame_bar import FrameBar

    tab = QWidget()
    qtbot.addWidget(tab)
    bar = FrameBar(tab)
    bar.install_keys(tab)
    bar.slider.setRange(0, 100)
    with qtbot.waitActive(tab):
        tab.show()
        tab.activateWindow()
    bar.prev_button.setFocus()  # focus anywhere on the tab
    QTest.keyClick(bar.prev_button, Qt.Key.Key_Right)
    QTest.keyClick(bar.prev_button, Qt.Key.Key_Right)
    QTest.keyClick(bar.prev_button, Qt.Key.Key_Left)
    assert bar.slider.value() == 1
    assert (
        bar.prev_button.accessibleName() == "Previous frame"
        and "arrow" in bar.next_button.toolTip()
    )
    bar.speed.setCurrentIndex(bar.speed.findText("Slow"))
    assert bar.frames_per_step() == 1
    bar._tick()
    assert bar.slider.value() == 2
    QTest.keyClick(bar.slider, Qt.Key.Key_Space)
    assert bar.play_button.isChecked() and bar.play_button.text() == "Pause"
    bar.play_button.setChecked(False)
