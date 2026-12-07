"""The IR workspace's Cavity page and consolidated cavity IR view, offscreen."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QStandardItemModel
from pytestqt.qtbot import QtBot

from capa_analyze.app.results import Result
from capa_analyze.app.session import Session
from capa_analyze.app.settings import Settings
from capa_analyze.bundle import Run
from capa_analyze.gui.main_window import MainWindow
from capa_analyze.gui.viewmodels.cavity import NO_RESULT, CavityModel
from capa_analyze.gui.viewmodels.ir import CAVITY_MODES
from capa_analyze.gui.viewmodels.run import RunModel
from capa_analyze.gui.widgets.cavity_panel import CavityPanel
from capa_analyze.pipeline.process import process_run
from capa_analyze.pipeline.recipe import resolve
from capa_analyze.pipeline.revision import Revision
from capa_analyze.project.project import Project
from capa_analyze.testing import BundleSpec, CavityScene, make_bundle


class FakeRun(QObject):
    """The few parts of the run model the page reads."""

    # The run model's signal names.
    runOpened = Signal()  # noqa: N815
    irReady = Signal()  # noqa: N815
    resultChanged = Signal()  # noqa: N815

    def __init__(self, result: Result | None) -> None:
        super().__init__()
        self.result = result
        self.session = SimpleNamespace(run=None)

    def mass_result(self) -> Result | None:
        return self.result


@pytest.fixture(scope="module")
def processed(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Revision]:
    root = tmp_path_factory.mktemp("cavity_page")
    spec = BundleSpec(
        cavity=CavityScene(), ir_scene="cavity", ir_start_s=4.0, ir_frames=440, ir_rate_hz=10.0
    )
    bundle_path = make_bundle(root / "run", spec)
    project_path = root / "project"
    project = Project.create(project_path)
    run = Run.open(bundle_path)
    project.add(run)
    recipe = resolve().with_settings(
        # The check fits on, so the page lists every check.
        {"ir.cavity.subpixels": 2, "ir.cavity.check_fits": True, "ir.uncertainty.method": "none"}
    )
    revisions = project.revisions(run.run_id)
    rev = process_run(
        run,
        recipe,
        revisions,
        project.products(run.run_id),
        threads=4,
    )
    revisions.accept(rev.rev_id, None)
    return bundle_path, project_path, rev


def _panel(qtbot: QtBot, result: Result | None) -> CavityPanel:
    panel = CavityPanel(CavityModel(cast(RunModel, FakeRun(result))))
    qtbot.addWidget(panel)
    return panel


def test_the_page_fills_from_a_processed_run(
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    processed: tuple[Path, Path, Revision],
) -> None:
    from capa_analyze.gui import links

    _, _, rev = processed
    panel = _panel(qtbot, Result(rev))
    assert panel.message.isHidden()
    assert "Insulation bore top edge" in panel.summary.text()
    assert "pedestal outer edge" in panel.summary.text()
    assert panel.panes.orientation() == Qt.Orientation.Vertical
    assert all(btn.isEnabled() for btn in panel.view_buttons.values())
    assert panel.zoom_button.isEnabled()

    # Clicking the IR view buttons emits the requested cavity mode and zoom signal.
    shown_modes: list[str] = []
    zooms: list[bool] = []
    opened: list[str] = []

    def opening(url: str) -> bool:
        opened.append(url)
        return True

    monkeypatch.setattr(links, "open_link", opening)
    panel.showImage.connect(shown_modes.append)
    panel.zoomCavity.connect(lambda: zooms.append(True))
    panel.view_buttons["residual"].click()
    panel.zoom_button.click()
    panel.nomenclature_button.click()
    assert shown_modes == ["cavity_residual"]
    assert zooms == [True]
    assert opened == [links.nomenclature()]

    names = {item.name() for item in panel.bands.getPlotItem().listDataItems()}
    assert {
        "Insulation bore wall, one level",
        "Pedestal bore wall, top",
        "Background, camera bands",
    } <= names
    assert len(panel.scan.getPlotItem().listDataItems()) == 1
    shown = {item.name() for item in panel.tsurr.getPlotItem().listDataItems()}
    assert "T_surr, the whole bore disc" in shown and not panel.tsurr.isHidden()
    items = [panel.checks.item(i, 0) for i in range(panel.checks.rowCount())]
    labels = [item.text() for item in items if item is not None]
    assert "Pedestal outer edge against rig entry" in labels
    assert "Free slant against camera's" in labels
    widest = max(panel.checks.fontMetrics().horizontalAdvance(label) for label in labels)
    assert panel.checks.columnWidth(0) >= widest

    # Double-clicking enlarges one plot to the full column and restores all panes again.
    panel.enlarge_plot(panel.bands)
    assert not panel.bands.isHidden()
    assert panel.tsurr.isHidden() and panel.scan.isHidden() and panel.checks.isHidden()
    panel.enlarge_plot(panel.bands)
    assert not panel.bands.isHidden() and not panel.tsurr.isHidden()
    assert not panel.scan.isHidden() and not panel.checks.isHidden()


def test_cavity_image_and_circles_show_on_the_main_ir_view(
    qtbot: QtBot, tmp_path: Path, processed: tuple[Path, Path, Revision]
) -> None:
    bundle_path, project_path, _ = processed
    session = Session(Settings(data_dir=tmp_path / "data", cache_dir=tmp_path / "cache"))
    window = MainWindow(session)
    qtbot.addWidget(window)
    window.show()
    window.model.open_project(project_path)
    assert window.open_bundle(bundle_path)
    qtbot.waitUntil(lambda: window.model.ir_ready, timeout=60_000)

    ir = window.ir
    window.tabs.setCurrentWidget(ir)
    ir.side_tabs.setCurrentWidget(ir.cavity_panel)

    # All three cavity image modes and the circles layer are available.
    mode_model = ir.mode.model()
    assert isinstance(mode_model, QStandardItemModel)
    for key in CAVITY_MODES:
        idx = ir.mode.findData(key)
        assert idx >= 0 and mode_model.item(idx).isEnabled()
    assert ir.layer_boxes["cavity"].isEnabled()
    assert not ir.layer_boxes["cavity"].isChecked()

    # Clicking Fit image switches the main IR view, turns on the 6 circles and shades outside mask.
    ir.cavity_panel.view_buttons["fit"].click()
    assert ir.current_mode() == "cavity_fit"
    assert ir.layer_boxes["cavity"].isChecked()
    assert len(ir.image._circles) == 6
    assert "Pedestal outer edge" in ir.cavity_legend.text()
    assert "Insulation bore top edge" in ir.cavity_legend.text()
    assert not ir.cavity_legend.isHidden()
    assert ir.image.frame is not None and ir.image.frame.shape == (240, 320)
    assert ir.image.overlay.image is not None and ir.image.overlay.image[..., 3].any()

    # Switching to Residual uses the bipolar scale centered on zero.
    ir.cavity_panel.view_buttons["residual"].click()
    assert ir.current_mode() == "cavity_residual"
    assert ir.image.title.text().startswith("Residual")
    assert ir.image._scale == "bipolar"
    lo, hi = ir.image.levels()
    assert lo == pytest.approx(-hi) and hi > 0

    # Switching back to raw counts keeps the fitted circles overlaid until unchecked.
    ir.mode.setCurrentIndex(ir.mode.findData("counts"))
    assert ir.current_mode() == "counts"
    assert len(ir.image._circles) == 6
    ir.layer_boxes["cavity"].setChecked(False)
    assert ir.image._circles == []
    assert ir.cavity_legend.isHidden()

    # Zoom focuses on the cavity fit window.
    win = ir.cavity_model.window()
    assert win is not None
    ir.cavity_panel.zoom_button.click()
    (x0, x1), (y0, y1) = ir.image.view.viewRange()
    assert x0 <= win[0] and x1 >= win[0] + win[2]
    assert y0 <= win[1] and y1 >= win[1] + win[3]


def test_the_page_says_why_it_is_empty(qtbot: QtBot) -> None:
    panel = _panel(qtbot, None)
    assert panel.message.text() == NO_RESULT
    assert panel.body.isHidden()


def test_each_check_reads_as_its_outcome(monkeypatch: pytest.MonkeyPatch) -> None:
    def check(
        name: str, value: float, limit: float, passed: bool, code: str, why: str = ""
    ) -> dict[str, Any]:
        return dict(
            name=name, value=value, limit=limit, passed=passed, code=code, unit="px", not_judged=why
        )

    checks = [
        check("r0_scan", 0.09, 0.02, True, "CAVITY_FIT_UNFINISHED", "flat"),
        check("r0_scan", 0.03, 0.02, False, "CAVITY_FIT_UNFINISHED"),
        # The scan is curved enough when its change is above the limit.
        check("r0_scan_flat", 4.07, 1.0, True, "CAVITY_OPENING_LOOSE"),
        check("r0_scan_flat", 0.43, 1.0, False, "CAVITY_OPENING_LOOSE"),
        check("slant", 0.18, 0.3, True, "CAVITY_SLANT"),
        # A check fit that never left the main fit's result checks nothing.
        check("slant", 0.0, 0.3, True, "CAVITY_SLANT", "did not move"),
    ]
    monkeypatch.setattr(
        CavityModel, "report", property(lambda self: SimpleNamespace(checks=checks))
    )
    model = CavityModel(cast(RunModel, FakeRun(None)))
    assert [row.outcome for row in model.checks()] == [
        "not judged: flat",
        "CAVITY_FIT_UNFINISHED",
        "passed",
        "CAVITY_OPENING_LOOSE",
        "passed",
        "not judged: did not move",
    ]
