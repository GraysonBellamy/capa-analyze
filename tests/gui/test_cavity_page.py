"""The IR workspace's Cavity page, offscreen."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QObject, Signal
from pytestqt.qtbot import QtBot

from capa_analyze.app.results import Result
from capa_analyze.bundle import Run
from capa_analyze.gui.viewmodels.cavity import NO_RESULT, CavityModel
from capa_analyze.gui.viewmodels.run import RunModel
from capa_analyze.gui.widgets.cavity_panel import CavityPanel
from capa_analyze.pipeline.process import process_run
from capa_analyze.pipeline.products import ProductStore
from capa_analyze.pipeline.recipe import resolve
from capa_analyze.pipeline.revision import Revision, RevisionStore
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


def _process(path: Path, root: Path, settings: dict[str, Any]) -> Revision:
    run = Run.open(path)
    recipe = resolve().with_settings(settings)
    return process_run(
        run,
        recipe,
        RevisionStore(root / run.run_id),
        ProductStore(root / run.run_id / "store"),
        threads=4,
    )


@pytest.fixture(scope="module")
def processed(tmp_path_factory: pytest.TempPathFactory) -> Revision:
    root = tmp_path_factory.mktemp("cavity_page")
    spec = BundleSpec(
        cavity=CavityScene(), ir_scene="cavity", ir_start_s=4.0, ir_frames=440, ir_rate_hz=10.0
    )
    path = make_bundle(root / "run", spec)
    return _process(
        path,
        root / "project",
        # The check fits on, so the page lists every check.
        {"ir.cavity.subpixels": 2, "ir.cavity.check_fits": True, "ir.uncertainty.method": "none"},
    )


def _panel(qtbot: QtBot, result: Result | None) -> CavityPanel:
    panel = CavityPanel(CavityModel(cast(RunModel, FakeRun(result))))
    qtbot.addWidget(panel)
    return panel


def test_the_page_fills_from_a_processed_run(qtbot: QtBot, processed: Revision) -> None:
    panel = _panel(qtbot, Result(processed))
    assert panel.message.isHidden()
    assert "Opening" in panel.summary.text() and "mm across" in panel.summary.text()
    # The opening, the bore's bottom, the cup floor, the holder's corner and edge, the anchor.
    assert len(panel._circles) == 6
    assert panel.image.frame is not None
    names = {item.name() for item in panel.bands.getPlotItem().listDataItems()}
    assert {"Wall, one level", "Holder bore, top", "Background, camera bands"} <= names
    assert len(panel.scan.getPlotItem().listDataItems()) == 1
    shown = {item.name() for item in panel.tsurr.getPlotItem().listDataItems()}
    assert "T_surr, the whole bore disc" in shown and not panel.tsurr.isHidden()
    items = [panel.checks.item(i, 0) for i in range(panel.checks.rowCount())]
    labels = [item.text() for item in items if item is not None]
    assert "Holder edge against the rig entry" in labels
    assert "Free slant against the camera's" in labels
    widest = max(panel.checks.fontMetrics().horizontalAdvance(label) for label in labels)
    assert panel.checks.columnWidth(0) >= widest
    panel.show_box.setCurrentIndex(panel.show_box.findData("residual"))
    assert panel.image.title.text().startswith("Residual")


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
