"""The IR workspace's filter panel, driven as a user would, offscreen."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")

from pytestqt.qtbot import QtBot

from capa_analyze.app.session import Session
from capa_analyze.app.settings import Settings
from capa_analyze.gui.main_window import MainWindow
from tests.conftest import BundleFactory

WAIT_MS = 120_000


@pytest.fixture
def window(qtbot: QtBot, tmp_path: Path) -> MainWindow:
    session = Session(Settings(data_dir=tmp_path / "user/data", cache_dir=tmp_path / "user/cache"))
    win = MainWindow(session)
    qtbot.addWidget(win)
    win.show()
    return win


def _wait_processed(qtbot: QtBot, window: MainWindow, before: str | None) -> None:
    model = window.model
    qtbot.waitUntil(
        lambda: model.job is not None and model.job.done and not model.busy(), timeout=WAIT_MS
    )
    qtbot.waitUntil(
        lambda: (r := model.mass_result()) is not None and r.rev_id != before, timeout=WAIT_MS
    )


def test_filter_panel(
    qtbot: QtBot,
    window: MainWindow,
    bundle_factory: BundleFactory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle = bundle_factory(ir_frames=320)
    assert window.open_bundle(bundle)
    qtbot.waitUntil(lambda: window.model.ir_ready, timeout=WAIT_MS)
    ir = window.ir
    window.tabs.setCurrentWidget(ir)
    ir.side_tabs.setCurrentWidget(ir.filter_panel)
    panel, fm = ir.filter_panel, ir.filter_model
    titles = {panel.choice.itemText(i) for i in range(panel.choice.count())}
    assert titles == {"Whole circle", "Bonded region"}
    assert fm.name == "whole_circle"
    qtbot.waitUntil(lambda: "Every pixel" in panel.status.text(), timeout=WAIT_MS)

    window.model.create_project(tmp_path / "project")
    window.model.process()
    _wait_processed(qtbot, window, None)
    assert fm.can_preview

    # Choosing the bonded region is a change; its preview shows before anything is applied.
    panel.choice.setCurrentIndex(panel.choice.findData("bonded_region"))
    panel.choice.activated.emit(panel.choice.currentIndex())
    assert window.model.changes.settings == {"ir.filter.name": "bonded_region"}
    assert "filter bonded_region" in window.changes.label.text()
    qtbot.waitUntil(lambda: "Preview: the region keeps" in panel.status.text(), timeout=WAIT_MS)
    region, circle = fm.region(), fm.circle()
    assert region is not None and circle is not None and 0 < region.sum() < circle.sum()
    kept = region.sum()
    # A wider margin, as the slider would set it: the region shrinks in the preview.
    fm.set_value("margin", "guard_mm", 6.0)
    assert window.model.changes.settings["ir.filter.changes.margin.guard_mm"] == 6.0
    assert "filter: margin, guard mm 6.0" in window.model.changes.describe()
    smaller = fm.region()
    assert smaller is not None and smaller.sum() < kept
    preview = fm.preview_temperature()
    assert preview is not None and np.isfinite(preview[1]).any()
    # The Filter layer: the image in grey, a legend naming each step's colour and share,
    # and a reason for each pixel under the pointer.
    qtbot.waitUntil(ir.legend.isVisible, timeout=WAIT_MS)
    assert str(ir.image._scale) == "grey"
    assert "Bonded region" in ir.legend.title.text() and "not applied" in ir.legend.title.text()
    chips = [w.text() for w in ir.legend.chips.findChildren(type(ir.legend.title))]
    assert any(t.startswith("Kept:") for t in chips)
    assert any("Ring comparison" in t for t in chips)
    region = fm.region()
    assert region is not None
    rows, cols = np.nonzero(region)
    assert fm.explain(int(rows[0]), int(cols[0])) == (
        "kept: counts toward the back-face temperature"
    )
    circle = fm.circle()
    assert circle is not None
    edge = np.argwhere(circle & ~region)[0]
    why = fm.explain(int(edge[0]), int(edge[1]))
    assert why is not None and why.startswith(("trimmed", "removed"))
    ir.image.readout.setText("x")
    ir._pointed(int(cols[0]) * 2, int(rows[0]) * 2)
    assert "kept" in ir.image.readout.text()
    # A step's map on the image: its own scale, its limits marked and worded.
    ir.show_map("ring_deviation")
    assert ir.current_mode() == "filter" and ir.image._unit == "K"
    assert "Ring comparison" in ir.image.title.text()
    assert [round(v) for v, _ in ((m.value(), 0) for m in ir.image._marks)] == [-10, 10]
    assert "below −10 K" in ir.legend.hint.text()
    ir.mode.setCurrentIndex(ir.mode.findData("counts"))
    assert str(ir.image._scale) == "grey" and not ir.image._marks
    ir.layer_boxes["filter"].setChecked(False)
    assert str(ir.image._scale) == "inferno" and not ir.legend.isVisible()
    ir.layer_boxes["filter"].setChecked(True)
    # Switching a step off, then back.
    fm.set_enabled("margin", False)
    assert window.model.changes.settings["ir.filter.changes.margin.enabled"] is False
    fm.set_enabled("margin", True)
    assert "ir.filter.changes.margin.enabled" not in window.model.changes.settings

    # Apply: the run is processed with the bonded region and the margin of 6 mm.
    before = window.model.mass_result()
    assert before is not None
    window.changes.apply_button.click()
    _wait_processed(qtbot, window, before.rev_id)
    result = window.model.mass_result()
    assert result is not None
    f = result.summary["filter"]
    assert f["name"] == "bonded_region"
    assert result.recipe.ir.filter.changes == {"margin": {"guard_mm": 6.0}}
    assert not window.model.changes.settings

    # A filter that leaves nothing: no temperature, but the run can still be looked at and
    # its filter previewed and tuned.
    fm.set_value("edge_trim", "edge_mm", 40.0)
    before = window.model.mass_result()
    assert before is not None
    window.changes.apply_button.click()
    _wait_processed(qtbot, window, before.rev_id)
    empty = window.model.mass_result()
    assert empty is not None and empty.summary["filter"]["kept_share"] == 0.0
    assert ir.model.unavailable("object") is None and fm.can_preview
    series = ir.model.temperature_series()
    assert series is not None and np.isnan(series["t_back_k"]).all()
    fm.set_value("edge_trim", "edge_mm", 2.0)
    region = fm.region()
    assert region is not None and region.any()

    # Save the numbers on screen as a project filter: the run then uses it.
    monkeypatch.setattr(
        "capa_analyze.gui.widgets.filter_panel.QInputDialog.getText",
        lambda *a, **k: ("Wide margin", True),
    )
    panel.save_as()
    path = tmp_path / "project" / "filters" / "wide_margin.toml"
    assert path.is_file() and "guard_mm = 6.0" in path.read_text()
    assert window.model.changes.settings["ir.filter.name"] == "wide_margin"
    qtbot.waitUntil(lambda: panel.choice.findData("wide_margin") >= 0, timeout=WAIT_MS)


def test_a_number_box_keeps_to_the_setting_limits(qtbot: QtBot) -> None:
    from capa_analyze.gui.widgets.filter_panel import _Number
    from capa_analyze.methods.filters.steps import setting

    meta = setting("Heat lost", "W/m²", 0.0, 2000.0, "")
    number = _Number(meta, integer=False, default=250.0)
    qtbot.addWidget(number)
    committed: list[float] = []
    number.committed.connect(committed.append)
    number.box.setValue(1e6)
    assert committed == [2000.0]
    # A saved value outside the limits is shown as it is, not clamped.
    number.set(3000.0)
    assert number.box.value() == 3000.0


def test_a_flat_angle_never_reads_minus_zero() -> None:
    from capa_analyze.gui.workspaces.ir import _angle

    assert _angle(-1e-6) == "0.0" and _angle(0.5) == "28.6"


def test_an_ir_plot_can_take_the_whole_column(qtbot: QtBot, tmp_path: Path) -> None:
    session = Session(Settings(data_dir=tmp_path / "d", cache_dir=tmp_path / "c"))
    window = MainWindow(session)
    qtbot.addWidget(window)
    window.show()
    ir = window.ir
    widgets = [w for w, _ in ir.plot_panes]
    ir.enlarge_plot(ir.budget)
    assert [not pane.isHidden() for _, pane in ir.plot_panes] == [False, False, True, False]
    ir.enlarge_plot(ir.budget)  # again: all four
    assert all(not pane.isHidden() for _, pane in ir.plot_panes)
    assert all("Double-click" in w.toolTip() for w in widgets)
