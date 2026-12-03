"""The Mass & MLR, Channels and Specimens workspaces, driven as a user would, offscreen."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("PySide6")

from openpyxl import load_workbook
from PySide6.QtCore import Qt
from pytestqt.qtbot import QtBot

from capa_analyze.app.session import Session
from capa_analyze.app.settings import Settings
from capa_analyze.gui.main_window import MainWindow
from capa_analyze.gui.viewmodels.specimens import MeasurementInput
from capa_analyze.project import Project
from capa_analyze.testing.snapshot import differences, snapshot

WAIT_MS = 120_000


@pytest.fixture
def window(qtbot: QtBot, tmp_path: Path) -> MainWindow:
    session = Session(Settings(data_dir=tmp_path / "user/data", cache_dir=tmp_path / "user/cache"))
    win = MainWindow(session)
    qtbot.addWidget(win)
    win.show()
    return win


def _data(curve: Any) -> tuple[Any, Any]:
    """A curve's whole data. ``getData`` gives only what is in view (the plots clip to
    the view), and the view range follows the data one event-loop pass later."""
    return curve.xData, curve.yData


def _wait_job(qtbot: QtBot, window: MainWindow) -> None:
    model = window.model
    qtbot.waitUntil(
        lambda: model.job is not None and model.job.done and not model.busy(), timeout=WAIT_MS
    )
    qtbot.waitUntil(lambda: window.mass.view is not None, timeout=WAIT_MS)


def test_open_process_check_window_and_export_without_a_shell(
    qtbot: QtBot,
    window: MainWindow,
    bundle: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exit test (synthetic): open, process, check the MLR, change the window, export Excel."""
    before = snapshot(bundle)
    assert window.open_bundle(bundle)
    mass, bar = window.mass, window.changes
    window.tabs.setCurrentWidget(mass)
    errors: list[str] = []
    monkeypatch.setattr(window, "show_error", lambda title, message: errors.append(message))
    monkeypatch.setattr(window, "ask_project_folder", lambda: tmp_path / "project")
    assert mass.status.text() == "Not processed yet."
    assert bar.isVisible() and bar.apply_button.text() == "Process this run"
    bar.apply_button.click()
    _wait_job(qtbot, window)
    assert errors == []
    x, y = _data(mass.mlr_curve)
    assert x is not None and y is not None and x.size > 10
    assert "Peak MLR" in mass.readout.text() and "Closure error" in mass.readout.text()
    assert "Findings</b>: " in mass.findings_line.text()
    mass.findings_line.linkActivated.emit("#findings")
    assert window.tabs.currentWidget() is window.review
    window.tabs.setCurrentWidget(mass)
    first = mass.view
    assert first is not None and first.window_source == "contact_switch"

    # Drag the window end earlier (typed here): it joins the changes above the tabs.
    mass.end_box.setValue(first.window[1] - 3.0)
    assert mass.window_changed() and "not applied" in mass.window_state.text()
    assert window.model.changes.window is not None and "exposure window" in bar.label.text()
    bar.apply_button.click()
    qtbot.waitUntil(
        lambda: mass.view is not None and mass.view.rev_id != first.rev_id, timeout=WAIT_MS
    )
    second = mass.view
    assert second is not None and second.window_source == "manual"
    assert second.window[1] == pytest.approx(first.window[1] - 3.0, abs=0.01)
    project = Project.open(tmp_path / "project")
    overrides, _ = project.overrides.load(window.model.session.run.run_id)  # type: ignore[union-attr]
    assert overrides is not None and overrides.exposure.manual is not None
    assert overrides.exposure.manual.reason is None
    assert not window.model.changes and not bar.isVisible()
    # Back to the detected window is a change too, until it is applied or discarded.
    assert mass.reset_window_button.isEnabled()
    mass.reset_window_button.click()
    assert window.model.changes.detected_window
    assert "Back to the detected window, not applied" in mass.window_state.text()
    assert "back to the detected exposure window" in bar.label.text()
    bar.discard_button.click()
    assert not window.model.changes and mass.window_state.text() == "From: set by hand"

    out = tmp_path / "exports"
    mass.export_button.click()
    exports = window.exports
    assert window.tabs.currentWidget() is exports
    exports.folder.setText(str(out))
    exports.set_chosen(data=["results"], formats=["excel", "csv"], also=[])
    exports.start_export()
    qtbot.waitUntil(lambda: not window.export_model.busy, timeout=WAIT_MS)
    qtbot.waitUntil(lambda: "Wrote" in exports.status.text(), timeout=10_000)
    xlsx = next(out.glob("*.xlsx"))
    assert load_workbook(xlsx).sheetnames == ["Summary", "Results", "QA", "Columns"]
    assert any(p.name.endswith("_detailed.csv") for p in out.iterdir())
    window.close()
    assert differences(before, snapshot(bundle)) == []


def test_smoothing_settings_and_show_menu(
    qtbot: QtBot, window: MainWindow, bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window.model.session.create_project(tmp_path / "project")
    assert window.open_bundle(bundle)
    mass, bar = window.mass, window.changes
    bar.apply_button.click()
    _wait_job(qtbot, window)
    first = mass.view
    mass.segments_box.setValue(40)
    assert mass.changed_settings() == {"mass.smooth.segments": 40}
    assert window.model.changes.settings == {"mass.smooth.segments": 40}
    bar.apply_button.click()
    qtbot.waitUntil(lambda: mass.view is not None and mass.view is not first, timeout=WAIT_MS)
    qtbot.waitUntil(
        lambda: window.model.job is not None and window.model.job.done and not window.model.busy(),
        timeout=WAIT_MS,
    )
    result = window.model.mass_result()
    assert result is not None and result.recipe.mass.smooth.segments == 40
    assert mass.segments_box.value() == 40 and mass.changed_settings() == {}
    assert not window.model.changes

    assert _data(mass.fd_curve)[0] is None or _data(mass.fd_curve)[0].size == 0
    mass.layer_actions["comparison"].setChecked(True)
    fd_x, _ = _data(mass.fd_curve)
    assert fd_x is not None and fd_x.size > 0
    # The marks are offered by a visible Show button, not only on right-click.
    menu = mass.show_button.menu()
    assert menu is not None and mass.layer_actions["raw"] in menu.actions()
    # The record as recorded does not set the scale: its spikes would flatten the curve.
    mass.mass_plot.enableAutoRange()
    before = mass.mass_plot.getViewBox().childrenBounds()[1]
    mass.layer_actions["raw"].setChecked(True)
    raw_x, _ = _data(mass.raw_curve)
    assert raw_x is not None and raw_x.size > 0
    assert mass.mass_plot.getViewBox().childrenBounds()[1] == before
    # Only the lowest plot repeats no "Run time (s)".
    shown = [p.getAxis("bottom").label.isVisible() for p in (mass.mass_plot, mass.mlr_plot)]
    assert shown == [False, True]
    mass.layer_actions["band"].setChecked(True)
    assert _data(mass.lower_curve)[0] is not None


def test_channels_stacked_by_unit_with_kelvin(
    qtbot: QtBot, window: MainWindow, bundle: Path
) -> None:
    assert window.open_bundle(bundle)
    channels = window.channels
    names = [n for n, _ in channels.ticked()]
    assert {"outer_wall_temperature", "contact_switch", "heater.pv"} <= set(names)
    assert set(channels.plot_items) == {"V", "K"}  # the app shows kelvin to start

    def label(name: str) -> str:
        for i in range(channels.channel_list.count()):
            item = channels.channel_list.item(i)
            if item.data(Qt.ItemDataRole.UserRole) == name:
                return item.text()
        raise AssertionError(name)

    # The list names each channel in the unit it is drawn in, not the one recorded.
    assert label("outer_wall_temperature") == "Outer wall temperature (K)"
    channels.celsius.setChecked(True)
    assert set(channels.plot_items) == {"V", "°C"}
    assert label("outer_wall_temperature") == "Outer wall temperature (°C)"
    channels.kelvin.setChecked(True)
    assert set(channels.plot_items) == {"V", "K"}
    assert label("outer_wall_temperature") == "Outer wall temperature (K)"
    assert channels.view.currentWidget() is channels.plots
    items = channels.plot_items["K"].listDataItems()
    _, y = items[0].getData()
    assert y is not None and float(y.min()) > 270.0


def test_specimen_database_from_the_gui(
    qtbot: QtBot, window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window.show_specimens()
    view, model = window.specimens, window.specimens_model
    assert model.db is None and not view.buttons["measure"].isEnabled()
    model.create(tmp_path / "db", "lab")
    assert window.model.session.settings.specimen_database() == tmp_path / "db"
    # With a database but no specimen selected, only what needs none can be used.
    assert view.buttons["register"].isEnabled() and not view.buttons["measure"].isEnabled()
    assert "Select a specimen" in view.buttons["measure"].toolTip()
    shown: list[str] = []
    monkeypatch.setattr(view, "show_info", lambda title, message: shown.append(message))
    monkeypatch.setattr(view, "ask_register", lambda materials: ("Red Oak", 70, {"batch": "B3"}, 1))
    view.request_register()
    monkeypatch.setattr(view, "ask_register", lambda materials: ("Red Oak", None, {}, 1))
    view.request_register()
    assert [s.id for s in model.specimens()] == ["RO-70", "RO-71"]
    assert shown == ["New specimen RO-70.", "New specimen RO-71."]
    view.table.selectRow(0)
    assert view.selected_id() == "RO-70"
    assert view.buttons["measure"].isEnabled() and not view.buttons["correct"].isEnabled()
    weighing = MeasurementInput(
        "mass", "wood", (17.6,), date(2026, 10, 1), "analytical", "preparation"
    )
    monkeypatch.setattr(view, "ask_measurement", lambda sid, title="": weighing)
    view.request_measurement()
    session = (
        MeasurementInput("mass", "wood", (0.0,), date(2026, 10, 2), "analytical", "preparation"),
        [("RO-70", (17.5,)), ("RO-71", (18.1, 18.1))],
    )
    asked: list[list[str]] = []

    def ask_measurements(ids: list[str]) -> object:
        asked.append(ids)
        return session

    monkeypatch.setattr(view, "ask_measurements", ask_measurements)
    # The log actions take one or several selected; photo and note need exactly one.
    view.table.clearSelection()
    assert not view.buttons["measure"].isEnabled()
    view.table.selectAll()
    assert view.selected_ids() == ["RO-70", "RO-71"] and view.selected_id() is None
    assert all(view.buttons[k].isEnabled() for k in ("measure", "condition", "mount"))
    assert not view.buttons["note"].isEnabled()
    assert "only one" in view.buttons["note"].toolTip()
    view.request_measurement()
    assert asked == [["RO-70", "RO-71"]]
    assert view.selected_ids() == ["RO-70", "RO-71"]  # kept when the list reloads
    # A filtered-out specimen leaves the selection, which never moves to another row.
    view.filter.setText("RO-71")
    assert view.selected_ids() == ["RO-71"]
    view.filter.setText("")
    view.table.selectRow(0)
    view.filter.setText("RO-71")
    assert view.selected_ids() == []
    view.filter.setText("")
    view.table.selectRow(0)
    assert model.specimen("RO-70").dry_mass().value == 17.5  # type: ignore[union-attr]
    assert "lowest" in view.derived.text().lower()
    # Correct the 17.6 weighing: the old entry stays, struck through.
    view.table.selectRow(0)
    row = next(
        r
        for r in range(view.history.rowCount())
        if "17.6" in view.history.item(r, 1).text()  # type: ignore[union-attr]
    )
    view.history.selectRow(row)
    fixed = MeasurementInput(
        "mass", "wood", (17.45,), date(2026, 10, 1), "analytical", "preparation"
    )
    monkeypatch.setattr(view, "ask_measurement", lambda sid, title="": fixed)
    view.request_correction()  # no reason is asked
    specimen = model.specimen("RO-70")
    assert specimen.dry_mass().value == 17.45  # type: ignore[union-attr]
    assert sum(not r.active for r in specimen.entries) == 1
    view.filter.setText("RO-71")
    assert view.table.rowCount() == 1
    # Conditioning of both, then mounting, a photo and the Excel view.
    view.filter.setText("")
    view.table.selectAll()
    oven = {"method": "oven", "temperature_c": 60.0, "duration_h": 24.0, "at": None}
    monkeypatch.setattr(view, "ask_conditioning", lambda ids: oven)
    view.request_conditioning()
    for sid in ("RO-70", "RO-71"):
        assert any(r.entry.kind == "conditioning" for r in model.specimen(sid).entries)
    # Foils: three registered alike with the database's defaults, weighed and oxidized.
    monkeypatch.setattr(view, "ask_register", lambda materials: ("Copper foil", 12, {}, 3))
    view.request_register()
    assert shown[-1] == "3 new specimens, CU-12 to CU-14."
    foil = model.specimen("CU-12")
    assert foil.is_foil and foil.thickness().value == 0.0127  # type: ignore[union-attr]
    view.filter.setText("CU-")
    view.table.selectAll()
    assert view.selected_ids() == ["CU-12", "CU-13", "CU-14"]
    assert view.buttons["oxidize"].isEnabled() and not view.buttons["mount"].isEnabled()
    assert "not their foils" in view.buttons["mount"].toolTip()
    weighed = (
        MeasurementInput("mass", "foil", (0.0,), date(2026, 11, 30), "analytical", "preparation"),
        [("CU-12", (0.51234,)), ("CU-13", (0.5124,))],
    )
    monkeypatch.setattr(view, "ask_measurements", lambda ids: weighed)
    view.request_measurement()
    furnace = {"temperature_c": 400.0, "duration_h": 2.0, "atmosphere": "air", "at": None}
    monkeypatch.setattr(view, "ask_oxidation", lambda ids: furnace)
    view.request_oxidation()
    assert {model.specimen(f).status for f in ("CU-12", "CU-13", "CU-14")} == {"oxidized"}
    assert model.last_oxidation()["temperature_c"] == 400.0
    assert view.table.item(0, 3).text() == "0.51234"  # type: ignore[union-attr]
    # Glue RO-70 to foil 12, by the number written on it.
    view.filter.setText("")
    view.table.selectRow(3)
    assert view.selected_id() == "RO-70" and not view.buttons["oxidize"].isEnabled()
    monkeypatch.setattr(
        view,
        "ask_mounting",
        lambda ids: [(s, {"foil": "12", "adhesive": "Resbond 904"}) for s in ids],
    )
    view.request_mounting()
    assert model.specimen("RO-70").foil_id == "CU-12"
    assert (
        "Foil: CU-12 — 0.51234 g; diameter 83.69 mm (nominal); thickness 0.0127 mm (nominal)"
        in view.derived.text()
    )
    assert "oxidized at 400 °C for 2 h in air" in view.derived.text()
    glued = {view.table.item(r, 0).text(): view.table.item(r, 5).text() for r in range(5)}  # type: ignore[union-attr]
    assert glued["RO-70"] == "CU-12" and glued["CU-12"] == "RO-70" and glued["CU-13"] == ""
    # A foil is used once.
    errors: list[str] = []
    monkeypatch.setattr(view, "show_error", lambda title, message: errors.append(message))
    view.table.selectRow(4)
    assert view.selected_id() == "RO-71"
    view.request_mounting()
    assert "already glued to RO-70" in errors[-1] and model.specimen("RO-71").foil_id is None
    # Several at once: one row that cannot be used leaves the others unwritten too.
    view.filter.setText("RO-")
    view.table.selectAll()
    pairs: list[tuple[str, dict[str, Any]]] = [("RO-71", {"foil": "13"}), ("RO-70", {"foil": "14"})]
    monkeypatch.setattr(view, "ask_mounting", lambda ids: pairs)
    view.request_mounting()
    assert "RO-70 is already glued to CU-12" in errors[-1]
    assert model.specimen("RO-71").foil_id is None
    pairs = [("RO-71", {"foil": "13"}), ("RO-70", {"foil": "CU-13"})]
    view.request_mounting()
    assert "CU-13 is given for more than one specimen" in errors[-1]
    view.filter.setText("")
    # A wrong foil is corrected in the mounting form; the old mounting stays, struck through.
    view.table.selectRow(3)
    row = next(
        r
        for r in range(view.history.rowCount())
        if view.history.item(r, 1).text() == "mounted on CU-12"  # type: ignore[union-attr]
    )
    view.history.selectRow(row)
    monkeypatch.setattr(view, "ask_mounting", lambda ids: [(ids[0], {"foil": "CU-13"})])
    view.request_correction()
    assert model.specimen("RO-70").foil_id == "CU-13"
    assert model.glued_with(model.specimen("CU-12")) is None
    photo = tmp_path / "disc.jpg"
    photo.write_bytes(b"\xff\xd8 a photo")
    monkeypatch.setattr(view, "ask_photo_file", lambda: photo)
    monkeypatch.setattr(view, "ask_text", lambda title, label, default: "after conditioning")
    view.request_photo()
    specimen = model.specimen("RO-70")
    assert specimen.status == "mounted"
    assert any(r.entry.kind == "photo" for r in specimen.entries)
    monkeypatch.setattr(view, "ask_export_file", lambda: tmp_path / "out" / "specimens.xlsx")
    view.request_export()
    sheet = load_workbook(tmp_path / "out" / "specimens.xlsx")["Specimens"]
    rows = [[c.value for c in r] for r in sheet.iter_rows()]
    header = rows[0]
    by_id = {r[0]: dict(zip(header, r, strict=True)) for r in rows[1:]}
    assert by_id["RO-70"]["Glued to"] == "CU-13" and by_id["RO-70"]["Foil mass (g)"] == 0.5124
    assert by_id["CU-13"]["Foil oxidation"] == "400 °C, 2 h, air"
    assert by_id["CU-14"]["Form"] == "foil" and by_id["CU-14"]["Thickness (mm)"] == 0.0127


def test_specimen_chart_beside_the_history(
    qtbot: QtBot, window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pyqtgraph as pg

    from capa_analyze.gui.widgets.specimen_chart import point_text, seconds
    from capa_analyze.specimens.entries import MeasurementEntry

    window.show_specimens()
    view, model = window.specimens, window.specimens_model
    chart = view.chart
    model.create(tmp_path / "db", "lab")
    model.register("Red Oak", 70, {}, 2)
    view.table.selectRow(0)
    assert view.selected_id() == "RO-70"
    assert chart.status.text() == "No measurements to chart yet."
    assert not chart.choice.isEnabled()

    def weigh(sid: str, day: int, *readings: float, quantity: str = "mass") -> None:
        model.log(
            sid,
            MeasurementInput(
                quantity, "wood", readings, date(2026, 10, day), "analytical", "preparation"
            ),
        )

    weigh("RO-70", 3, 17.62)
    weigh("RO-70", 1, 17.9)  # logged later, made earlier: drawn in the order made
    weigh("RO-70", 5, 17.4, 17.5)
    weigh("RO-70", 5, 69.0, 69.2, quantity="diameter")
    weigh("RO-71", 2, 18.0)
    undated = MeasurementEntry(
        specimen="RO-70", quantity="mass", item="wood", readings=(17.0,), by="test"
    )
    assert model.db is not None
    model.db.add(undated)
    model.log_conditioning(
        ["RO-70"],
        {"method": "oven", "temperature_c": 103.0, "duration_h": 24.0, "at": date(2026, 10, 2)},
    )
    view.refresh()
    assert view.selected_id() == "RO-70"
    choices = [chart.choice.itemText(i) for i in range(chart.choice.count())]
    assert choices == ["Mass of wood", "Diameter of wood"]
    assert chart.plot.getAxis("left").labelText == "Mass of wood (g)"
    assert chart.points is not None
    xs, ys = chart.points.getData()
    days = [seconds(datetime(2026, 10, d)) for d in (1, 3, 5)]
    assert list(xs) == days and list(ys) == pytest.approx([17.9, 17.62, 17.45])
    assert "1 measurement has no date and is not shown." in chart.status.text()
    steps = [i for i in chart.plot.items if isinstance(i, pg.InfiniteLine)]
    assert [s.label.toPlainText() for s in steps] == ["oven 103 °C 24 h"]
    assert steps[0].value() == seconds(datetime(2026, 10, 2))
    # Hovering over a point: its readings and how it was made.
    assert chart.data is not None
    tip = point_text(chart.data.points[2], chart.data.unit)
    assert tip.startswith("2026-10-05: mean 17.45 g of 2 readings: 17.4, 17.5\n")
    assert "Preparation, Semi-micro balance (0.01 mg)" in tip
    # Clicking a point selects its entry, ready to correct; selecting an entry rings its point.
    spots = chart.points.points()
    chart.points.sigClicked.emit(chart.points, [spots[1]], None)
    entry = chart.data.points[1].entry
    assert view.selected_entry() == entry and view.buttons["correct"].isEnabled()
    rx, ry = chart._ring.getData()
    assert list(rx) == [days[1]] and list(ry) == [17.62]
    # A correction replaces the point; the superseded entry is not drawn.
    fixed = MeasurementInput("mass", "wood", (17.6,), date(2026, 10, 3), "analytical")
    monkeypatch.setattr(view, "ask_measurement", lambda sid, title="": fixed)
    view.request_correction()
    assert chart.points is not None
    assert list(chart.points.getData()[1]) == pytest.approx([17.9, 17.6, 17.45])
    # The entry selected in the history stays selected, by its id, as rows move.
    view.history.selectRow(view.history.rowCount() - 1)
    kept = view.selected_entry()
    weigh("RO-70", 1, 69.1, quantity="diameter")
    assert view.selected_entry() == kept
    # The quantity chosen is kept for the next specimen that has it.
    chart.choice.setCurrentIndex(1)
    chart.choice.activated.emit(1)
    xs, ys = chart.points.getData()
    assert list(ys) == pytest.approx([69.1, 69.1]) and len(xs) == 2
    view.table.selectRow(1)
    assert chart.choice.currentText() == "Mass of wood"  # RO-71 has no diameter
    view.table.selectRow(0)
    assert chart.choice.currentText() == "Diameter of wood"
    view.table.selectAll()
    assert chart.points is None
    assert chart.status.text() == "Select one specimen to chart its measurements."


def test_the_window_can_be_set_before_processing_and_never_backwards(
    qtbot: QtBot,
    window: MainWindow,
    bundle: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert window.open_bundle(bundle)
    mass, model = window.mass, window.model
    assert mass.status.text() == "Not processed yet."
    # The boxes show the window processing would use, not 0.00 s.
    base = mass.base_window()
    assert base is not None and 0.0 < base[0] < base[1]
    assert mass.start_box.isEnabled() and mass.start_box.value() == pytest.approx(base[0], abs=0.01)
    assert mass.window_region.isVisible() and "contact switch" in mass.window_state.text()
    x, _ = _data(mass.sample_curve)
    assert x is not None and x.size > 100  # the balance record, to place the window on
    # In place of two empty plots: what to do, with Process.
    assert not mass.empty.isHidden() and mass.mlr_widget.isHidden()

    # A start after the end is refused at the box and not recorded.
    mass.start_box.setValue(base[1] + 1.0)
    assert mass.window_backwards() and "before the end" in mass.window_state.text()
    assert model.changes.window is None
    # A window typed before processing joins the changes and is used by Process.
    mass.start_box.setValue(base[0] + 1.0)
    assert model.changes.window == pytest.approx((base[0] + 1.0, base[1]), abs=0.01)
    monkeypatch.setattr(window, "ask_project_folder", lambda: tmp_path / "project")
    window.changes.apply_button.click()
    _wait_job(qtbot, window)
    assert mass.view is not None and mass.view.window_source == "manual"
    assert mass.view.window[0] == pytest.approx(base[0] + 1.0, abs=0.01)
    assert mass.empty.isHidden() and not mass.mlr_widget.isHidden()


def test_choosing_the_smoothing_weight(
    qtbot: QtBot, window: MainWindow, bundle: Path, tmp_path: Path
) -> None:
    window.model.session.create_project(tmp_path / "project")
    assert window.open_bundle(bundle)
    mass, bar, model = window.mass, window.changes, window.model
    bar.apply_button.click()
    _wait_job(qtbot, window)
    method, form = mass.lambda_method_box, mass._smoothing_form
    assert method.currentData() == "v_curve" and not mass.lambda_box.isEnabled()
    assert mass.view is not None
    # The λ box shows the λ the fit used; the cross-validation's rows are hidden.
    assert mass.lambda_box.value() == pytest.approx(mass.view.summary["fit"]["lambda"])
    assert not form.isRowVisible(mass.cv_block_box) and "by V-curve" in mass.readout.text()

    method.setCurrentIndex(method.findData("blocked_cv"))
    assert form.isRowVisible(mass.cv_block_box) and form.isRowVisible(mass.cv_rule_box)
    mass.cv_block_box.setValue(5.0)
    assert model.changes.settings == {
        "mass.smooth.lambda_method": "blocked_cv",
        "mass.smooth.cv_block_s": 5.0,
    }
    first = mass.view
    bar.apply_button.click()
    qtbot.waitUntil(lambda: mass.view is not None and mass.view is not first, timeout=WAIT_MS)
    _wait_job(qtbot, window)
    result = model.mass_result()
    assert result is not None and result.recipe.mass.smooth.lambda_method == "blocked_cv"
    assert result.recipe.mass.smooth.cv_block_s == 5.0 and not model.changes
    assert "by cross-validation" in mass.readout.text() and "ED " in mass.readout.text()

    # Set by hand starts from the λ the fit used, as shown, and can then be typed.
    fitted = mass.view.summary["fit"]["lambda"]
    method.setCurrentIndex(method.findData("fixed"))
    assert mass.lambda_box.isEnabled() and not form.isRowVisible(mass.cv_block_box)
    assert model.changes.settings == {
        "mass.smooth.lambda_method": "fixed",
        "mass.smooth.lambda_value": float(f"{fitted:.4g}"),
    }
    mass.lambda_box.lineEdit().setText("2.5e3")
    mass.lambda_box.interpretText()
    assert model.changes.settings["mass.smooth.lambda_value"] == 2500.0
    assert mass.lambda_box.text() == "2500"
    # Going back to the data's choice drops the typed λ.
    method.setCurrentIndex(method.findData("blocked_cv"))
    assert not model.changes and not mass.lambda_box.isEnabled()
    assert mass.lambda_box.value() == pytest.approx(fitted)

    # The heater-on step's rule, in Advanced, changes only the reported step.
    mass.advanced.setChecked(True)
    mass.step_on_box.setCurrentIndex(mass.step_on_box.findData("extrapolated"))
    assert model.changes.settings == {"mass.heater_step_on": "extrapolated"}
    first = mass.view
    bar.apply_button.click()
    qtbot.waitUntil(lambda: mass.view is not None and mass.view is not first, timeout=WAIT_MS)
    _wait_job(qtbot, window)
    assert "(line back to contact)" in mass.readout.text() and not model.changes
    assert mass.step_on_box.currentData() == "extrapolated"


def test_every_smoothing_control_is_labelled_and_explained(
    qtbot: QtBot, window: MainWindow
) -> None:
    from PySide6.QtWidgets import QAbstractButton, QAbstractSpinBox, QComboBox, QFormLayout

    mass = window.mass
    window.pages.setCurrentWidget(window.main_page)
    window.tabs.setTabEnabled(window.tabs.indexOf(mass), True)
    window.tabs.setCurrentWidget(mass)
    mass.advanced.setChecked(True)
    qtbot.waitExposed(mass)
    form = mass.advanced.layout()
    assert isinstance(form, QFormLayout)
    for box in (mass.grid_box, mass.axis_box, mass.step_on_box):
        label = form.labelForField(box)
        assert label is not None and label.width() > 40 and label.isVisible()
    controls = [
        *mass.side.findChildren(QAbstractSpinBox),
        *mass.side.findChildren(QComboBox),
        *mass.side.findChildren(QAbstractButton),
    ]
    assert len(controls) >= 6
    assert not [c for c in controls if not c.toolTip()]


def test_plain_names_in_the_readout_and_the_channel_list() -> None:
    from capa_analyze.gui.viewmodels.mass import _fit_line, _tare
    from capa_analyze.gui.workspaces.channels import channel_name

    # A fit stored without its way of choosing λ chose it by the V-curve.
    analytic = {"smoother": "pspline_analytic", "lambda": 421696.5, "effective_dimension": 6.23}
    assert _fit_line(analytic) == "P-spline, λ 4.22e+05 by V-curve, ED 6.2"
    cv = {**analytic, "lambda_method": "blocked_cv", "lambda_at_bound": True, "reused": True}
    assert _fit_line(cv) == (
        "P-spline, λ 4.22e+05 by cross-validation (at the end of its search range), ED 6.2, reused"
    )
    assert _fit_line({"smoother": "pspline_bayes", "lambda": 3.0}) == "P-spline (Bayesian), λ 3"
    assert _tare("window:baseline") == "from the baseline step"
    assert _tare("pre_contact") == "before contact"
    assert channel_name("heater.pv") == "Heater temperature"
    assert channel_name("some_new.channel") == "Some new channel"


def test_channels_keep_ticks_find_and_untick(
    qtbot: QtBot, window: MainWindow, bundle_factory: Any
) -> None:
    first = bundle_factory()
    assert window.open_bundle(first)
    channels = window.channels
    channels.untick_all()
    assert channels.ticked() == [] and channels.view.currentWidget() is channels.empty
    item = next(
        channels.channel_list.item(i)
        for i in range(channels.channel_list.count())
        if channels.channel_list.item(i).data(Qt.ItemDataRole.UserRole) == "heater.pv"
    )
    item.setCheckState(Qt.CheckState.Checked)
    assert [n for n, _ in channels.ticked()] == ["heater.pv"]
    channels.search.setText("heater")
    shown = [
        channels.channel_list.item(i).text()
        for i in range(channels.channel_list.count())
        if not channels.channel_list.item(i).isHidden()
    ]
    assert shown and all("Heater" in t for t in shown)
    # Opening the run again keeps what was ticked.
    window.model.open_bundle(first)
    assert [n for n, _ in channels.ticked()] == ["heater.pv"]
