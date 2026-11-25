"""The Compare and Export workspaces on a project of processed synthetic runs, offscreen."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from pytestqt.qtbot import QtBot

from capa_analyze.app.session import Session
from capa_analyze.app.settings import Settings
from capa_analyze.gui.main_window import MainWindow
from capa_analyze.project import Project
from tests.integration.conftest import GROUP, make_group_project


@pytest.fixture
def window(qtbot: QtBot, tmp_path: Path) -> tuple[MainWindow, Project, list[str]]:
    project, revisions = make_group_project(tmp_path)
    session = Session(Settings(data_dir=tmp_path / "user/data", cache_dir=tmp_path / "user/cache"))
    win = MainWindow(session)
    qtbot.addWidget(win)
    win.show()
    assert not win.tabs.isTabEnabled(win.tabs.indexOf(win.compare))
    win.model.open_project(project.root)
    win.show_project()
    return win, project, [r.run.run_id for r in revisions]


def test_overlay_average_leave_out(window: tuple[MainWindow, Project, list[str]]) -> None:
    win, project, runs = window
    compare = win.compare
    assert win.tabs.currentWidget() is compare  # no run open: the project's view
    assert win.tabs.isTabEnabled(win.tabs.indexOf(compare))
    # Groups and runs are named as in the Runs list, ids in the tooltips; nothing is cut off.
    listed = list(compare._rows())
    assert listed[0].text(0) == "Red Oak · 25 kW, 21 % O₂"
    assert listed[0].toolTip(0) == f"Group {GROUP}"
    assert listed[1].text(0).startswith("SYN_") and listed[1].toolTip(0) == runs[0]
    assert listed[1].text(1) == "processed" and runs[0] not in listed[1].text(1)
    width = compare.tree.fontMetrics().horizontalAdvance(listed[0].text(0))
    assert compare.tree.columnWidth(0) >= width
    # The first group and its runs are ticked; no average yet, so three run curves.
    ticked = compare.ticked()
    assert ("group", GROUP, None) in ticked and len(ticked) == 4
    assert len(compare.plot_items["mass"].listDataItems()) == 3
    # Each run keeps its colour whatever else is ticked, shown beside its name; no
    # legend covers the curves.
    pens = {
        i.name(): i.opts["pen"].color().name() for i in compare.plot_items["mass"].listDataItems()
    }
    compare.set_ticked([("run", GROUP, runs[2])])
    compare.redraw()
    (only,) = compare.plot_items["mass"].listDataItems()
    assert only.opts["pen"].color().name() == pens[only.name()]
    assert all(plot.legend is None for plot in compare.plot_items.values())
    rows = {compare._key(item): item for item in compare._rows()}
    assert not rows[("run", GROUP, runs[2])].icon(0).isNull()
    assert rows[("run", GROUP, runs[0])].icon(0).isNull()
    compare.set_ticked(ticked)
    compare.redraw()

    compare.select("group", GROUP)
    assert compare.table.rowCount() == 0  # no statistics before an average
    compare.average_selected()
    assert "3 runs" in compare.status.text()
    # The mean is drawn with its band (two edges and the fill).
    assert len(compare.plot_items["mlr"].listDataItems()) >= 4
    assert compare.table.rowCount() == 3 + 3  # three runs, mean, sd, n
    assert compare.table.editTriggers() == compare.table.EditTrigger.NoEditTriggers
    assert win.exports.preview.editTriggers() == compare.table.EditTrigger.NoEditTriggers
    assert compare.table.item(0, 0).text() == runs[0]  # type: ignore[union-attr]

    compare.select("run", GROUP, runs[1])
    compare.leave_out_selected("")  # the reason is optional
    reopened = Project.open(project.root).group(GROUP)
    assert reopened.members == (runs[0], runs[2])
    assert reopened.excluded[0].reason is None
    compare.select("group", GROUP)
    compare.average_selected()
    assert "2 runs" in compare.status.text()
    assert compare.table.rowCount() == 2 + 3

    compare.select("excluded", GROUP, runs[1])
    assert compare.back_button.isEnabled() and not compare.leave_button.isEnabled()
    compare.put_back_selected()
    assert Project.open(project.root).group(GROUP).members == tuple(runs)
    compare.set_ticked([("run", GROUP, runs[0])])
    assert len(compare.plot_items["tc"].listDataItems()) == 1


def test_export_preview_and_write(
    qtbot: QtBot, window: tuple[MainWindow, Project, list[str]], tmp_path: Path
) -> None:
    from capa_analyze.app.groups import average

    win, project, _ = window
    average(project, GROUP)
    win.model.resultChanged.emit()  # what averaging from the Compare tab does
    ex = win.exports
    assert win.tabs.isTabEnabled(win.tabs.indexOf(ex))
    labels = [ex.target_box.itemText(i) for i in range(ex.target_box.count())]
    assert labels == ["Group Red Oak · 25 kW, 21 % O₂"]  # no run open: the project's groups
    # First time: the defaults. A group offers its average, plots and report.
    assert ex.chosen() == (["average"], ["excel", "csv"], ["plots"])
    assert list(ex.boxes["data"]) == ["average"] and list(ex.boxes["also"]) == ["plots", "report"]
    assert "averaged.csv" in ex.boxes["data"]["average"].toolTip()
    ex.folder.setText(str(tmp_path / "out"))
    ex.set_chosen(formats=["csv"])
    plan = ex.refresh_preview()
    shown = [p for p in plan if not p.is_provenance]
    assert ex.preview.rowCount() == len(shown) == 1 + 6  # averaged.csv and six plot files
    assert ex.preview.item(0, 0).text() == "averaged.csv"  # type: ignore[union-attr]
    assert ex.export_button.isEnabled()
    ex.start_export()
    qtbot.waitUntil(lambda: not win.export_model.busy, timeout=120_000)
    qtbot.waitUntil(lambda: "Wrote" in ex.status.text(), timeout=10_000)
    written = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert written == sorted(p.name for p in plan)
    # The choice is kept for next time.
    kept = win.model.session.settings.export_choice("group")
    assert kept == {"data": ["average"], "formats": ["csv"], "also": ["plots"]}
    ex.set_chosen(data=[], also=[])
    assert not ex.export_button.isEnabled() and "Choose something" in ex.status.text()


def test_every_choice_is_an_export_item() -> None:
    from capa_analyze.export import ALSO, DATA, FORMATS
    from capa_analyze.gui.viewmodels.export import (
        ALSO_CHOICES,
        DATA_CHOICES,
        FORMAT_CHOICES,
        UNAVAILABLE,
    )

    for kind in ("run", "group"):
        assert tuple(c.key for c in DATA_CHOICES[kind]) == DATA[kind]
        assert tuple(c.key for c in ALSO_CHOICES[kind]) == ALSO[kind]
        assert set(DATA[kind]) | set(ALSO[kind]) <= set(UNAVAILABLE)
    assert tuple(c.key for c in FORMAT_CHOICES) == FORMATS


def test_export_follows_the_run_just_opened(
    qtbot: QtBot, window: tuple[MainWindow, Project, list[str]]
) -> None:
    win, project, runs = window
    ex = win.exports
    target = ex.target()
    assert target is not None and target.kind == "group"  # no run open; no average yet
    assert not any(box.isEnabled() for box in ex.boxes["formats"].values())
    location = project.location(runs[0])
    assert location is not None
    win.model.open_bundle(Path(location.path))

    def on_the_run() -> bool:
        chosen = ex.target()
        return chosen is not None and chosen.kind == "run"

    qtbot.waitUntil(on_the_run, timeout=10_000)
    assert all(box.isEnabled() for box in ex.boxes["formats"].values())
    assert ex.chosen() == (["results"], ["excel", "csv"], ["plots"])
    assert ex.export_button.isEnabled()
    # The formats apply to the data: unticking every table greys them out.
    ex.boxes["data"]["results"].setChecked(False)
    assert not any(box.isEnabled() for box in ex.boxes["formats"].values())
    assert ex.chosen() == ([], [], ["plots"]) and ex.export_button.isEnabled()
    ex.boxes["data"]["balance"].setChecked(True)
    assert all(box.isEnabled() for box in ex.boxes["formats"].values())
    assert ex.chosen() == (["balance"], ["excel", "csv"], ["plots"])
