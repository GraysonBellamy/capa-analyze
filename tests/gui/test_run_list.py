"""The run list, adding runs and processing many, driven as a user would, offscreen."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QTreeWidgetItem
from pytestqt.qtbot import QtBot

from capa_analyze.app import scan
from capa_analyze.app.inputs import FoundTable
from capa_analyze.app.session import Session
from capa_analyze.app.settings import Settings
from capa_analyze.gui.main_window import MainWindow
from capa_analyze.gui.viewmodels.runs import Summary
from capa_analyze.gui.widgets.add_runs_dialog import AddRunsDialog
from capa_analyze.gui.widgets.band_tables_dialog import BandTablesDialog
from capa_analyze.project import Project
from capa_analyze.testing import CONTACT_S, make_bundle
from tests.conftest import write_band_table

WAIT_MS = 120_000
RO = "red_oak/25kW_21O2"


@pytest.fixture
def bundles(tmp_path: Path) -> list[Path]:
    parent = tmp_path / "bundles"
    return [
        make_bundle(
            parent,
            run_id=f"2026-01-{5 + i:02d}_120000_SYN_X-{i:02d}",
            sample_id=f"SYN_X-{i:02d}",
            material=material,
            target_flux_kw_m2=flux,
        )
        for i, (material, flux) in enumerate(
            (("Red Oak", 25.0), ("Red Oak", 25.0), ("Douglas Fir", 30.0)), start=1
        )
    ]


@pytest.fixture
def project(tmp_path: Path) -> Project:
    proj = Project.create(tmp_path / "project")
    proj.write_recipe("[ir]\ntemperature = false\n")  # the list, not the IR chain
    return proj


@pytest.fixture
def window(qtbot: QtBot, tmp_path: Path) -> MainWindow:
    session = Session(Settings(data_dir=tmp_path / "user/data", cache_dir=tmp_path / "user/cache"))
    win = MainWindow(session)
    qtbot.addWidget(win)
    win.show()
    return win


def _open_with_runs(
    qtbot: QtBot, window: MainWindow, project: Project, bundles: list[Path]
) -> None:
    scan.add(project, scan.scan(project, bundles[0].parent).to_add)
    assert window.open_project(project.root)
    qtbot.waitUntil(lambda: len(window.runs_model.bundles) == len(bundles), timeout=WAIT_MS)


def _items(window: MainWindow) -> dict[str, QTreeWidgetItem]:
    out = {}
    for item in window.runs._walk():
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if isinstance(data, tuple) and data[0] in ("run", "group"):
            out[data[1]] = item
    return out


def _visible_runs(window: MainWindow) -> list[str]:
    return sorted(
        item.text(0)
        for item in window.runs._walk()
        if item.data(0, Qt.ItemDataRole.UserRole)[0] == "run" and not item.isHidden()
    )


def test_the_list_shows_where_every_run_stands(
    qtbot: QtBot, window: MainWindow, project: Project, bundles: list[Path]
) -> None:
    _open_with_runs(qtbot, window, project, bundles)
    assert window.runs_dock.isVisible()
    tree = window.runs.tree
    tops = [tree.topLevelItem(i).text(0) for i in range(tree.topLevelItemCount())]  # type: ignore[union-attr]
    assert tops == ["Douglas Fir", "Red Oak"]
    items = _items(window)
    assert items[RO].text(0) == "25 kW, 21 % O₂" and items[RO].text(1) == "no average"
    assert items[bundles[0].name].text(1) == "not processed"
    assert items[bundles[0].name].text(3) == ""  # the bundle is where the project saw it
    assert window.runs.footer.text() == "3 runs · 3 to process"
    assert window.runs.process_needed_button.text() == "Process 3 runs"

    window.runs.search.setText("x-03")
    assert _visible_runs(window) == ["SYN_X-03"]
    window.runs.search.setText("")
    window.runs.show_box.setCurrentIndex(window.runs.show_box.findData("problems"))
    assert _visible_runs(window) == []
    window.runs.show_box.setCurrentIndex(0)
    assert len(_visible_runs(window)) == 3

    titles = [a.text() for a in window.menuBar().actions()]
    assert "&View" in titles


def test_add_runs_from_a_folder(
    qtbot: QtBot,
    window: MainWindow,
    project: Project,
    bundles: list[Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert window.open_project(project.root)
    (bundles[0].parent / "old/30kW").mkdir(parents=True)
    shutil.copytree(bundles[0], tmp_path / "bundles/copy" / bundles[0].name)
    shown: list[AddRunsDialog] = []

    def choose(found: scan.Scan) -> list[scan.Found]:
        dialog = AddRunsDialog(found, project.name, window)
        shown.append(dialog)
        return dialog.chosen()

    monkeypatch.setattr(window, "ask_runs_folder", lambda title: bundles[0].parent)
    monkeypatch.setattr(window, "ask_runs_to_add", choose)
    window.add_runs_action.trigger()
    dialog = shown[0]
    assert "4 runs, 1 folder with no run" in dialog.heading.text()
    assert "old" in dialog.skipped.text()
    # Two copies of a new run: the first is ticked, the other is not.
    assert dialog.add_button.text() == "Add 3 runs"
    dialog.set_chosen({str(f.path) for f in dialog.scan.found})
    assert not dialog.add_button.isEnabled() and "Two copies" in dialog.problem.text()
    qtbot.waitUntil(lambda: len(window.runs_model.bundles) == 3, timeout=WAIT_MS)
    assert sorted(Project.open(project.root).run_ids()) == [b.name for b in bundles]
    assert window.runs.footer.text() == "3 runs · 3 to process"


def test_process_what_needs_it_then_average(
    qtbot: QtBot,
    window: MainWindow,
    project: Project,
    bundles: list[Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _open_with_runs(qtbot, window, project, bundles)
    asked: list[tuple[int, int]] = []

    def at_a_time(count: int, jobs: int, seconds: float | None) -> int:
        asked.append((count, jobs))
        return 2

    monkeypatch.setattr(window, "ask_process_many", at_a_time)
    errors: list[str] = []
    monkeypatch.setattr(window, "show_error", lambda title, message: errors.append(message))
    window.runs.process_needed_button.click()
    assert asked and asked[0][0] == 3
    assert window.queue.limit == 2 and window.model.session.settings.process_jobs() == 2
    qtbot.waitUntil(lambda: not window.queue.busy, timeout=WAIT_MS)
    qtbot.waitUntil(lambda: not window.queue_panel.isVisible(), timeout=WAIT_MS)
    assert errors == []
    status = window.runs_model.status
    assert status is not None
    assert {r.state for r in status.runs.values()} == {"current"}
    assert {g.state for g in status.groups.values()} == {"current"}  # averaged after
    items = _items(window)
    assert items[RO].text(1) == "average current"
    assert "Processed 3 of 3 runs" in window.statusBar().currentMessage()
    assert window.runs.process_needed_button.text() == "Nothing to process"


def test_opening_another_run_with_changes_not_applied_asks_first(
    qtbot: QtBot,
    window: MainWindow,
    project: Project,
    bundles: list[Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _open_with_runs(qtbot, window, project, bundles)
    first, second = bundles[0].name, bundles[1].name
    assert window.open_run(first)
    window.tabs.setCurrentWidget(window.mass)
    model = window.model
    model.set_window((CONTACT_S[0] + 0.5, CONTACT_S[1] - 1.5))
    answers: list[str | None] = [None, "discard", "apply"]
    asked: list[str] = []

    def answer(run_id: str, changes: list[str]) -> str | None:
        asked.append(run_id)
        return answers.pop(0)

    monkeypatch.setattr(window, "ask_unapplied_changes", answer)
    assert not window.open_run(second)  # Cancel: stay on the run and its changes
    assert model.session.run is not None and model.session.run.run_id == first
    assert model.changes

    assert window.open_run(second)  # Discard
    assert model.session.run is not None and model.session.run.run_id == second
    assert window.tabs.currentWidget() is window.mass  # the tab in view stays
    assert not model.changes

    assert window.open_run(first)
    model.set_window((CONTACT_S[0] + 0.5, CONTACT_S[1] - 1.5))
    assert window.open_run(second)  # Apply: the first run processes in the background
    assert asked == [first, first, first]
    qtbot.waitUntil(lambda: not window.queue.busy, timeout=WAIT_MS)
    saved, _ = Project.open(project.root).overrides.load(first)
    assert saved is not None and saved.exposure.manual is not None
    qtbot.waitUntil(
        lambda: (s := window.runs_model.status) is not None and s.runs[first].state == "current",
        timeout=WAIT_MS,
    )


def test_a_moved_bundle_is_found_again(
    qtbot: QtBot,
    window: MainWindow,
    project: Project,
    bundles: list[Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _open_with_runs(qtbot, window, project, bundles)
    run_id = bundles[2].name
    moved = tmp_path / "moved"
    moved.mkdir()
    shutil.move(bundles[2], moved / run_id)
    window.runs_model.refresh()
    qtbot.waitUntil(lambda: window.runs_model.bundles.get(run_id) == "missing", timeout=WAIT_MS)
    assert _items(window)[run_id].text(3) == "missing"
    assert window.runs.footer.text() == "3 runs · 2 to process · 1 run folder not found"
    menu = window.runs.menu_for(_items(window)[run_id])
    assert menu is not None and "Find run folder…" in [a.text() for a in menu.actions()]

    monkeypatch.setattr(window, "ask_find_missing", lambda run, path, state: True)
    monkeypatch.setattr(window, "ask_runs_folder", lambda title: moved)
    assert not window.open_run(run_id)  # not there: look for it instead
    location = Project.open(project.root).location(run_id)
    assert location is not None and location.path == str(moved / run_id)
    qtbot.waitUntil(lambda: window.runs_model.bundles.get(run_id) == "found", timeout=WAIT_MS)
    assert window.open_run(run_id)


def test_runs_waiting_can_be_cancelled(
    qtbot: QtBot, window: MainWindow, project: Project, bundles: list[Path]
) -> None:
    _open_with_runs(qtbot, window, project, bundles)
    queue = window.queue
    queue.limit = 1
    summaries: list[Summary] = []
    queue.drained.connect(summaries.append)
    queued = window.runs_model.process([b.name for b in bundles])
    assert len(queued) == 3 and len(queue.running) == 1 and len(queue.pending) == 2
    assert queue.state(bundles[2].name) == ("queued", "")
    assert _items(window)[bundles[2].name].text(1) == "queued"
    for b in bundles[1:]:
        queue.cancel(b.name)
    qtbot.waitUntil(lambda: bool(summaries), timeout=WAIT_MS)
    summary = summaries[0]
    assert summary.cancelled == [b.name for b in bundles[1:]]
    assert summary.processed == [bundles[0].name]


def test_import_band_tables_from_a_folder(
    qtbot: QtBot,
    window: MainWindow,
    project: Project,
    bundles: list[Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _open_with_runs(qtbot, window, project, bundles)
    folder = tmp_path / "cavity"
    folder.mkdir()
    run_id = bundles[0].name
    write_band_table(folder / f"{run_id}.npz", run_id, 30.0)
    write_band_table(folder / "elsewhere.npz", "2026-01-01_000000_SYN_X-99", 30.0)
    shown: list[BandTablesDialog] = []

    def choose(where: Path, found: list[FoundTable]) -> list[FoundTable]:
        dialog = BandTablesDialog(where, found, window)
        shown.append(dialog)
        return dialog.chosen()

    monkeypatch.setattr(window, "ask_runs_folder", lambda title: folder)
    monkeypatch.setattr(window, "ask_band_tables", choose)
    window.band_tables_action.trigger()
    assert shown[0].import_button.text() == "Import 1 table"
    tables = Project.open(project.root).inputs(run_id).list()
    assert len(tables) == 1
    assert "out of date until processed again" in window.statusBar().currentMessage()


def test_enter_opens_a_run(qtbot: QtBot, window: MainWindow, tmp_path: Path) -> None:
    opened: list[str] = []
    window.runs.openRequested.disconnect()
    window.runs.openRequested.connect(opened.append)
    from PySide6.QtWidgets import QTreeWidgetItem

    from capa_analyze.gui.widgets.runs_panel import ROLE

    item = QTreeWidgetItem(["SYN_RO-01"])
    item.setData(0, ROLE, ("run", "R1"))
    window.runs.tree.addTopLevelItem(item)
    window.runs.tree.setCurrentItem(item)
    window.runs._enter_pressed()
    assert opened == ["R1"]
    assert "Enter" in window.runs.tree.toolTip()
