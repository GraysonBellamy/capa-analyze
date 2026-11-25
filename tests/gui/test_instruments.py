"""The Instruments workspace (the registry editor), offscreen."""

from __future__ import annotations

import tomllib
from datetime import date, timedelta
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

import tomli_w
from pytestqt.qtbot import QtBot

from capa_analyze.app.session import Session
from capa_analyze.app.settings import Settings
from capa_analyze.bundle import Run
from capa_analyze.gui.main_window import MainWindow
from capa_analyze.instrument import BUILTIN, Registry
from capa_analyze.project import Project
from capa_analyze.testing import make_bundle

NEW = "E40_49033158/2027-03-02_blackbody"


def _new_camera_file(folder: Path) -> Path:
    data = tomllib.loads((BUILTIN / "camera/E40_49033158/2026-10_blackbody.toml").read_text())
    data |= {
        "id": NEW,
        "measured_on": "2027-03-02",
        "applies_from": (date.today() + timedelta(days=1)).isoformat(),
    }
    path = folder / "new_camera.toml"
    path.write_text("# Written by a calibration workflow.\n\n" + tomli_w.dumps(data))
    return path


def test_the_registry_editor(qtbot: QtBot, tmp_path: Path) -> None:
    session = Session(Settings(data_dir=tmp_path / "user/data", cache_dir=tmp_path / "user/cache"))
    win = MainWindow(session)
    qtbot.addWidget(win)
    win.show()
    win.show_instruments()
    ws = win.instruments
    assert win.tabs.currentWidget() is ws
    # Without a project: the package's registry, read only.
    assert "read only" in ws.where.text()
    assert not ws.save_button.isEnabled() and not ws.make_button.isEnabled()
    assert ws.table.rowCount() == len(Registry.builtin().entries())
    assert ws.detail.currentIndex() == 0  # says to select an entry, not a blank form

    project = Project.create(tmp_path / "project")
    project.add(Run.open(make_bundle(tmp_path / "bundles")))  # a run on 2026-01-05
    win.model.open_project(project.root)
    assert ws.make_button.isEnabled()
    ws.make_project_registry()
    assert "its own registry" in ws.status.text()
    assert ws.save_button.isEnabled() and not ws.make_button.isEnabled()
    root = project.root / "instrument"
    assert Project.open(project.root).registry_path == root

    # An entry written by a workflow is added; it applies from tomorrow.
    ws.add_file(_new_camera_file(tmp_path))
    assert NEW in ws.status.text() and (root / f"camera/{NEW}.toml").is_file()
    assert ws.table.rowCount() == len(Registry.builtin().entries()) + 1
    ws.check()
    assert ws.status.text() == "Consistent."

    # Moving its date back over the run lists the run before anything is saved.
    ws.select(NEW)
    ws.set_date(date(2026, 1, 1))
    items = [ws.affected.item(i).text() for i in range(ws.affected.count())]
    assert items == [f"{project.run_ids()[0]} (2026-01-05): E40_49033158/2026-10_blackbody → {NEW}"]
    before = Registry(root).get(NEW).digest
    ws.reason.setText("apply the March fit to the January runs")
    ws.save()
    assert "out of date until they are processed again" in ws.status.text()
    entry = Registry(root).get(NEW)
    assert entry.entry.applies_from == date(2026, 1, 1) and entry.digest != before
    assert any("apply the March fit" in v for v in entry.entry.source.values())
    assert (root / f"camera/{NEW}.toml").read_text().startswith("# Written by a calibration")
    # The January runs now get the March fit, which the emissivity curve was not made with.
    ws.check()
    assert "Runs on 2026-01-05" in ws.status.text() and "Re-extract" in ws.status.text()
    # The values of an entry are never edited, only its date and description.
    ws.add_file(_new_camera_file(tmp_path))
    assert "never overwritten" in ws.status.text()
