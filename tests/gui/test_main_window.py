from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from pytestqt.qtbot import QtBot

from capa_analyze.gui.main_window import APP_TITLE, MainWindow


def test_window_opens_with_title_and_version(qtbot: QtBot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    assert window.windowTitle() == APP_TITLE
    assert window.welcome.isVisible() and not window.windowIcon().isNull()


def test_menus_exist(qtbot: QtBot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    titles = [action.text() for action in window.menuBar().actions()]
    assert titles == ["&File", "&Edit", "&View", "&Specimens", "&Instruments", "&Help"]


def test_plots_take_the_window_colours(qtbot: QtBot) -> None:
    import pyqtgraph as pg
    from PySide6.QtCore import Qt

    from capa_analyze.gui import colours

    window = MainWindow()
    qtbot.addWidget(window)
    assert pg.mkColor(pg.getConfigOption("background")) == colours.surface()
    assert window.mass.mass_widget.backgroundBrush().color() == colours.surface()
    # Eight fixed colours, then the same colours dashed: no two curves look alike.
    assert len({colours.series(i) for i in range(8)}) == 8
    assert colours.series(8) == colours.series(0)
    assert colours.series_style(0) == Qt.PenStyle.SolidLine
    assert colours.series_style(8) == Qt.PenStyle.DashLine


def test_greyed_tabs_say_what_they_need(qtbot: QtBot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    tabs = window.tabs
    review, compare = tabs.indexOf(window.review), tabs.indexOf(window.compare)
    assert not tabs.isTabEnabled(review) and "Open a run" in tabs.tabToolTip(review)
    assert not tabs.isTabEnabled(compare) and "Open a project" in tabs.tabToolTip(compare)
    specimens = tabs.indexOf(window.specimens)
    assert tabs.isTabEnabled(specimens) and tabs.tabToolTip(specimens) == ""


def test_the_welcome_page_offers_ways_in_and_recent_folders(qtbot: QtBot, tmp_path: Path) -> None:
    from capa_analyze.app.session import Session
    from capa_analyze.app.settings import Settings
    from capa_analyze.gui import links
    from capa_analyze.gui.widgets.welcome import short_version
    from capa_analyze.project import Project

    settings = Settings(data_dir=tmp_path / "data", cache_dir=tmp_path / "cache")
    project = tmp_path / "campaign"
    Project.create(project)
    settings.remember_project(project)
    window = MainWindow(Session(settings))
    qtbot.addWidget(window)
    page = window.welcome
    assert [b.text() for b in (page.open_run_button, page.open_project_button)] == [
        "Open run…",
        "Open project…",
    ]
    assert page.new_project_button.text() == "New project…"
    assert links.first_run() in page.guide.text()
    assert short_version("0.0.1.dev60+gd0f34ecb3.d20261122") == "0.0.1 (development build)"
    assert short_version("1.2.0") == "1.2.0"
    assert page.recent_runs.item(0).text() == "None yet"
    item = page.recent_projects.item(0)
    assert item is not None and item.text() == "campaign"
    page.recent_projects.itemActivated.emit(item)
    assert window.model.session.project is not None
    assert window.pages.currentWidget() is window.main_page
    # A project folder dropped or given at start opens as a project.
    assert window.open_folder(project)
