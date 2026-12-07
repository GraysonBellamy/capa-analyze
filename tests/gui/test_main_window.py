from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtGui import QFontInfo
from PySide6.QtWidgets import QApplication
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
    assert titles == ["&File", "&Edit", "&View", "&Run", "&Help"]
    # What acts on the open run, or the project, is greyed until there is one.
    assert not window.add_action.isEnabled() and not window.pack_action.isEnabled()
    assert not window.export_action.isEnabled()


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


def test_help_leads_to_the_guide_the_findings_and_a_report(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtGui import QGuiApplication

    from capa_analyze.gui import links
    from capa_analyze.gui.widgets.facts_panel import findings_html

    window = MainWindow()
    qtbot.addWidget(window)
    from PySide6.QtWidgets import QMenu

    help_menu = window.menuBar().actions()[-1].menu()
    assert isinstance(help_menu, QMenu)
    texts = [a.text() for a in help_menu.actions() if not a.isSeparator()]
    assert texts == [
        "&User guide",
        "What the &findings mean",
        "&Instrument nomenclature",
        "&Keyboard shortcuts",
        "&Report a problem…",
        "&Copy diagnostics",
        "&About",
    ]
    opened: list[str] = []

    def opening(url: str) -> bool:
        opened.append(url)
        return True

    monkeypatch.setattr(links, "open_link", opening)
    help_menu.actions()[0].trigger()
    help_menu.actions()[1].trigger()
    help_menu.actions()[2].trigger()
    assert opened == [links.user_guide(), links.finding(), links.nomenclature()]
    window.copy_diagnostics()
    text = QGuiApplication.clipboard().text()
    assert text.startswith("capa-analyze ") and "Optional features" in text and "Log file" in text
    # A finding's code links to its own entry.
    html = findings_html([{"severity": "warning", "code": "DRY_MASS_SOURCE", "message": "m"}], [])
    assert links.finding("DRY_MASS_SOURCE") in html
    assert links.finding("DRY_MASS_SOURCE").endswith("/reference/qa-codes/#dry_mass_source")


def test_the_app_writes_a_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import logging

    from capa_analyze.gui import main
    from capa_analyze.gui.main import _excepthook, start_log

    told: list[str] = []
    monkeypatch.setattr(main, "tell_user", lambda error, path: told.append(str(error)))

    path = tmp_path / "logs" / "capa-analyzer.log"
    root = logging.getLogger("capa_analyze")
    before = list(root.handlers)
    try:
        start_log(path, crashes=False)
        start_log(path, crashes=False)  # started twice: still one handler
        assert len(root.handlers) == len(before) + 1
        try:
            raise ValueError("boom")
        except ValueError as exc:
            _excepthook(path)(ValueError, exc, exc.__traceback__)
        for handler in root.handlers:
            handler.flush()
        text = path.read_text(encoding="utf-8")
        assert "Unexpected error" in text and "ValueError: boom" in text
        assert told == ["boom"]
    finally:
        for handler in list(root.handlers):
            if handler not in before:
                root.removeHandler(handler)
                handler.close()


def test_the_window_fits_a_laptop_screen(qtbot: QtBot, tmp_path: Path, bundle: Path) -> None:
    from capa_analyze.app.session import Session
    from capa_analyze.app.settings import Settings

    session = Session(Settings(data_dir=tmp_path / "data", cache_dir=tmp_path / "cache"))
    window = MainWindow(session)
    qtbot.addWidget(window)
    window.show()
    window.model.create_project(tmp_path / "project")
    assert window.open_bundle(bundle)
    window.mass.advanced.setChecked(True)
    # A 1366 × 768 screen less the taskbar and the title bar. The tabs are as wide as
    # their widest page, so each page's own size is listed when the window is too big.
    font = QApplication.font()
    where = (
        f"{QApplication.style().name()} style, {QFontInfo(font).family()} "
        f"{font.pointSizeF()} pt, {window.logicalDpiX()} dpi"
    )
    pages = {
        window.tabs.tabText(i): page.minimumSizeHint().toTuple()
        for i in range(window.tabs.count())
        if (page := window.tabs.widget(i)) is not None
    }
    for i in range(window.tabs.count()):
        window.tabs.setCurrentIndex(i)
        smallest = window.minimumSizeHint()
        assert smallest.width() <= 1300 and smallest.height() <= 680, (
            f"{where}: on {window.tabs.tabText(i)} the window needs {smallest.toTuple()}; "
            f"pages {pages}"
        )
    assert window.width() <= 1400 and window.height() <= 900


def test_the_window_remembers_its_layout(qtbot: QtBot, tmp_path: Path, bundle: Path) -> None:
    from capa_analyze.app.session import Session
    from capa_analyze.app.settings import Settings

    def new_window() -> MainWindow:
        session = Session(Settings(data_dir=tmp_path / "data", cache_dir=tmp_path / "cache"))
        window = MainWindow(session)
        qtbot.addWidget(window)
        window.show()
        return window

    first = new_window()
    assert first.open_bundle(bundle)
    first.tabs.setCurrentWidget(first.mass)
    first.mass.layer_actions["band"].setChecked(True)
    first.review.plots.layer_actions["steps"].setChecked(False)
    first.channels.kelvin.setChecked(True)
    first.resize(1100, 700)
    first.close()

    second = new_window()
    # The test screen is narrower than the window, so Qt keeps the width on it.
    assert second.height() == first.height() == 700
    assert second.mass.layer_actions["band"].isChecked()
    assert not second.review.plots.layer_actions["steps"].isChecked()
    assert second.channels.kelvin.isChecked()
    assert second.open_bundle(bundle)
    assert second.tabs.currentWidget() is second.mass  # the tab in view last time


def test_splitters_keep_their_names_and_orientation_across_tab_switches(
    qtbot: QtBot, tmp_path: Path, bundle: Path
) -> None:
    from PySide6.QtCore import QSettings, Qt
    from PySide6.QtWidgets import QSplitter

    from capa_analyze.app.session import Session
    from capa_analyze.app.settings import Settings

    def new_window() -> MainWindow:
        session = Session(Settings(data_dir=tmp_path / "data", cache_dir=tmp_path / "cache"))
        window = MainWindow(session)
        qtbot.addWidget(window)
        window.show()
        return window

    first = new_window()
    for name, workspace in first._workspaces().items():
        names = [s.objectName() for s in workspace.findChildren(QSplitter)]
        assert all(names), f"unnamed splitter in {name}"
        assert len(names) == len(set(names)), f"duplicate splitter name in {name}: {names}"

    assert first.open_bundle(bundle)
    first.tabs.setCurrentWidget(first.ir)
    first.ir.side_tabs.setCurrentWidget(first.ir.cavity_panel)
    first.close()

    # Reopening on Temperature must not mix up splitters across side tabs.
    second = new_window()
    temp_plots = second.ir.findChild(QSplitter, "ir_temperature_plots")
    cavity_panes = second.ir.findChild(QSplitter, "ir_cavity_panes")
    assert temp_plots is not None and temp_plots.orientation() == Qt.Orientation.Vertical
    assert cavity_panes is not None and cavity_panes.orientation() == Qt.Orientation.Vertical
    second.close()

    # Even a saved state with the wrong orientation is rejected on restore.
    wrong = QSplitter(Qt.Orientation.Horizontal)
    store = QSettings(str(tmp_path / "data" / "window.ini"), QSettings.Format.IniFormat)
    store.setValue("splitters/ir/ir_temperature_plots", wrong.saveState())
    store.sync()

    third = new_window()
    restored = third.ir.findChild(QSplitter, "ir_temperature_plots")
    assert restored is not None and restored.orientation() == Qt.Orientation.Vertical


def test_guidance_is_in_the_normal_text_colour(qtbot: QtBot) -> None:
    from PySide6.QtGui import QPalette

    window = MainWindow()
    qtbot.addWidget(window)
    for label in (window.review.plots.key,):
        assert label.foregroundRole() == QPalette.ColorRole.WindowText
        assert "placeholder" not in label.styleSheet()


def test_menus_show_hover_text(qtbot: QtBot) -> None:
    from PySide6.QtWidgets import QMenu

    window = MainWindow()
    qtbot.addWidget(window)
    menus = window.menuBar().findChildren(QMenu)
    assert menus and all(m.toolTipsVisible() for m in menus)
    assert window.band_tables_action.toolTip().startswith("Import the cavity model")


def test_keyboard_shortcuts(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    from capa_analyze.gui import main_window

    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    window.pages.setCurrentWidget(window.main_page)
    specimens = window.tabs.indexOf(window.specimens)
    window._go_to_tab(specimens)
    assert window.tabs.currentIndex() == specimens
    window._go_to_tab(window.tabs.indexOf(window.mass))  # greyed: no run open
    assert window.tabs.currentIndex() == specimens
    assert window.apply_action.shortcut().toString() == "Ctrl+Return"
    assert not window.apply_action.isEnabled()
    keys = [k for k, _ in main_window.SHORTCUTS]
    assert "Ctrl+Return" in keys and "Space" in keys and "Ctrl+Shift+O" in keys


def test_every_message_is_kept_and_errors_are_marked(qtbot: QtBot) -> None:
    from capa_analyze.gui import colours
    from capa_analyze.gui.messages import LOG, StatusLine

    window = MainWindow()
    qtbot.addWidget(window)
    window.say("Added 3 runs to the project.")
    line = StatusLine()
    qtbot.addWidget(line)
    line.error("The group could not be averaged: no result")
    assert line.text().startswith("⚠ ") and colours.state("error") in line.styleSheet()
    line.setText("Averaging…")
    assert line.styleSheet() == ""  # a passing state is not marked
    recent = [m.line() for m in LOG.messages[-2:]]
    assert recent[0].endswith("Added 3 runs to the project.")
    assert "⚠ The group could not be averaged" in recent[1]
    view = window.menuBar().actions()[2].menu()
    assert view is not None and "&Messages" in [a.text() for a in view.actions()]  # type: ignore[attr-defined]


def test_results_and_times_in_words() -> None:
    from capa_analyze.gui.names import local_time, when_processed
    from capa_analyze.gui.widgets.facts_panel import TERMS, facts_html

    shown = when_processed("2026-11-25T141440_0160d3")
    assert "Nov 2026" in shown and ":" in shown and "0160d3" not in shown
    assert when_processed("odd-id") == "odd-id"
    assert "Jan 2026" in local_time("2026-01-05T12:00:00Z")
    facts = {
        "run_id": "R",
        "sample": "S",
        "material": "Red Oak",
        "operator": "O",
        "started_utc": "2026-01-05T12:00:00Z",
        "duration_s": 60.0,
    }
    health = {
        "state": "sealed",
        "sealed": True,
        "missing": [],
        "extra": [],
        "side_files": [],
        "qa": [],
    }
    html = facts_html(facts, health, None)
    assert "term:Seal" in html and "Started (UTC)" not in html and "Seal" in TERMS


def test_the_tabs_show_their_three_groups(qtbot: QtBot) -> None:
    from capa_analyze.gui.widgets.grouped_tabs import GroupedTabBar

    window = MainWindow()
    qtbot.addWidget(window)
    bar = window.tabs.tabBar()
    assert isinstance(bar, GroupedTabBar)
    assert [bar.groups[i] for i in sorted(bar.groups)] == ["Run", "Project", "Lab"]
    assert bar.tabText(sorted(bar.groups)[1]) == "Compare" and not bar.expanding()
    # The first tab of a group is wider by the room for the group's name.
    review = window.tabs.indexOf(window.review)
    assert bar.tabSizeHint(review).width() > bar.fontMetrics().horizontalAdvance("RunReview")


def test_the_app_links_to_pages_that_exist() -> None:
    from capa_analyze.core.quality import QaCode
    from capa_analyze.gui import links

    docs = Path(__file__).resolve().parents[2] / "docs"
    root = links.docs()
    for url in (links.user_guide(), links.first_run(), links.finding(), links.nomenclature()):
        page = url.removeprefix(root).strip("/")
        assert (docs / page / "index.md").is_file() or (docs / f"{page}.md").is_file(), url
    qa_page = (docs / "reference" / "qa-codes.md").read_text(encoding="utf-8")
    missing = [c.name for c in QaCode if f"{{#{c.name.lower()}}}" not in qa_page]
    assert not missing, missing
