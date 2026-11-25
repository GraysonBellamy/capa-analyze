from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from pytestqt.qtbot import QtBot

import capa_analyze
from capa_analyze.gui.main_window import APP_TITLE, MainWindow


def test_window_opens_with_title_and_version(qtbot: QtBot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    assert window.windowTitle() == APP_TITLE
    assert capa_analyze.__version__ in window.welcome.text()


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
