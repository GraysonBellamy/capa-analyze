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
