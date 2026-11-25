"""Shared set-up for the desktop-app tests."""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from capa_analyze.gui.main_window import MainWindow


@pytest.fixture(autouse=True)
def _quit_without_asking(monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows closed at the end of a test drop changes not applied without asking.

    A test that checks the question patches ``ask_quit_with_changes`` itself.
    """
    monkeypatch.setattr(MainWindow, "ask_quit_with_changes", lambda self, run_id, changes: True)
