"""Shared set-up for the desktop-app tests."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from capa_analyze.gui.main_window import MainWindow


@pytest.fixture(autouse=True)
def _layout_in_tmp(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Windows keep their layout in the test's folder, never the user's."""
    monkeypatch.setattr(MainWindow, "layout_file", lambda self: tmp_path / "window.ini")


@pytest.fixture(autouse=True)
def _quit_without_asking(monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows closed at the end of a test drop changes not applied without asking.

    A test that checks the question patches ``ask_quit_with_changes`` itself.
    """
    monkeypatch.setattr(MainWindow, "ask_quit_with_changes", lambda self, run_id, changes: True)


@pytest.fixture(autouse=True)
def _failures_as_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """The list of runs not processed goes through show_error, which tests capture,
    rather than a dialog that would wait for a click."""
    monkeypatch.setattr(
        MainWindow,
        "show_failures",
        lambda self, lines: self.show_error("Some runs were not processed", "\n".join(lines)),
    )


@pytest.fixture(autouse=True)
def _kelvin_to_start() -> None:
    """Each test starts with temperatures in kelvin (the app keeps one unit for all)."""
    from capa_analyze.gui.units import TEMPERATURE

    TEMPERATURE.set_kelvin(True)
