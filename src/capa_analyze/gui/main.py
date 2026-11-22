"""Start the desktop application."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

from PySide6.QtWidgets import QApplication

from capa_analyze.gui.main_window import APP_TITLE, MainWindow
from capa_analyze.project.project import PROJECT_FILE


def run_gui(argv: Sequence[str] | None = None, open_path: Path | None = None) -> int:
    """Open the main window and run the Qt event loop.

    Args:
        argv: Arguments for Qt. Defaults to ``sys.argv``.
        open_path: A run bundle or a project folder to open once the window is up.

    Returns:
        The exit code of the event loop.
    """
    existing = QApplication.instance()
    qt_app = (
        existing
        if isinstance(existing, QApplication)
        else QApplication(list(sys.argv if argv is None else argv))
    )
    qt_app.setApplicationName(APP_TITLE)
    qt_app.setOrganizationName("UMD CAPA")
    window = MainWindow()
    window.show()
    if open_path is not None:
        if (open_path / PROJECT_FILE).is_file():
            window.open_project(open_path)
        else:
            window.open_bundle(open_path)
    return qt_app.exec()


def main() -> None:
    """Entry point of the ``capa-analyzer`` windowed launcher (desktop shortcut).

    An optional argument names a run bundle or a project folder to open.
    """
    args = sys.argv[1:]
    raise SystemExit(run_gui(sys.argv[:1], open_path=Path(args[0]) if args else None))
