"""Start the desktop application.

The app writes a log file in the user's data folder (About names it). Started
from the desktop shortcut there is no console, so anything that goes wrong,
even while starting, is written there; once the window is up, an unexpected
error also says so on screen, once, with the log's place.
"""

from __future__ import annotations

import contextlib
import faulthandler
import logging
import sys
import traceback
from collections.abc import Sequence
from logging.handlers import RotatingFileHandler
from pathlib import Path
from types import TracebackType
from typing import IO, Any

from capa_analyze.app.settings import Settings

LOG_NAME = "capa-analyzer.log"
log = logging.getLogger("capa_analyze.gui")
_fault_files: list[IO[str]] = []  # kept open for the crash handler


def log_file() -> Path:
    """Where the desktop app writes its log."""
    return Settings().data_dir / LOG_NAME


def start_log(path: Path, crashes: bool = True) -> None:
    """Write the app's log to ``path`` (three files of 1 MB at most) and, with
    ``crashes``, a hard crash's trace to a file beside it."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(path, maxBytes=1 << 20, backupCount=2, encoding="utf-8")
    except OSError:
        return  # no log is better than no app
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger("capa_analyze")
    for old in list(root.handlers):  # started twice (a failed start): one handler
        if isinstance(old, RotatingFileHandler) and Path(old.baseFilename) == path:
            root.removeHandler(old)
            old.close()
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    if not crashes:
        return
    try:
        crash = path.with_suffix(".crash.log").open("a", encoding="utf-8")
    except OSError:
        return
    _fault_files.append(crash)
    faulthandler.enable(crash)


def _excepthook(path: Path) -> Any:
    shown = False

    def hook(kind: type[BaseException], value: BaseException, tb: TracebackType | None) -> None:
        nonlocal shown
        log.error("Unexpected error", exc_info=(kind, value, tb))
        traceback.print_exception(kind, value, tb)
        if shown:
            return
        shown = True
        with contextlib.suppress(Exception):  # the hook must never raise
            tell_user(value, path)

    return hook


def tell_user(error: BaseException, path: Path) -> None:
    """Say on screen that something went wrong and where the details are."""
    # Imported here: the hook may run before Qt could be imported at all.
    from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: PLC0415

    if QApplication.instance() is not None:
        QMessageBox.warning(
            None,
            "Something went wrong",
            f"{error}\n\nThe details are in the log file:\n{path}\n\n"
            "Help, Report a problem says how to report it.",
        )


def run_gui(argv: Sequence[str] | None = None, open_path: Path | None = None) -> int:
    """Open the main window and run the Qt event loop.

    Args:
        argv: Arguments for Qt. Defaults to ``sys.argv``.
        open_path: A run bundle or a project folder to open once the window is up.

    Returns:
        The exit code of the event loop.
    """
    # Imported here, so a failure to import them is caught by main() and logged.
    from PySide6.QtWidgets import QApplication  # noqa: PLC0415

    from capa_analyze import __version__  # noqa: PLC0415
    from capa_analyze.gui.main_window import APP_TITLE, MainWindow  # noqa: PLC0415

    path = log_file()
    start_log(path)
    log.info("CAPA Analyzer %s starting", __version__)
    sys.excepthook = _excepthook(path)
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
        window.open_folder(open_path)
    code = qt_app.exec()
    log.info("CAPA Analyzer closed (%s)", code)
    return code


def main() -> None:
    """Entry point of the ``capa-analyzer`` windowed launcher (desktop shortcut).

    An optional argument names a run bundle or a project folder to open. A failure
    to start is written to the log file, as there is no console to show it.
    """
    args = sys.argv[1:]
    try:
        code = run_gui(sys.argv[:1], open_path=Path(args[0]) if args else None)
    except Exception:
        path = log_file()
        start_log(path)
        log.exception("CAPA Analyzer could not start")
        raise SystemExit(1) from None
    raise SystemExit(code)
