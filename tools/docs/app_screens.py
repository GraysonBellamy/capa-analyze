"""Take the screenshots of the guide to a first run, from the app itself.

Opens CAPA Analyzer without a display on a synthetic run (the one the tests
use), goes through a first run and saves each screen into
``docs/using/images``. Run it after a change to the screens the guide shows:

    QT_QPA_PLATFORM=offscreen uv run python tools/docs/app_screens.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QWidget

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "using" / "images"
SIZE = (1366, 740)


def _wait(app: QApplication, done: Callable[[], bool], seconds: float = 300.0) -> None:
    end = time.monotonic() + seconds
    while not done():
        if time.monotonic() > end:
            raise TimeoutError("the app did not finish in time")
        app.processEvents()
        time.sleep(0.02)
    for _ in range(20):
        app.processEvents()


def _save(app: QApplication, widget: QWidget, name: str) -> None:
    for _ in range(20):
        app.processEvents()
    widget.grab().save(str(OUT / name))
    print(f"wrote {OUT / name}")


def main() -> None:
    """Write the screenshots."""
    app = QApplication(sys.argv[:1])
    from capa_analyze.app.session import Session  # noqa: PLC0415 (after the app exists)
    from capa_analyze.app.settings import Settings  # noqa: PLC0415
    from capa_analyze.gui.main_window import MainWindow  # noqa: PLC0415
    from capa_analyze.gui.widgets.new_folder_dialog import NewFolderDialog  # noqa: PLC0415
    from capa_analyze.testing import BundleSpec, make_bundle  # noqa: PLC0415

    OUT.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="capa-screens-"))
    bundle = make_bundle(tmp / "runs", BundleSpec())
    session = Session(Settings(data_dir=tmp / "user", cache_dir=tmp / "cache"))
    window = MainWindow(session)
    window.layout_file = lambda: tmp / "window.ini"  # type: ignore[method-assign]
    window.resize(*SIZE)
    window.show()
    _save(app, window, "welcome.png")

    window.open_bundle(bundle)
    _wait(app, lambda: window.model.ir_ready)
    _save(app, window, "review-new.png")

    dialog = NewFolderDialog(
        "Where should results go?",
        "Results are kept in a project folder of your own, never in the run's folder. A "
        "project holds as many runs as you like; File, Open recent project opens it again.",
        "capa-analysis",
        tmp,
        "Create project folder",
        window,
    )
    dialog.show()
    _save(app, dialog, "results-folder.png")
    dialog.close()

    model = window.model
    model.create_project(tmp / "capa-analysis")
    model.apply()
    _wait(app, lambda: model.job is not None and model.job.done and not model.busy())
    _wait(app, model.has_result)
    window.tabs.setCurrentWidget(window.review)
    _save(app, window, "review-processed.png")
    window.tabs.setCurrentWidget(window.ir)
    _save(app, window, "ir.png")
    window.tabs.setCurrentWidget(window.mass)
    _save(app, window, "mass.png")
    window.show_export()
    _save(app, window, "export.png")
    window.close()


if __name__ == "__main__":
    main()
