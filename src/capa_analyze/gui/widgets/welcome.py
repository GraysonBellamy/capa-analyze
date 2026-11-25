"""The page shown until a run or a project is open: what they are, how to start.

Three ways in (open a run, open a project, start a new project), the recent
projects and runs to open again, and a link to the guide to a first run.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from PySide6.QtCore import Qt, Signal, SignalInstance
from PySide6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from capa_analyze import __version__
from capa_analyze.gui import links

ROLE = Qt.ItemDataRole.UserRole


def short_version(version: str = __version__) -> str:
    """The version without build details: ``0.0.1 (development build)``."""
    public = version.split("+", 1)[0]
    if ".dev" in public:
        return public.split(".dev", 1)[0] + " (development build)"
    return public


class WelcomePage(QWidget):
    """Ways in, recent folders and the guide.

    Signals:
        openRunRequested: Open run was pressed.
        openProjectRequested: Open project was pressed.
        newProjectRequested: New project was pressed.
        recentRunChosen: A recent run was chosen; carries its folder.
        recentProjectChosen: A recent project was chosen; carries its folder.
    """

    openRunRequested = Signal()
    openProjectRequested = Signal()
    newProjectRequested = Signal()
    recentRunChosen = Signal(Path)
    recentProjectChosen = Signal(Path)

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        heading = QLabel(f"<h1>{title}</h1>")
        version = QLabel(f"Version {short_version()}")
        version.setToolTip(f"Full version: {__version__}")
        about = QLabel(
            "<p>A <b>run</b> is the folder one test was recorded into. Opening it shows what "
            "was recorded and changes nothing in it.</p>"
            "<p>A <b>project</b> is a folder of your own where results go. Processing a run, "
            "averaging and exporting need one; a project holds as many runs as you like.</p>"
        )
        about.setWordWrap(True)
        self.guide = QLabel(
            f"New here? <a href='{links.first_run()}'>Read the guide to a first run</a> "
            "(opens in your browser)."
        )
        self.guide.setOpenExternalLinks(True)

        self.open_run_button = QPushButton("Open run…")
        self.open_run_button.setToolTip("Open the folder a test was recorded into")
        self.open_run_button.clicked.connect(self.openRunRequested)
        self.open_project_button = QPushButton("Open project…")
        self.open_project_button.setToolTip("Open a project folder you or a colleague made")
        self.open_project_button.clicked.connect(self.openProjectRequested)
        self.new_project_button = QPushButton("New project…")
        self.new_project_button.setToolTip("Make a new project folder for results")
        self.new_project_button.clicked.connect(self.newProjectRequested)
        buttons = QHBoxLayout()
        for button in (self.open_run_button, self.open_project_button, self.new_project_button):
            buttons.addWidget(button)
        buttons.addStretch(1)

        self.recent_projects = self._recent_list(self.recentProjectChosen)
        self.recent_runs = self._recent_list(self.recentRunChosen)
        recent = QGridLayout()
        recent.addWidget(QLabel("<b>Recent projects</b>"), 0, 0)
        recent.addWidget(QLabel("<b>Recent runs</b>"), 0, 1)
        recent.addWidget(self.recent_projects, 1, 0)
        recent.addWidget(self.recent_runs, 1, 1)

        column = QWidget()
        column.setMaximumWidth(760)
        inner = QVBoxLayout(column)
        inner.addWidget(heading)
        inner.addWidget(version)
        inner.addWidget(about)
        inner.addLayout(buttons)
        inner.addSpacing(12)
        inner.addLayout(recent, 1)
        inner.addWidget(self.guide)
        outer = QHBoxLayout(self)
        outer.addStretch(1)
        outer.addWidget(column, 4)
        outer.addStretch(1)

    def _recent_list(self, chosen: SignalInstance) -> QListWidget:
        widget = QListWidget()
        widget.setToolTip("Double-click or press Enter to open")

        def activated(item: QListWidgetItem) -> None:
            folder = item.data(ROLE)
            if folder is not None:
                chosen.emit(Path(folder))

        widget.itemActivated.connect(activated)
        return widget

    def show_recent(self, projects: Sequence[Path], runs: Sequence[Path]) -> None:
        """List the recent folders, newest first."""
        for widget, folders in ((self.recent_projects, projects), (self.recent_runs, runs)):
            widget.clear()
            for folder in folders:
                item = QListWidgetItem(folder.name)
                item.setToolTip(str(folder))
                item.setData(ROLE, str(folder))
                widget.addItem(item)
            if not folders:
                empty = QListWidgetItem("None yet")
                empty.setFlags(Qt.ItemFlag.NoItemFlags)
                widget.addItem(empty)


__all__ = ["WelcomePage", "short_version"]
