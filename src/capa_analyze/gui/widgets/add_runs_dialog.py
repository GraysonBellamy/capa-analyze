"""What a search for runs found, and which to add to the project.

One row per bundle found, with what adding it would do: new runs and runs that
moved here are ticked; a run already in the project, or a manifest that cannot
be read, cannot be ticked; another copy of a run the project has is left
unticked (ticking it switches the project to that copy). Folders with no run
in them are listed as skipped. Nothing is written until Add.
"""

from __future__ import annotations

from collections import Counter

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from capa_analyze.app.scan import Found, Scan
from capa_analyze.gui import colours

SKIPPED_SHOWN = 6
"""Skipped folders named in the line; the rest are in its tooltip."""


class AddRunsDialog(QDialog):
    """Choose which of the bundles found to add."""

    def __init__(self, scan: Scan, project_name: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.scan = scan
        self.setWindowTitle(f"Add runs to {project_name}")
        self.resize(900, 480)
        runs = len(scan.found)
        skipped = len(scan.skipped)
        heading = f"Searched {scan.folder}: {runs} run{'s' if runs != 1 else ''}"
        if skipped:
            heading += f", {skipped} folder{'s' if skipped != 1 else ''} with no run"
        self.heading = QLabel(heading)
        self.heading.setWordWrap(True)
        self.table = QTreeWidget()
        self.table.setRootIsDecorated(False)
        self.table.setHeaderLabels(["Add", "Run", "Started", "Group", "What adding does"])
        self.rows: list[tuple[QTreeWidgetItem, Found]] = []
        for found in scan.found:
            started = "" if found.started_utc is None else f"{found.started_utc:%Y-%m-%d %H:%M}"
            item = QTreeWidgetItem(["", found.label, started, found.group or "", found.note])
            item.setToolTip(1, f"{found.run_id}\n{found.path}")
            item.setToolTip(4, found.note)
            if found.can_add:
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                state = Qt.CheckState.Checked if found.added_by_default else Qt.CheckState.Unchecked
                item.setCheckState(0, state)
            else:
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
            if found.kind in ("different", "unreadable"):
                item.setForeground(4, QBrush(colours.state_colour("error")))
            self.table.addTopLevelItem(item)
            self.rows.append((item, found))
        for column in range(4):
            self.table.resizeColumnToContents(column)
        self.table.itemChanged.connect(lambda _item, _column: self._update())
        names = [str(p.relative_to(scan.folder)) for p in scan.skipped]
        shown = ", ".join(names[:SKIPPED_SHOWN]) + (", …" if len(names) > SKIPPED_SHOWN else "")
        self.skipped = QLabel(f"Skipped {skipped} folders with no run in them: {shown}")
        self.skipped.setToolTip("\n".join(names))
        self.skipped.setWordWrap(True)
        self.skipped.setVisible(bool(names))
        self.problem = QLabel("")
        self.problem.setStyleSheet(colours.error_style())
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.add_button = QPushButton("Add")
        self.add_button.setDefault(True)
        self.buttons.addButton(self.add_button, QDialogButtonBox.ButtonRole.AcceptRole)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(self.heading)
        layout.addWidget(self.table, 1)
        layout.addWidget(self.skipped)
        layout.addWidget(self.problem)
        layout.addWidget(self.buttons)
        self._update()

    def chosen(self) -> list[Found]:
        """The bundles ticked."""
        return [f for item, f in self.rows if item.checkState(0) == Qt.CheckState.Checked]

    def set_chosen(self, run_paths: set[str]) -> None:
        """Tick exactly the bundles at these paths (for scripts and tests)."""
        for item, found in self.rows:
            if found.can_add:
                checked = str(found.path) in run_paths
                item.setCheckState(0, Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)

    def _update(self) -> None:
        chosen = self.chosen()
        twice = [run for run, n in Counter(f.run_id for f in chosen).items() if n > 1]
        if twice:
            self.problem.setText(f"Two copies of {twice[0]} are ticked. Tick one.")
        else:
            self.problem.setText("")
        n = len(chosen)
        self.add_button.setText(f"Add {n} run{'s' if n != 1 else ''}" if n else "Add")
        self.add_button.setEnabled(bool(chosen) and not twice)


__all__ = ["AddRunsDialog"]
