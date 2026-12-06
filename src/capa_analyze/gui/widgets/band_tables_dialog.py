"""Which band tables found in a folder to import.

One row per ``.npz`` file: the run it is for and what importing it would do.
A new table for one of the project's runs is ticked; a table imported already,
one for a run the project does not have, and a file that is not a band table
cannot be ticked. A run uses its imported table when its recipe names it
(``ir.radiometry.background.provider = "band_table"``).
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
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

from capa_analyze.app.inputs import FoundTable


class BandTablesDialog(QDialog):
    """Choose which of the band tables found to import."""

    def __init__(
        self, folder: Path, found: list[FoundTable], parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Import band tables")
        self.resize(820, 400)
        tables = sum(1 for f in found if f.run_id is not None)
        self.heading = QLabel(
            f"{folder}: {len(found)} file{'s' if len(found) != 1 else ''}, {tables} for runs of "
            "this project. A run uses its imported table when its recipe names it "
            '(ir.radiometry.background.provider = "band_table"); by default the background '
            "is the run's own camera bands."
        )
        self.heading.setWordWrap(True)
        self.table = QTreeWidget()
        self.table.setRootIsDecorated(False)
        self.table.setHeaderLabels(["Import", "Run", "File", "What importing does"])
        self.rows: list[tuple[QTreeWidgetItem, FoundTable]] = []
        for f in found:
            item = QTreeWidgetItem(["", f.run_id or "", f.path.name, f.note])
            item.setToolTip(3, f.note)
            if f.can_import:
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(0, Qt.CheckState.Checked)
            else:
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
            self.table.addTopLevelItem(item)
            self.rows.append((item, f))
        for column in range(3):
            self.table.resizeColumnToContents(column)
        self.table.itemChanged.connect(lambda _item, _column: self._update())
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.import_button = QPushButton("Import")
        self.import_button.setDefault(True)
        self.buttons.addButton(self.import_button, QDialogButtonBox.ButtonRole.AcceptRole)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(self.heading)
        layout.addWidget(self.table, 1)
        layout.addWidget(self.buttons)
        self._update()

    def chosen(self) -> list[FoundTable]:
        """The tables ticked."""
        return [f for item, f in self.rows if item.checkState(0) == Qt.CheckState.Checked]

    def _update(self) -> None:
        n = len(self.chosen())
        self.import_button.setText(f"Import {n} table{'s' if n != 1 else ''}" if n else "Import")
        self.import_button.setEnabled(bool(n))


__all__ = ["BandTablesDialog"]
