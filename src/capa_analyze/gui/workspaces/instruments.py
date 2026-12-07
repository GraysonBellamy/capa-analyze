"""The Instruments workspace: the instrument registry a project's runs are processed with.

Left, the entries (kind, id, the two dates, digest); right, the selected
entry's file and its two editable fields, ``applies_from`` and the
description, with a reason. Changing the date lists the project's runs whose
entry would change before anything is saved. Entries written by a
calibration workflow are added from their file. The package's own registry
is shown read only; a project gets its own copy with one button.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

from PySide6.QtCore import QDate, Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDateEdit,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.gui.messages import StatusLine
from capa_analyze.gui.viewmodels.instruments import InstrumentsModel

COLUMNS = ("Kind", "Id", "Applies from", "Measured on", "Checksum")


def _qdate(d: date) -> QDate:
    return QDate(d.year, d.month, d.day)


def _pydate(d: QDate) -> date:
    return date(d.year(), d.month(), d.day())


class InstrumentsWorkspace(QWidget):
    """Browse, check and change the instrument registry."""

    def __init__(self, model: InstrumentsModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.model = model
        self.where = QLabel()
        self.where.setWordWrap(True)
        self.make_button = QPushButton("Give this project its own registry")
        self.make_button.clicked.connect(self.make_project_registry)
        self.add_button = QPushButton("Add entry from file…")
        self.add_button.clicked.connect(self.choose_file)
        self.check_button = QPushButton("Check consistency")
        self.check_button.clicked.connect(self.check)
        top = QHBoxLayout()
        top.addWidget(self.where, 1)
        for b in (self.make_button, self.add_button, self.check_button):
            top.addWidget(b)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(list(COLUMNS))
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.itemSelectionChanged.connect(self._selected)

        self.file = QPlainTextEdit()
        self.file.setReadOnly(True)
        self.applies = QDateEdit()
        self.applies.setCalendarPopup(True)
        self.applies.setDisplayFormat("yyyy-MM-dd")
        self.applies.dateChanged.connect(self._date_changed)
        self.description = QLineEdit()
        self.reason = QLineEdit()
        self.reason.setPlaceholderText("Why (optional)")
        self.affected = QListWidget()
        self.save_button = QPushButton("Save change")
        self.save_button.clicked.connect(self.save)
        form = QFormLayout()
        form.addRow("Applies from", self.applies)
        form.addRow("Description", self.description)
        form.addRow("Reason", self.reason)
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.addWidget(self.file, 2)
        right_layout.addLayout(form)
        right_layout.addWidget(QLabel("Runs of the project whose entry would change"))
        right_layout.addWidget(self.affected, 1)
        right_layout.addWidget(self.save_button, alignment=Qt.AlignmentFlag.AlignRight)

        # Until an entry is selected, the right side says what it is for.
        empty = QLabel(
            "Select an entry on the left to see its file, change the date it applies from or "
            "its description, and see which of the project's runs that would change."
        )
        empty.setWordWrap(True)
        empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.detail = QStackedWidget()
        self.detail.addWidget(empty)
        self.detail.addWidget(right)
        split = QSplitter()
        split.setObjectName("instruments_main")
        split.addWidget(self.table)
        split.addWidget(self.detail)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        self.status = StatusLine()
        self.status.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(split, 1)
        layout.addWidget(self.status)
        self._current: str | None = None
        model.changed.connect(self.refresh)
        self.refresh()

    # Showing

    def refresh(self) -> None:
        """Reload the registry's entries."""
        try:
            reg = self.model.registry()
            rows = self.model.rows()
        except CapaAnalyzeError as exc:
            self.where.setText(f"The registry cannot be read: {exc}")
            self.table.setRowCount(0)
            return
        writable = self.model.writable
        project = self.model.project
        self.where.setText(
            f"Registry: {reg.root}"
            + ("" if writable else " — the package's own, read only")
            + ("" if project is None else f" (project {project.name})")
        )
        self.make_button.setEnabled(project is not None and project.registry_path is None)
        for w in (self.add_button, self.save_button, self.applies, self.description, self.reason):
            w.setEnabled(writable)
        self.table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            values = (r["kind"], r["id"], r["applies_from"], r["measured_on"], r["sha256"][:12])
            for j, v in enumerate(values):
                self.table.setItem(i, j, QTableWidgetItem(v))
        self.table.resizeColumnsToContents()
        if self._current is not None and any(r["id"] == self._current for r in rows):
            self.select(self._current)

    def select(self, entry_id: str) -> None:
        """Select an entry by id."""
        for i in range(self.table.rowCount()):
            item = self.table.item(i, 1)
            if item is not None and item.text() == entry_id:
                self.table.selectRow(i)
                self._show(entry_id)
                return
        raise KeyError(entry_id)

    def _selected(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if rows:
            item = self.table.item(rows[0].row(), 1)
            if item is not None:
                self._show(item.text())

    def _show(self, entry_id: str) -> None:
        self._current = entry_id
        self.detail.setCurrentIndex(1)
        loaded = self.model.entry(entry_id)
        self.file.setPlainText(self.model.text(entry_id))
        self.applies.blockSignals(True)
        self.applies.setDate(_qdate(loaded.entry.applies_from))
        self.applies.blockSignals(False)
        self.description.setText(loaded.entry.description)
        self.reason.clear()
        self.affected.clear()

    def _date_changed(self) -> None:
        if self._current is None:
            return
        self.affected.clear()
        runs = self.model.affected(self._current, _pydate(self.applies.date()))
        for a in runs:
            self.affected.addItem(
                f"{a.run_id} ({a.run_date.isoformat()}): {a.before or 'none'} → {a.after or 'none'}"
            )
        if not runs:
            self.affected.addItem("none")

    # Changing

    def set_date(self, day: date) -> None:
        """Set the applies-from date (as a person would in the field)."""
        self.applies.setDate(_qdate(day))

    def save(self) -> None:
        """Save the selected entry's date and description."""
        if self._current is None:
            self.status.error("Select an entry first.")
            return
        try:
            saved = self.model.save(
                self._current,
                applies_from=_pydate(self.applies.date()),
                description=self.description.text(),
                reason=self.reason.text(),
            )
        except CapaAnalyzeError as exc:
            self.status.error(str(exc))
            return
        self.status.say(
            f"Saved {saved.id}. The runs that use it are out of date until they are "
            "processed again."
        )

    def choose_file(self) -> None:
        """Pick an entry file written by a calibration workflow and add it."""
        path, _ = QFileDialog.getOpenFileName(self, "Add a registry entry", "", "Entry (*.toml)")
        if path:
            self.add_file(Path(path))

    def add_file(self, path: Path) -> None:
        """Add an entry file."""
        try:
            added = self.model.add_file(path)
        except CapaAnalyzeError as exc:
            self.status.error(str(exc))
            return
        self.status.say(f"Added {added.id}, applying from {added.entry.applies_from}.")
        self.select(added.id)

    def check(self) -> None:
        """Check every entry and the set each of the project's run dates gets."""
        try:
            problems = self.model.problems()
        except CapaAnalyzeError as exc:
            problems = [str(exc)]
        self.status.say("Consistent.") if not problems else self.status.error("\n".join(problems))

    def make_project_registry(self) -> None:
        """Copy the package's registry into the project and use it."""
        try:
            reg = self.model.make_project_registry()
        except CapaAnalyzeError as exc:
            self.status.error(str(exc))
            return
        self.status.say(f"The project now uses its own registry at {reg.root}.")


__all__ = ["InstrumentsWorkspace"]
