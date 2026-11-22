"""Add photos, measurements and notes to a run after the test.

The dialog only gathers what to add. Writing is done by the application layer,
into a new sealed folder under ``addenda/``; the recording is not touched.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from capa_analyze.bundle.addenda import Measurement, NewFile, Observation, guess_kind


@dataclass
class AdditionInput:
    """What the user asked to add."""

    reason: str
    files: list[NewFile] = field(default_factory=list)
    adopt: list[str] = field(default_factory=list)
    measurements: list[Measurement] = field(default_factory=list)
    observations: list[Observation] = field(default_factory=list)


def _table(headers: Sequence[str]) -> QTableWidget:
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(list(headers))
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.verticalHeader().hide()
    table.setMinimumHeight(110)
    return table


def _text(table: QTableWidget, row: int, col: int) -> str:
    item = table.item(row, col)
    return item.text().strip() if item is not None else ""


def _number(text: str) -> float:
    return float(text.replace(",", "."))


class AdditionDialog(QDialog):
    """Gather files, adopted files, measurements and notes, with an optional reason."""

    def __init__(self, adoptable: Sequence[str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Add to this run after the test")
        self.resize(720, 640)
        self.result_input: AdditionInput | None = None

        intro = QLabel(
            "Photos, weighings and notes made after the test are kept with the run in their "
            "own sealed folder. The recorded data and its seal are not changed."
        )
        intro.setWordWrap(True)
        self.reason = QLineEdit()
        self.reason.setPlaceholderText(
            "Optional note (for example: post-test photos and residue mass)"
        )

        files_box = QGroupBox("Files to add (copied into the run)")
        self.files = _table(["File", "Kind", "Note"])
        add_files = QPushButton("Add files…")
        remove_file = QPushButton("Remove")
        add_files.clicked.connect(self._choose_files)
        remove_file.clicked.connect(lambda: self._remove(self.files))
        self._sources: list[Path] = []
        files_layout = QVBoxLayout(files_box)
        files_layout.addWidget(self.files)
        files_layout.addLayout(_row(add_files, remove_file))

        adopt_box = QGroupBox("Already in the run folder but not sealed (kept where they are)")
        self.adopt = QListWidget()
        for rel in adoptable:
            item = QListWidgetItem(rel)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
            self.adopt.addItem(item)
        self.adopt.setMaximumHeight(90)
        adopt_layout = QVBoxLayout(adopt_box)
        adopt_layout.addWidget(self.adopt if adoptable else QLabel("None."))

        measure_box = QGroupBox("Measurements (for example residue mass)")
        self.measurements = _table(["Name", "Value", "Unit", "± (optional)", "Note"])
        add_measure = QPushButton("Add measurement")
        remove_measure = QPushButton("Remove")
        # The lambdas drop the "checked" flag that clicked() passes.
        add_measure.clicked.connect(lambda: self.add_measurement_row())  # noqa: PLW0108
        remove_measure.clicked.connect(lambda: self._remove(self.measurements))
        measure_layout = QVBoxLayout(measure_box)
        measure_layout.addWidget(self.measurements)
        measure_layout.addLayout(_row(add_measure, remove_measure))

        notes_box = QGroupBox("Notes")
        self.notes = _table(["Run time (s), optional", "Note"])
        add_note = QPushButton("Add note")
        remove_note = QPushButton("Remove")
        add_note.clicked.connect(lambda: self.add_note_row())  # noqa: PLW0108
        remove_note.clicked.connect(lambda: self._remove(self.notes))
        notes_layout = QVBoxLayout(notes_box)
        notes_layout.addWidget(self.notes)
        notes_layout.addLayout(_row(add_note, remove_note))

        self.error = QLabel("")
        self.error.setStyleSheet("color: #d04040")
        self.error.setWordWrap(True)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        ok = buttons.button(QDialogButtonBox.StandardButton.Ok)
        ok.setText("Add to run")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(intro)
        layout.addWidget(QLabel("Reason"))
        layout.addWidget(self.reason)
        layout.addWidget(files_box)
        layout.addWidget(adopt_box)
        layout.addWidget(measure_box)
        layout.addWidget(notes_box)
        layout.addWidget(self.error)
        layout.addWidget(buttons)

    # Filling in

    def add_files(self, paths: Sequence[Path]) -> None:
        """Add files to the list."""
        for path in paths:
            row = self.files.rowCount()
            self.files.insertRow(row)
            name = QTableWidgetItem(str(path))
            name.setFlags(name.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.files.setItem(row, 0, name)
            self.files.setItem(row, 1, QTableWidgetItem(guess_kind(path.name)))
            self.files.setItem(row, 2, QTableWidgetItem(""))
            self._sources.append(path)

    def add_measurement_row(
        self, name: str = "", value: str = "", unit: str = "g", sigma: str = "", note: str = ""
    ) -> None:
        """Append a measurement row."""
        row = self.measurements.rowCount()
        self.measurements.insertRow(row)
        for col, text in enumerate((name, value, unit, sigma, note)):
            self.measurements.setItem(row, col, QTableWidgetItem(text))

    def add_note_row(self, run_time: str = "", text: str = "") -> None:
        """Append a note row."""
        row = self.notes.rowCount()
        self.notes.insertRow(row)
        self.notes.setItem(row, 0, QTableWidgetItem(run_time))
        self.notes.setItem(row, 1, QTableWidgetItem(text))

    def _choose_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Choose files to add", str(Path.home()))
        self.add_files([Path(p) for p in paths])

    def _remove(self, table: QTableWidget) -> None:
        rows = sorted({i.row() for i in table.selectedIndexes()}, reverse=True)
        for row in rows:
            table.removeRow(row)
            if table is self.files:
                del self._sources[row]

    # Reading back

    def collect(self) -> AdditionInput:
        """What the dialog holds.

        Raises:
            ValueError: A row is half filled or a number cannot be read.
        """
        files = [
            NewFile(src, kind=_text(self.files, r, 1) or None, note=_text(self.files, r, 2) or None)
            for r, src in enumerate(self._sources)
        ]
        adopt = [
            self.adopt.item(i).text()
            for i in range(self.adopt.count())
            if self.adopt.item(i).checkState() == Qt.CheckState.Checked
        ]
        measurements = []
        for r in range(self.measurements.rowCount()):
            name, value, unit, sigma, note = (_text(self.measurements, r, c) for c in range(5))
            if not (name or value):
                continue
            if not (name and value and unit):
                raise ValueError(f"Measurement {r + 1} needs a name, a value and a unit.")
            try:
                measurements.append(
                    Measurement(
                        name=name,
                        value=_number(value),
                        unit=unit,
                        uncertainty=_number(sigma) if sigma else None,
                        note=note or None,
                    )
                )
            except ValueError as exc:
                raise ValueError(f"Measurement {r + 1}: {value!r} is not a number.") from exc
        observations = []
        for r in range(self.notes.rowCount()):
            run_time, text = _text(self.notes, r, 0), _text(self.notes, r, 1)
            if not text:
                continue
            try:
                observations.append(
                    Observation(text=text, run_time_s=_number(run_time) if run_time else None)
                )
            except ValueError as exc:
                raise ValueError(
                    f"Note {r + 1}: {run_time!r} is not a run time in seconds."
                ) from exc
        return AdditionInput(self.reason.text().strip(), files, adopt, measurements, observations)

    def accept(self) -> None:
        """Close only when the input is complete."""
        try:
            value = self.collect()
        except ValueError as exc:
            self.error.setText(str(exc))
            return
        if not (value.files or value.adopt or value.measurements or value.observations):
            self.error.setText("There is nothing to add.")
            return
        self.result_input = value
        super().accept()


def _row(*widgets: QWidget) -> QHBoxLayout:
    row = QHBoxLayout()
    for w in widgets:
        row.addWidget(w)
    row.addStretch(1)
    return row
