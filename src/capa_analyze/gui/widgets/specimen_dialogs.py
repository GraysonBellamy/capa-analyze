"""Forms for the specimen database: a measurement, a weighing session, a new specimen,
a conditioning step.

Each dialog returns plain values (``result_value``) for the view-model; it
writes nothing itself.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from PySide6.QtCore import QDate, Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDateEdit,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from capa_analyze.gui.numbers import describe_readings, parse_readings
from capa_analyze.gui.viewmodels.specimens import MeasurementInput

QUANTITIES = ("mass", "diameter", "thickness", "moisture_content")
ITEMS = (
    "wood",
    "wood_foil_adhesive",
    "mounted",
    "assembly",
    "residue",
    "foil",
    "insulation",
    "specimen_holder",
    "retainer",
    "wood_oven_dry",
)
INSTRUMENTS = ("analytical", "high_capacity", "caliper", "micrometer")
PHASES = (
    ("preparation", "preparation"),
    ("before test", "before_test"),
    ("after test", "after_test"),
    ("unknown", None),
)
METHODS = ("oven", "vacuum_oven", "desiccator", "room", "other")


def _editable(values: tuple[str, ...]) -> QComboBox:
    box = QComboBox()
    box.setEditable(True)
    box.addItems(list(values))
    return box


def _today() -> QDateEdit:
    edit = QDateEdit(QDate.currentDate())
    edit.setCalendarPopup(True)
    edit.setDisplayFormat("yyyy-MM-dd")
    return edit


def _buttons(dialog: QDialog, do: str) -> QDialogButtonBox:
    """Cancel, and a button named for what the form does ("Log measurement")."""
    box = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
    box.addButton(do, QDialogButtonBox.ButtonRole.AcceptRole)
    box.accepted.connect(dialog.accept)
    box.rejected.connect(dialog.reject)
    return box


def _understood(text: str) -> str:
    """What typed readings are read as, or why they cannot be read."""
    if not text.strip():
        return ""
    try:
        return describe_readings(parse_readings(text))
    except ValueError as exc:
        return str(exc)


class _CommonFields:
    """Quantity, item, instrument, phase, date and note: shared by two forms."""

    def build(self, form: QFormLayout) -> None:
        self.quantity = _editable(QUANTITIES)
        self.item = _editable(ITEMS)
        self.instrument = _editable(("", *INSTRUMENTS))
        self.phase = QComboBox()
        for label, value in PHASES:
            self.phase.addItem(label, value)
        self.when = _today()
        self.note = QLineEdit()
        form.addRow("Quantity", self.quantity)
        form.addRow("Item", self.item)
        form.addRow("Instrument", self.instrument)
        form.addRow("Phase", self.phase)
        form.addRow("Date", self.when)
        form.addRow("Note", self.note)

    def common(self, readings: tuple[float, ...]) -> MeasurementInput:
        return MeasurementInput(
            quantity=self.quantity.currentText().strip(),
            item=self.item.currentText().strip(),
            readings=readings,
            at=self.when.date().toPython(),  # type: ignore[arg-type]
            instrument=self.instrument.currentText().strip() or None,
            phase=self.phase.currentData(),
            note=self.note.text().strip() or None,
        )


class MeasurementDialog(QDialog, _CommonFields):
    """One measurement of one specimen; repeats are several readings."""

    def __init__(self, specimen: str, parent: QWidget | None = None, title: str = "") -> None:
        super().__init__(parent)
        self.setWindowTitle(title or f"Log a measurement of {specimen}")
        form = QFormLayout()
        self.build(form)
        self.readings = QLineEdit()
        self.readings.setPlaceholderText("17.47692  (repeats separated by spaces)")
        form.insertRow(2, "Readings", self.readings)
        self.understood = QLabel("")
        self.understood.setWordWrap(True)
        form.insertRow(3, "", self.understood)
        self.readings.textChanged.connect(self._show_understood)
        self.error = QLabel("")
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.error)
        layout.addWidget(_buttons(self, "Log measurement"))
        self.result_value: MeasurementInput | None = None

    def _show_understood(self, text: str) -> None:
        """Say what the readings were read as, before anything is saved."""
        self.understood.setText(_understood(text))

    def accept(self) -> None:
        """Check the readings before closing."""
        try:
            self.result_value = self.common(parse_readings(self.readings.text()))
        except ValueError as exc:
            self.error.setText(str(exc))
            return
        super().accept()


class WeighingSessionDialog(QDialog, _CommonFields):
    """The same measurement for several specimens, row by row (a rack of discs)."""

    def __init__(self, specimens: list[str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Weighing session")
        form = QFormLayout()
        self.build(form)
        self.table = QTableWidget(len(specimens), 3)
        self.table.setHorizontalHeaderLabels(["Specimen", "Readings (blank: skip)", "Read as"])
        for row, sid in enumerate(specimens):
            self.table.setItem(row, 0, QTableWidgetItem(sid))
            self.table.setItem(row, 1, QTableWidgetItem(""))
            shown = QTableWidgetItem("")
            shown.setFlags(shown.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(row, 2, shown)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemChanged.connect(self._show_understood)
        self.error = QLabel("")
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.table, 1)
        layout.addWidget(self.error)
        layout.addWidget(_buttons(self, "Log weighings"))
        self.resize(640, 600)
        self.result_value: tuple[MeasurementInput, list[tuple[str, tuple[float, ...]]]] | None = (
            None
        )

    def _show_understood(self, item: QTableWidgetItem) -> None:
        """Fill the row's "Read as" cell when its readings change."""
        if item.column() != 1:
            return
        shown = self.table.item(item.row(), 2)
        if shown is not None:
            shown.setText(_understood(item.text()) if item.text().strip() else "")

    def accept(self) -> None:
        """Collect the filled rows."""
        rows: list[tuple[str, tuple[float, ...]]] = []
        try:
            for row in range(self.table.rowCount()):
                sid_item, value_item = self.table.item(row, 0), self.table.item(row, 1)
                text = "" if value_item is None else value_item.text().strip()
                if text and sid_item is not None:
                    rows.append((sid_item.text().strip(), parse_readings(text)))
        except ValueError as exc:
            self.error.setText(f"Row {row + 1}: {exc}")
            return
        if not rows:
            self.error.setText("Fill in at least one row.")
            return
        self.result_value = (self.common((0.0,)), rows)
        super().accept()


class RegisterDialog(QDialog):
    """A new specimen: material, number (or the next free), batch, nominal size, tags."""

    def __init__(self, materials: list[str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Register a specimen")
        form = QFormLayout()
        self.material = QComboBox()
        self.material.addItems(materials)
        self.number = QSpinBox()
        self.number.setRange(0, 100000)
        self.number.setSpecialValueText("next free")
        self.batch = QLineEdit()
        self.label = QLineEdit()
        self.diameter = QDoubleSpinBox()
        self.thickness = QDoubleSpinBox()
        for box in (self.diameter, self.thickness):
            box.setRange(0.0, 1000.0)
            box.setDecimals(2)
            box.setSpecialValueText("—")
            box.setSuffix(" mm")
        self.tags = QLineEdit()
        self.tags.setPlaceholderText("comma separated")
        form.addRow("Material", self.material)
        form.addRow("Number", self.number)
        form.addRow("Batch / board", self.batch)
        form.addRow("Label", self.label)
        form.addRow("Nominal diameter", self.diameter)
        form.addRow("Nominal thickness", self.thickness)
        form.addRow("Tags", self.tags)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(_buttons(self, "Register"))
        self.result_value: tuple[str, int | None, dict[str, Any]] | None = None

    def accept(self) -> None:
        """Collect the fields."""
        fields: dict[str, Any] = {"form": "disk"}
        if self.batch.text().strip():
            fields["batch"] = self.batch.text().strip()
        if self.label.text().strip():
            fields["label"] = self.label.text().strip()
        if self.diameter.value() > 0:
            fields["nominal_diameter_mm"] = self.diameter.value()
        if self.thickness.value() > 0:
            fields["nominal_thickness_mm"] = self.thickness.value()
        tags = tuple(t.strip() for t in self.tags.text().split(",") if t.strip())
        if tags:
            fields["tags"] = tags
        self.result_value = (self.material.currentText(), self.number.value() or None, fields)
        super().accept()


class ConditioningDialog(QDialog):
    """A drying or conditioning step."""

    def __init__(self, specimen: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Log conditioning of {specimen}")
        form = QFormLayout()
        self.method = QComboBox()
        self.method.addItems(list(METHODS))
        self.temperature = QDoubleSpinBox()
        self.temperature.setRange(-50.0, 300.0)
        self.temperature.setSuffix(" °C")
        self.duration = QDoubleSpinBox()
        self.duration.setRange(0.0, 10000.0)
        self.duration.setSuffix(" h")
        self.when = _today()
        self.note = QLineEdit()
        form.addRow("Method", self.method)
        form.addRow("Temperature", self.temperature)
        form.addRow("Duration", self.duration)
        form.addRow("Started", self.when)
        form.addRow("Note", self.note)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(_buttons(self, "Log conditioning"))
        self.result_value: dict[str, Any] | None = None

    def accept(self) -> None:
        """Collect the fields."""
        start: date = self.when.date().toPython()  # type: ignore[assignment]
        self.result_value = {
            "method": self.method.currentText(),
            "temperature_c": self.temperature.value(),
            "duration_h": self.duration.value() or None,
            "at": start,
            "note": self.note.text().strip() or None,
        }
        super().accept()


class MountingDialog(QDialog):
    """Mounting: foil number, adhesive, paint, retainer, insulation."""

    def __init__(self, specimen: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Log mounting of {specimen}")
        form = QFormLayout()
        self.foil = QSpinBox()
        self.foil.setRange(0, 100000)
        self.foil.setSpecialValueText("—")
        self.adhesive = QLineEdit("Resbond 904")
        self.paint = QLineEdit()
        self.retainer = QLineEdit()
        self.insulation = QLineEdit()
        self.when = _today()
        self.note = QLineEdit()
        form.addRow("Foil number", self.foil)
        form.addRow("Adhesive", self.adhesive)
        form.addRow("Paint", self.paint)
        form.addRow("Retainer", self.retainer)
        form.addRow("Insulation", self.insulation)
        form.addRow("Date", self.when)
        form.addRow("Note", self.note)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(_buttons(self, "Log mounting"))
        self.result_value: dict[str, Any] | None = None

    def accept(self) -> None:
        """Collect the fields."""
        when: date = self.when.date().toPython()  # type: ignore[assignment]

        def text(edit: QLineEdit) -> str | None:
            return edit.text().strip() or None

        self.result_value = {
            "foil_number": self.foil.value() or None,
            "adhesive": text(self.adhesive),
            "paint": text(self.paint),
            "retainer": text(self.retainer),
            "insulation": text(self.insulation),
            "at": when,
            "note": text(self.note),
        }
        super().accept()
