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

from capa_analyze.gui import colours
from capa_analyze.gui.numbers import describe_readings, parse_readings
from capa_analyze.gui.viewmodels.specimens import MeasurementInput
from capa_analyze.specimens import QUANTITY_UNITS

# Each list: the name on screen and the name stored in the database.
QUANTITIES = (
    ("Mass", "mass"),
    ("Diameter", "diameter"),
    ("Thickness", "thickness"),
    ("Moisture content", "moisture_content"),
)
ITEMS = (
    ("Wood", "wood"),
    ("Wood, foil and adhesive", "wood_foil_adhesive"),
    ("Mounted specimen", "mounted"),
    ("Assembly", "assembly"),
    ("Residue", "residue"),
    ("Foil", "foil"),
    ("Insulation", "insulation"),
    ("Specimen holder", "specimen_holder"),
    ("Retainer", "retainer"),
    ("Wood, oven-dry", "wood_oven_dry"),
)
INSTRUMENTS = (
    ("", ""),
    ("Analytical balance", "analytical"),
    ("High-capacity balance", "high_capacity"),
    ("Caliper", "caliper"),
    ("Micrometer", "micrometer"),
)
PHASES = (
    ("preparation", "preparation"),
    ("before test", "before_test"),
    ("after test", "after_test"),
    ("unknown", None),
)
METHODS = (
    ("Oven", "oven"),
    ("Vacuum oven", "vacuum_oven"),
    ("Desiccator", "desiccator"),
    ("Room", "room"),
    ("Other", "other"),
)


def _editable(values: tuple[tuple[str, str], ...]) -> QComboBox:
    """A list of plain names that also takes a name typed in."""
    box = QComboBox()
    box.setEditable(True)
    for label, code in values:
        box.addItem(label, code)
    return box


def stored(box: QComboBox) -> str:
    """The name to store: the chosen item's, or one typed in (``Bulk density`` as
    ``bulk_density``)."""
    text = box.currentText().strip()
    index = box.findText(text)
    if index >= 0:
        return str(box.itemData(index))
    return text.lower().replace(" ", "_")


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


def _understood(text: str, unit: str = "") -> str:
    """What typed readings are read as, or why they cannot be read."""
    if not text.strip():
        return ""
    try:
        return describe_readings(parse_readings(text), unit)
    except ValueError as exc:
        return str(exc)


class _CommonFields:
    """Quantity, item, instrument, phase, date and note: shared by two forms."""

    def build(self, form: QFormLayout) -> None:
        self.quantity = _editable(QUANTITIES)
        self.quantity.setToolTip("Choose one, or type another quantity and give its unit")
        self.unit = QLineEdit()
        self.unit.setToolTip("The unit of a quantity typed in; the listed ones have their own")
        self.item = _editable(ITEMS)
        self.instrument = _editable(INSTRUMENTS)
        self.phase = QComboBox()
        for label, value in PHASES:
            self.phase.addItem(label, value)
        self.when = _today()
        self.note = QLineEdit()
        form.addRow("Quantity", self.quantity)
        form.addRow("Unit", self.unit)
        form.addRow("Item", self.item)
        form.addRow("Instrument", self.instrument)
        form.addRow("Phase", self.phase)
        form.addRow("Date", self.when)
        form.addRow("Note", self.note)
        self.quantity.currentTextChanged.connect(lambda _t: self._unit_changed())
        self.unit.textChanged.connect(lambda _t: self.unit_shown())
        self._unit_changed()

    def unit_of(self) -> str:
        """The unit of the quantity chosen or typed in, or "" when none is given yet."""
        known = QUANTITY_UNITS.get(stored(self.quantity))
        return known if known is not None else self.unit.text().strip()

    def _unit_changed(self) -> None:
        known = QUANTITY_UNITS.get(stored(self.quantity))
        was_known = self.unit.isReadOnly()
        self.unit.setReadOnly(known is not None)
        if known is not None:
            self.unit.setText(known)
        elif was_known:
            self.unit.clear()  # a quantity typed in: its unit is asked for
        self.unit_shown()

    def unit_shown(self) -> None:
        """The forms show the unit beside the readings; each says how."""

    def common(self, readings: tuple[float, ...]) -> MeasurementInput:
        """The fields as a measurement.

        Raises:
            ValueError: A quantity typed in has no unit.
        """
        quantity = stored(self.quantity)
        unit = self.unit_of()
        if not unit:
            raise ValueError(f"Give the unit of {self.quantity.currentText().strip()}.")
        return MeasurementInput(
            quantity=quantity,
            item=stored(self.item),
            readings=readings,
            at=self.when.date().toPython(),  # type: ignore[arg-type]
            instrument=stored(self.instrument) or None,
            phase=self.phase.currentData(),
            note=self.note.text().strip() or None,
            unit=unit,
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
        self.form = form
        self.unit_shown()
        self.error = QLabel("")
        self.error.setStyleSheet(colours.error_style())
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.error)
        layout.addWidget(_buttons(self, "Log measurement"))
        self.result_value: MeasurementInput | None = None

    def _show_understood(self, text: str) -> None:
        """Say what the readings were read as, before anything is saved."""
        self.understood.setText(_understood(text, self.unit_of()))

    def unit_shown(self) -> None:
        """The readings' label carries the unit: "Readings (g)"."""
        if not hasattr(self, "form"):
            return  # the readings box is made after the common fields
        label = self.form.labelForField(self.readings)
        unit = self.unit_of()
        if isinstance(label, QLabel):
            label.setText(f"Readings ({unit})" if unit else "Readings")
        self._show_understood(self.readings.text())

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
        self.unit_shown()
        self.error = QLabel("")
        self.error.setStyleSheet(colours.error_style())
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
            shown.setText(_understood(item.text(), self.unit_of()))

    def unit_shown(self) -> None:
        """The readings column carries the unit: "Readings, g (blank: skip)"."""
        if not hasattr(self, "table"):
            return  # the table is made after the common fields
        unit = self.unit_of()
        title = f"Readings, {unit} (blank: skip)" if unit else "Readings (blank: skip)"
        self.table.setHorizontalHeaderLabels(["Specimen", title, "Read as"])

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
        try:
            common = self.common((0.0,))
        except ValueError as exc:
            self.error.setText(str(exc))
            return
        self.result_value = (common, rows)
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
        for label, code in METHODS:
            self.method.addItem(label, code)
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
            "method": self.method.currentData(),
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
