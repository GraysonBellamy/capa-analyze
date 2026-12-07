"""Forms for the specimen database: a measurement of one or several specimens, new
specimens, a conditioning step, a foil's oxidation, a mounting.

Each dialog returns plain values (``result_value``) for the view-model; it
writes nothing itself.
"""

from __future__ import annotations

import re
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
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from capa_analyze.gui import colours
from capa_analyze.gui.numbers import describe_readings, mean_text, parse_readings
from capa_analyze.gui.viewmodels.specimens import MeasurementInput
from capa_analyze.specimens import QUANTITY_UNITS
from capa_analyze.specimens.entries import BALANCES, inches_to_mm, is_inches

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
    ("Sample cup", "specimen_holder"),
    ("Anchor ring", "retainer"),
    ("Wood, oven-dry", "wood_oven_dry"),
)
INSTRUMENTS = (
    ("", ""),
    *((shown, code) for code, (shown, _step) in BALANCES.items()),
    ("Caliper", "caliper"),
    ("Micrometer", "micrometer"),
)
INSTRUMENTS_FOR = {
    "mass": tuple(BALANCES),
    "diameter": ("caliper", "micrometer"),
    "thickness": ("caliper", "micrometer"),
    "moisture_content": (),
}
"""The listed instruments that measure each quantity; a quantity typed in offers all."""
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
FORMS = (
    ("Disk", "disk"),
    ("Foil", "foil"),
)
ATMOSPHERES = (
    ("Air", "air"),
    ("Oxygen", "oxygen"),
    ("Nitrogen", "nitrogen"),
    ("Argon", "argon"),
)
FOIL_TYPED = re.compile(r"^(\d+|[A-Za-z][A-Za-z0-9]*-\d+)$")
"""A foil as typed in the mounting form: its number (12) or its id (CU-12)."""
FOIL_TIP = "The number written on the foil, such as 12, or its id, such as CU-12"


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


def _choose(box: QComboBox, code: str | None) -> None:
    """Show the listed entry stored as ``code``, or the text itself when none is."""
    index = box.findData(code)
    if index >= 0:
        box.setCurrentIndex(index)
    else:
        box.setCurrentText(code or "")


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


def _who(specimens: list[str]) -> str:
    """The one specimen's id, or how many specimens."""
    return specimens[0] if len(specimens) == 1 else f"{len(specimens)} specimens"


def _listed(specimens: list[str]) -> QLabel:
    """The specimens a form applies to, by id."""
    label = QLabel(", ".join(specimens))
    label.setWordWrap(True)
    return label


def _understood(text: str, unit: str = "") -> str:
    """What typed readings are read as, or why they cannot be read."""
    if not text.strip():
        return ""
    try:
        readings = parse_readings(text)
    except ValueError as exc:
        return str(exc)
    said = describe_readings(readings, unit)
    if is_inches(unit):
        mm = inches_to_mm(readings)
        mean = "" if len(mm) == 1 else "mean "
        said += f" → saved as {mean}{mean_text(mm)} mm"
    return said


class _CommonFields:
    """Quantity, item, instrument, phase, date and note: shared by two forms."""

    def build(self, form: QFormLayout, length_unit: str = "mm", item: str = "wood") -> None:
        self.quantity = _editable(QUANTITIES)
        self.quantity.setToolTip("Choose one, or type another quantity and give its unit")
        self.unit = QLineEdit()
        self.unit.setToolTip("The unit of a quantity typed in; the listed ones have their own")
        self.length_unit = QComboBox()
        self.length_unit.addItems(["mm", "in"])
        self.length_unit.setCurrentText(length_unit)
        self.length_unit.setToolTip("The unit your readings are in. Inches are saved as mm.")
        units = QWidget()
        unit_row = QHBoxLayout(units)
        unit_row.setContentsMargins(0, 0, 0, 0)
        unit_row.addWidget(self.unit)
        unit_row.addWidget(self.length_unit)
        self.item = _editable(ITEMS)
        _choose(self.item, item)
        self.instrument = _editable(INSTRUMENTS)
        self.phase = QComboBox()
        for label, value in PHASES:
            self.phase.addItem(label, value)
        self.when = _today()
        self.note = QLineEdit()
        form.addRow("Quantity", self.quantity)
        form.addRow("Unit", units)
        form.addRow("Item", self.item)
        form.addRow("Instrument", self.instrument)
        form.addRow("Phase", self.phase)
        form.addRow("Date", self.when)
        form.addRow("Note", self.note)
        self.quantity.currentTextChanged.connect(lambda _t: self._unit_changed())
        self.unit.textChanged.connect(lambda _t: self.unit_shown())
        self.length_unit.currentTextChanged.connect(lambda _t: self.unit_shown())
        self._unit_changed()

    def unit_of(self) -> str:
        """The unit the readings are typed in, or "" when none is given yet."""
        known = QUANTITY_UNITS.get(stored(self.quantity))
        if known == "mm":
            return self.length_unit.currentText()
        return known if known is not None else self.unit.text().strip()

    def _unit_changed(self) -> None:
        known = QUANTITY_UNITS.get(stored(self.quantity))
        was_known = self.unit.isReadOnly()
        self.unit.setReadOnly(known is not None)
        if known is not None:
            self.unit.setText(known)
        elif was_known:
            self.unit.clear()  # a quantity typed in: its unit is asked for
        self.length_unit.setVisible(known == "mm")
        self.unit.setVisible(known != "mm")
        self._offer_instruments()
        self.unit_shown()

    def _offer_instruments(self) -> None:
        """List the instruments that measure the quantity; drop a listed one that cannot."""
        codes = INSTRUMENTS_FOR.get(stored(self.quantity))
        offered = [(s, c) for s, c in INSTRUMENTS if codes is None or not c or c in codes]
        box = self.instrument
        if [box.itemData(i) for i in range(box.count())] == [c for _, c in offered]:
            return
        chosen = box.currentText().strip()
        if chosen in {s for s, _ in INSTRUMENTS} - {s for s, _ in offered}:
            chosen = ""  # one typed in is kept
        box.clear()
        for shown, code in offered:
            box.addItem(shown, code)
        box.setCurrentText(chosen)

    def unit_shown(self) -> None:
        """The forms show the unit beside the readings; each says how."""

    def as_stored(self, readings: tuple[float, ...]) -> tuple[float, ...]:
        """Typed readings in the unit they are stored in: inches become mm."""
        return inches_to_mm(readings) if is_inches(self.unit_of()) else readings

    def common(self, readings: tuple[float, ...]) -> MeasurementInput:
        """The fields as a measurement of the typed readings.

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
            readings=self.as_stored(readings),
            at=self.when.date().toPython(),  # type: ignore[arg-type]
            instrument=stored(self.instrument) or None,
            phase=self.phase.currentData(),
            note=self.note.text().strip() or None,
            unit="mm" if is_inches(unit) else unit,
        )


class MeasurementDialog(QDialog, _CommonFields):
    """One measurement of one specimen; repeats are several readings."""

    def __init__(
        self,
        specimen: str,
        parent: QWidget | None = None,
        title: str = "",
        length_unit: str = "mm",
        item: str = "wood",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title or f"Log a measurement of {specimen}")
        form = QFormLayout()
        self.build(form, length_unit, item)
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


class MeasurementsDialog(QDialog, _CommonFields):
    """The same measurement for several specimens, row by row (a rack of discs)."""

    def __init__(
        self,
        specimens: list[str],
        parent: QWidget | None = None,
        length_unit: str = "mm",
        item: str = "wood",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Log a measurement of {_who(specimens)}")
        form = QFormLayout()
        self.build(form, length_unit, item)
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
        layout.addWidget(_buttons(self, "Log measurements"))
        self.resize(760, 600)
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
        for row in range(self.table.rowCount()):
            typed, shown = self.table.item(row, 1), self.table.item(row, 2)
            if typed is not None and shown is not None:
                shown.setText(_understood(typed.text(), unit))

    def accept(self) -> None:
        """Collect the filled rows."""
        rows: list[tuple[str, tuple[float, ...]]] = []
        try:
            for row in range(self.table.rowCount()):
                sid_item, value_item = self.table.item(row, 0), self.table.item(row, 1)
                text = "" if value_item is None else value_item.text().strip()
                if text and sid_item is not None:
                    readings = self.as_stored(parse_readings(text))
                    rows.append((sid_item.text().strip(), readings))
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
    """New specimens: material, number (or the next free), how many, form, batch,
    nominal size, tags.

    Choosing a material fills in what the database registers it with by
    default, such as a foil's form, stock thickness and template diameter.
    """

    def __init__(
        self,
        materials: list[str],
        parent: QWidget | None = None,
        defaults: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Register specimens")
        self.setMinimumWidth(420)  # room for a stock such as "C11000 copper, annealed"
        self.defaults = defaults or {}
        form = QFormLayout()
        self.material = QComboBox()
        self.material.addItems(materials)
        self.number = QSpinBox()
        self.number.setRange(0, 100000)
        self.number.setSpecialValueText("next free")
        self.number.setToolTip(
            "The number written on it; with several, the first. 'next free' takes the next "
            "unused numbers."
        )
        self.count = QSpinBox()
        self.count.setRange(1, 1000)
        self.count.setToolTip("Register this many alike, numbered on from the first")
        self.form_box = _editable(FORMS)
        self.form_box.setToolTip("Foil marks a foil: specimens are glued to foils")
        self.batch = QLineEdit()
        self.batch.setToolTip("Batch, board, stock or supplier")
        self.label = QLineEdit()
        self.diameter = QDoubleSpinBox()
        self.thickness = QDoubleSpinBox()
        for box in (self.diameter, self.thickness):
            box.setRange(0.0, 1000.0)
            box.setDecimals(4)
            box.setSpecialValueText("—")
            box.setSuffix(" mm")
        self.tags = QLineEdit()
        self.tags.setPlaceholderText("comma separated")
        form.addRow("Material", self.material)
        form.addRow("Number", self.number)
        form.addRow("How many", self.count)
        form.addRow("Form", self.form_box)
        form.addRow("Batch / stock", self.batch)
        form.addRow("Label", self.label)
        form.addRow("Nominal diameter", self.diameter)
        form.addRow("Nominal thickness", self.thickness)
        form.addRow("Tags", self.tags)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(_buttons(self, "Register"))
        self.material.currentTextChanged.connect(self.fill_defaults)
        self.fill_defaults(self.material.currentText())
        self.result_value: tuple[str, int | None, dict[str, Any], int] | None = None

    def fill_defaults(self, material: str) -> None:
        """Show what the material is registered with by default."""
        values = self.defaults.get(material, {})
        _choose(self.form_box, values.get("form", "disk"))
        self.batch.setText(values.get("batch", ""))
        self.diameter.setValue(values.get("nominal_diameter_mm") or 0.0)
        self.thickness.setValue(values.get("nominal_thickness_mm") or 0.0)
        self.tags.setText(", ".join(values.get("tags", ())))

    def accept(self) -> None:
        """Collect the fields. A field left empty stays empty, even with a default."""

        def text(edit: QLineEdit) -> str | None:
            return edit.text().strip() or None

        fields: dict[str, Any] = {
            "form": stored(self.form_box) or None,
            "batch": text(self.batch),
            "label": text(self.label),
            "nominal_diameter_mm": self.diameter.value() or None,
            "nominal_thickness_mm": self.thickness.value() or None,
            "tags": tuple(t.strip() for t in self.tags.text().split(",") if t.strip()),
        }
        self.result_value = (
            self.material.currentText(),
            self.number.value() or None,
            fields,
            self.count.value(),
        )
        super().accept()


class ConditioningDialog(QDialog):
    """A drying or conditioning step, the same for every specimen it is logged for."""

    def __init__(self, specimens: list[str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Log conditioning of {_who(specimens)}")
        form = QFormLayout()
        if len(specimens) > 1:
            form.addRow("Specimens", _listed(specimens))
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


class OxidationDialog(QDialog):
    """A foil oxidation step, the same for every foil it is logged for.

    The form starts with the temperature, time, atmosphere and furnace of the
    last oxidation logged, since foils are usually oxidized the same way.
    """

    def __init__(
        self,
        specimens: list[str],
        parent: QWidget | None = None,
        last: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Log oxidation of {_who(specimens)}")
        self.setMinimumWidth(420)
        form = QFormLayout()
        if len(specimens) > 1:
            form.addRow("Foils", _listed(specimens))
        self.temperature = QDoubleSpinBox()
        self.temperature.setRange(0.0, 1500.0)
        self.temperature.setDecimals(1)
        self.temperature.setSuffix(" °C")
        self.temperature.setToolTip("Furnace temperature")
        self.duration = QDoubleSpinBox()
        self.duration.setRange(0.0, 1000.0)
        self.duration.setDecimals(2)
        self.duration.setSuffix(" h")
        self.duration.setSpecialValueText("—")
        self.duration.setToolTip("Time at temperature")
        self.atmosphere = _editable(ATMOSPHERES)
        self.atmosphere.setToolTip("The gas around the foil; choose one or type another")
        self.furnace = QLineEdit()
        self.furnace.setToolTip("The furnace or oven used")
        self.when = _today()
        self.note = QLineEdit()
        last = last or {}
        self.temperature.setValue(last.get("temperature_c") or 0.0)
        self.duration.setValue(last.get("duration_h") or 0.0)
        _choose(self.atmosphere, last.get("atmosphere") or "air")
        self.furnace.setText(last.get("furnace") or "")
        form.addRow("Temperature", self.temperature)
        form.addRow("Duration", self.duration)
        form.addRow("Atmosphere", self.atmosphere)
        form.addRow("Furnace", self.furnace)
        form.addRow("Started", self.when)
        form.addRow("Note", self.note)
        self.error = QLabel("")
        self.error.setStyleSheet(colours.error_style())
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.error)
        layout.addWidget(_buttons(self, "Log oxidation"))
        self.result_value: dict[str, Any] | None = None

    def accept(self) -> None:
        """Collect the fields; the temperature is needed."""
        if self.temperature.value() <= 0:
            self.error.setText("Give the furnace temperature.")
            return
        start: date = self.when.date().toPython()  # type: ignore[assignment]
        self.result_value = {
            "temperature_c": self.temperature.value(),
            "duration_h": self.duration.value() or None,
            "atmosphere": stored(self.atmosphere) or None,
            "furnace": self.furnace.text().strip() or None,
            "at": start,
            "note": self.note.text().strip() or None,
        }
        super().accept()


class MountingDialog(QDialog):
    """Mounting: foil, adhesive, paint, retainer, insulation.

    The foil is given by the number written on it, or by its id. Several
    specimens share everything but the foil, which each has in its own row.
    """

    def __init__(self, specimens: list[str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Log mounting of {_who(specimens)}")
        self.specimens = specimens
        several = len(specimens) > 1
        form = QFormLayout()
        self.foils = QTableWidget(len(specimens), 2)
        self.foils.setHorizontalHeaderLabels(["Specimen", "Foil (blank: none)"])
        self.foils.horizontalHeaderItem(1).setToolTip(FOIL_TIP)  # type: ignore[union-attr]
        for row, sid in enumerate(specimens):
            shown = QTableWidgetItem(sid)
            shown.setFlags(shown.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.foils.setItem(row, 0, shown)
            self.foils.setItem(row, 1, QTableWidgetItem(""))
        self.foils.horizontalHeader().setStretchLastSection(True)
        self.foil = QLineEdit()
        self.foil.setPlaceholderText("12 or CU-12")
        self.foil.setToolTip(FOIL_TIP)
        self.adhesive = QLineEdit("Resbond 904")
        self.paint = QLineEdit()
        self.retainer = QLineEdit()
        self.insulation = QLineEdit()
        self.when = _today()
        self.note = QLineEdit()
        if not several:
            form.addRow("Foil", self.foil)
        form.addRow("Adhesive", self.adhesive)
        form.addRow("Paint", self.paint)
        form.addRow("Anchor ring", self.retainer)
        form.addRow("Insulation", self.insulation)
        form.addRow("Date", self.when)
        form.addRow("Note", self.note)
        self.error = QLabel("")
        self.error.setStyleSheet(colours.error_style())
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        if several:
            layout.addWidget(self.foils, 1)
            self.resize(480, 520)
        layout.addWidget(self.error)
        layout.addWidget(_buttons(self, "Log mounting"))
        self.result_value: list[tuple[str, dict[str, Any]]] | None = None

    def _foils(self) -> list[str | None]:
        """Each specimen's foil as typed, in order.

        Raises:
            ValueError: A foil is neither a number nor an id.
        """
        if len(self.specimens) == 1:
            typed = [self.foil.text().strip()]
        else:
            items = (self.foils.item(row, 1) for row in range(len(self.specimens)))
            typed = ["" if item is None else item.text().strip() for item in items]
        for sid, text in zip(self.specimens, typed, strict=True):
            if text and not FOIL_TYPED.match(text):
                raise ValueError(
                    f"{sid}: give the foil's number, such as 12, or its id, such as CU-12."
                )
        return [text or None for text in typed]

    def accept(self) -> None:
        """Collect the fields, one set per specimen."""
        when: date = self.when.date().toPython()  # type: ignore[assignment]
        try:
            foils = self._foils()
        except ValueError as exc:
            self.error.setText(str(exc))
            return

        def text(edit: QLineEdit) -> str | None:
            return edit.text().strip() or None

        shared = {
            "adhesive": text(self.adhesive),
            "paint": text(self.paint),
            "retainer": text(self.retainer),
            "insulation": text(self.insulation),
            "at": when,
            "note": text(self.note),
        }
        self.result_value = [
            (sid, {"foil": foil, **shared}) for sid, foil in zip(self.specimens, foils, strict=True)
        ]
        super().accept()
