"""Numbers typed into the app's forms follow one rule, and the forms say what they read."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from pytestqt.qtbot import QtBot

from capa_analyze.gui.numbers import describe_readings, parse_number, parse_readings
from capa_analyze.gui.viewmodels.specimens import MeasurementInput
from capa_analyze.gui.widgets.addendum_dialog import AdditionDialog
from capa_analyze.gui.widgets.specimen_dialogs import (
    MeasurementDialog,
    MeasurementsDialog,
    MountingDialog,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("17.47", (17.47,)),
        ("17.4 17.5", (17.4, 17.5)),
        ("17.4; 17.5", (17.4, 17.5)),
        ("17.4, 17.5", (17.4, 17.5)),
        ("  17  ", (17.0,)),
    ],
)
def test_readings_are_read_one_way(text: str, expected: tuple[float, ...]) -> None:
    assert parse_readings(text) == expected


@pytest.mark.parametrize("text", ["17,47", "1,234", "17.1,17.2"])
def test_a_comma_between_digits_is_refused(text: str) -> None:
    with pytest.raises(ValueError, match="point for decimals"):
        parse_readings(text)
    with pytest.raises(ValueError, match="point for decimals"):
        parse_number(text)


def test_plain_messages_for_what_is_not_a_number() -> None:
    with pytest.raises(ValueError, match=r"^x is not a number\.$"):
        parse_readings("17 x")
    with pytest.raises(ValueError, match="at least one reading"):
        parse_readings(" ; ")
    with pytest.raises(ValueError, match="not a number"):
        parse_number("nan")


def test_what_was_understood_in_words() -> None:
    assert describe_readings((17.1, 17.2), "g") == "2 readings: 17.1, 17.2 g; mean 17.15 g"
    assert describe_readings((69.04,)) == "1 reading: 69.04"
    # Every digit of a semi-micro balance reading; the mean to one decimal more.
    assert describe_readings((17.47692,), "g") == "1 reading: 17.47692 g"
    assert describe_readings((17.47692, 17.47695), "g") == (
        "2 readings: 17.47692, 17.47695 g; mean 17.476935 g"
    )
    # No ".0" on a whole number, and no trailing zeros on a mean.
    assert describe_readings((35.0, 36.0)) == "2 readings: 35, 36; mean 35.5"
    assert describe_readings((69.0, 69.2)) == "2 readings: 69, 69.2; mean 69.1"


def test_measurement_form_shows_and_refuses(qtbot: QtBot) -> None:
    dialog = MeasurementDialog("RO-70")
    qtbot.addWidget(dialog)
    dialog.readings.setText("17.4 17.6")
    assert dialog.understood.text().startswith("2 readings: 17.4, 17.6")
    dialog.readings.setText("17,47")
    assert "point for decimals" in dialog.understood.text()
    dialog.accept()
    assert dialog.result_value is None and "point for decimals" in dialog.error.text()


def test_several_measurements_show_each_row(qtbot: QtBot) -> None:
    dialog = MeasurementsDialog(["RO-70", "RO-71"])
    qtbot.addWidget(dialog)
    dialog.table.item(0, 1).setText("18.1 18.3")  # type: ignore[union-attr]
    dialog.table.item(1, 1).setText("17,47")  # type: ignore[union-attr]
    assert dialog.table.item(0, 2).text().startswith("2 readings")  # type: ignore[union-attr]
    assert "point for decimals" in dialog.table.item(1, 2).text()  # type: ignore[union-attr]
    dialog.accept()
    assert dialog.result_value is None and "Row 2" in dialog.error.text()


def test_mounting_several_takes_a_foil_each(qtbot: QtBot) -> None:
    dialog = MountingDialog(["RO-70", "RO-71", "RO-72"])
    qtbot.addWidget(dialog)
    dialog.foils.item(0, 1).setText("12a")  # type: ignore[union-attr]
    dialog.accept()
    assert "RO-70" in dialog.error.text() and not dialog.result()
    dialog.foils.item(0, 1).setText("114")  # type: ignore[union-attr]
    dialog.foils.item(2, 1).setText("cu-115")  # type: ignore[union-attr]
    dialog.accept()
    assert dialog.result_value is not None
    assert [(s, f["foil"]) for s, f in dialog.result_value] == [
        ("RO-70", "114"),
        ("RO-71", None),
        ("RO-72", "cu-115"),
    ]
    assert {f["adhesive"] for _, f in dialog.result_value} == {"Resbond 904"}


def test_mounting_one_takes_the_foil_as_written(qtbot: QtBot) -> None:
    dialog = MountingDialog(["RO-70"])
    qtbot.addWidget(dialog)
    dialog.foil.setText("12 13")
    dialog.accept()
    assert "foil's number" in dialog.error.text() and not dialog.result()
    dialog.foil.setText(" 12 ")
    dialog.accept()
    assert dialog.result_value is not None and dialog.result_value[0][1]["foil"] == "12"


def test_register_fills_in_the_material_defaults(qtbot: QtBot) -> None:
    from capa_analyze.gui.widgets.specimen_dialogs import RegisterDialog

    defaults = {
        "Copper foil": {"form": "foil", "nominal_thickness_mm": 0.0127, "batch": "C11000"},
    }
    dialog = RegisterDialog(["Red Oak", "Copper foil"], defaults=defaults)
    qtbot.addWidget(dialog)
    assert dialog.form_box.currentText() == "Disk" and dialog.thickness.value() == 0.0
    dialog.material.setCurrentText("Copper foil")
    assert dialog.form_box.currentText() == "Foil" and dialog.batch.text() == "C11000"
    assert dialog.thickness.value() == 0.0127  # four decimals: a foil's thickness fits
    dialog.number.setValue(120)
    dialog.count.setValue(20)
    dialog.batch.clear()  # emptied on purpose: stays empty, the default is not put back
    dialog.accept()
    assert dialog.result_value is not None
    material, number, fields, count = dialog.result_value
    assert (material, number, count) == ("Copper foil", 120, 20)
    assert fields["form"] == "foil" and fields["nominal_thickness_mm"] == 0.0127
    assert fields["batch"] is None and fields["nominal_diameter_mm"] is None
    dialog.material.setCurrentText("Red Oak")
    assert dialog.form_box.currentText() == "Disk" and dialog.thickness.value() == 0.0


def test_oxidation_starts_from_the_last_one_and_needs_a_temperature(qtbot: QtBot) -> None:
    from capa_analyze.gui.widgets.specimen_dialogs import OxidationDialog

    dialog = OxidationDialog(["CU-1", "CU-2"])
    qtbot.addWidget(dialog)
    assert dialog.atmosphere.currentText() == "Air"
    dialog.accept()
    assert "temperature" in dialog.error.text() and dialog.result_value is None
    last = {"temperature_c": 400.0, "duration_h": 2.0, "atmosphere": "air", "furnace": "Muffle 2"}
    dialog = OxidationDialog(["CU-1"], last=last)
    qtbot.addWidget(dialog)
    dialog.accept()
    assert dialog.result_value is not None
    assert {k: dialog.result_value[k] for k in last} == last
    dialog.atmosphere.setEditText("Steam")
    dialog.accept()
    assert dialog.result_value["atmosphere"] == "steam"


def test_measurement_of_a_foil_starts_on_the_foil(qtbot: QtBot) -> None:
    from capa_analyze.gui.widgets.specimen_dialogs import stored

    dialog = MeasurementsDialog(["CU-1", "CU-2"], item="foil")
    qtbot.addWidget(dialog)
    assert dialog.item.currentText() == "Foil" and stored(dialog.item) == "foil"


@pytest.mark.parametrize(
    ("shown", "stored", "step"),
    [
        ("Semi-micro balance (0.01 mg)", "analytical", 0.00001),
        ("Precision balance (10 mg)", "high_capacity", 0.01),
        ("Caliper", "caliper", None),
    ],
)
def test_a_balance_is_shown_with_its_resolution_and_records_it(
    qtbot: QtBot, shown: str, stored: str, step: float | None
) -> None:
    dialog = MeasurementDialog("RO-70")
    qtbot.addWidget(dialog)
    dialog.instrument.setCurrentText(shown)
    dialog.readings.setText("17.47692")
    dialog.accept()
    assert dialog.result_value is not None
    entry = dialog.result_value.entry("RO-70")
    assert (entry.instrument, entry.resolution) == (stored, step)


def test_lengths_typed_in_inches_are_saved_in_mm(qtbot: QtBot) -> None:
    dialog = MeasurementDialog("RO-70", length_unit="in")
    qtbot.addWidget(dialog)
    dialog.quantity.setCurrentIndex(dialog.quantity.findData("diameter"))
    assert dialog.unit_of() == "in"
    dialog.readings.setText("2.725 2.766")
    assert dialog.understood.text().endswith("→ saved as mean 69.7357 mm")
    dialog.accept()
    value = _result(dialog)
    assert value is not None
    assert (value.readings, value.unit) == ((69.215, 70.2564), "mm")


def test_mass_ignores_the_length_unit(qtbot: QtBot) -> None:
    dialog = MeasurementDialog("RO-70", length_unit="in")
    qtbot.addWidget(dialog)
    dialog.readings.setText("17.47692")
    dialog.accept()
    value = _result(dialog)
    assert value is not None and (value.readings, value.unit) == ((17.47692,), "g")


def test_several_lengths_follow_the_chosen_unit(qtbot: QtBot) -> None:
    dialog = MeasurementsDialog(["RO-70", "RO-71"])
    qtbot.addWidget(dialog)
    dialog.quantity.setCurrentIndex(dialog.quantity.findData("thickness"))
    dialog.table.item(0, 1).setText("0.5")  # type: ignore[union-attr]
    assert "saved" not in dialog.table.item(0, 2).text()  # type: ignore[union-attr]
    dialog.length_unit.setCurrentText("in")  # rows already typed are read again
    assert dialog.table.item(0, 2).text().endswith("saved as 12.7 mm")  # type: ignore[union-attr]
    dialog.accept()
    assert dialog.result_value is not None
    common, rows = dialog.result_value
    assert (common.unit, rows) == ("mm", [("RO-70", (12.7,))])


def test_instruments_offered_fit_the_quantity(qtbot: QtBot) -> None:
    dialog = MeasurementDialog("RO-70")
    qtbot.addWidget(dialog)
    box = dialog.instrument

    def offered(quantity: str) -> list[str]:
        dialog.quantity.setCurrentIndex(dialog.quantity.findData(quantity))
        return [box.itemData(i) for i in range(box.count()) if box.itemData(i)]

    assert offered("mass") == ["analytical", "high_capacity"]
    box.setCurrentText("Precision balance (10 mg)")
    assert offered("diameter") == ["caliper", "micrometer"]
    assert box.currentText() == ""  # a balance does not measure a diameter
    box.setCurrentText("Caliper")
    assert offered("thickness") == ["caliper", "micrometer"] and box.currentText() == "Caliper"
    assert offered("moisture_content") == [] and box.currentText() == ""
    box.setCurrentText("Moisture meter")
    assert offered("mass") and box.currentText() == "Moisture meter"  # typed in: kept
    dialog.quantity.setEditText("Ash height")
    assert box.count() == 5  # blank and all four


def test_addition_form_refuses_a_decimal_comma(qtbot: QtBot) -> None:
    dialog = AdditionDialog([])
    qtbot.addWidget(dialog)
    dialog.add_measurement_row("dry mass", "1,234", "g")
    with pytest.raises(ValueError, match=r"Measurement 1: Use a point for decimals"):
        dialog.collect()


def test_new_folder_dialog_fills_in_and_checks(qtbot: QtBot, tmp_path: Path) -> None:
    from capa_analyze.gui.widgets.new_folder_dialog import NewFolderDialog, free_name

    (tmp_path / "capa-analysis").mkdir()
    (tmp_path / "capa-analysis" / "x").write_text("")
    assert free_name(tmp_path, "capa-analysis") == "capa-analysis-2"
    dialog = NewFolderDialog(
        "Where should results go?", "why", "capa-analysis-2", tmp_path, "Create project folder"
    )
    qtbot.addWidget(dialog)
    assert dialog.create_button.text() == "Create project folder"
    assert dialog.create_button.isEnabled() and str(tmp_path) in dialog.full.text()
    assert dialog.folder() == tmp_path / "capa-analysis-2"
    dialog.name.setText("capa-analysis")  # taken and not empty
    assert not dialog.create_button.isEnabled() and "not empty" in dialog.error.text()
    dialog.name.setText("a/b")
    assert "cannot hold" in dialog.error.text()
    dialog.name.setText("ok")
    dialog.place.setText(str(tmp_path / "missing"))
    assert "is not a folder" in dialog.error.text()


def test_questions_and_forms_name_their_buttons(qtbot: QtBot) -> None:
    from PySide6.QtWidgets import QDialogButtonBox

    from capa_analyze.gui.widgets.specimen_dialogs import (
        ConditioningDialog,
        OxidationDialog,
        RegisterDialog,
    )

    for dialog, text in (
        (MeasurementDialog("RO-70"), "Log measurement"),
        (MeasurementsDialog(["RO-70", "RO-71"]), "Log measurements"),
        (RegisterDialog(["Red Oak"]), "Register"),
        (ConditioningDialog(["RO-70"]), "Log conditioning"),
        (OxidationDialog(["CU-1"]), "Log oxidation"),
        (MountingDialog(["RO-70"]), "Log mounting"),
    ):
        qtbot.addWidget(dialog)
        (box,) = dialog.findChildren(QDialogButtonBox)
        assert sorted(b.text() for b in box.buttons()) == sorted(["Cancel", text])


def test_a_long_list_scrolls_and_copies(qtbot: QtBot) -> None:
    from PySide6.QtGui import QGuiApplication

    from capa_analyze.gui.widgets.list_dialog import ListDialog

    lines = [f"RUN-{i}: the bundle cannot be read" for i in range(40)]
    dialog = ListDialog("Some runs were not processed", "why", lines)
    qtbot.addWidget(dialog)
    assert dialog.list.count() == 40
    dialog.copy()
    assert QGuiApplication.clipboard().text().splitlines() == lines


def test_specimen_forms_show_units_and_plain_names(qtbot: QtBot) -> None:
    from capa_analyze.gui.widgets.specimen_dialogs import stored

    dialog = MeasurementDialog("RO-70")
    qtbot.addWidget(dialog)
    assert dialog.quantity.currentText() == "Mass" and stored(dialog.quantity) == "mass"
    assert dialog.unit.text() == "g" and dialog.unit.isReadOnly()
    label = dialog.form.labelForField(dialog.readings)
    assert label is not None and label.text() == "Readings (g)"  # type: ignore[attr-defined]
    dialog.quantity.setCurrentIndex(dialog.quantity.findData("diameter"))
    assert dialog.unit.text() == "mm"
    dialog.readings.setText("69.04")
    assert dialog.understood.text() == "1 reading: 69.04 mm"
    assert dialog.item.currentText() == "Wood" and stored(dialog.item) == "wood"
    # A quantity typed in asks for its unit.
    dialog.quantity.setEditText("Bulk density")
    assert not dialog.unit.isReadOnly() and dialog.unit.text() == ""
    dialog.accept()
    assert "unit of Bulk density" in dialog.error.text()
    dialog.unit.setText("kg/m³")
    dialog.accept()
    value = _result(dialog)
    assert value is not None and value.quantity == "bulk_density" and value.unit == "kg/m³"


def _result(dialog: MeasurementDialog) -> MeasurementInput | None:
    """The form's result (a call, so mypy keeps no narrowing from before)."""
    return dialog.result_value
