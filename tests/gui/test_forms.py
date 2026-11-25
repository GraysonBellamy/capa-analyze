"""Numbers typed into the app's forms follow one rule, and the forms say what they read."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from pytestqt.qtbot import QtBot

from capa_analyze.gui.numbers import describe_readings, parse_number, parse_readings
from capa_analyze.gui.viewmodels.specimens import MeasurementInput
from capa_analyze.gui.widgets.addendum_dialog import AdditionDialog
from capa_analyze.gui.widgets.specimen_dialogs import MeasurementDialog, WeighingSessionDialog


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


def test_measurement_form_shows_and_refuses(qtbot: QtBot) -> None:
    dialog = MeasurementDialog("RO-70")
    qtbot.addWidget(dialog)
    dialog.readings.setText("17.4 17.6")
    assert dialog.understood.text().startswith("2 readings: 17.4, 17.6")
    dialog.readings.setText("17,47")
    assert "point for decimals" in dialog.understood.text()
    dialog.accept()
    assert dialog.result_value is None and "point for decimals" in dialog.error.text()


def test_weighing_session_shows_each_row(qtbot: QtBot) -> None:
    dialog = WeighingSessionDialog(["RO-70", "RO-71"])
    qtbot.addWidget(dialog)
    dialog.table.item(0, 1).setText("18.1 18.3")  # type: ignore[union-attr]
    dialog.table.item(1, 1).setText("17,47")  # type: ignore[union-attr]
    assert dialog.table.item(0, 2).text().startswith("2 readings")  # type: ignore[union-attr]
    assert "point for decimals" in dialog.table.item(1, 2).text()  # type: ignore[union-attr]
    dialog.accept()
    assert dialog.result_value is None and "Row 2" in dialog.error.text()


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
        MountingDialog,
        RegisterDialog,
    )

    for dialog, text in (
        (MeasurementDialog("RO-70"), "Log measurement"),
        (WeighingSessionDialog(["RO-70"]), "Log weighings"),
        (RegisterDialog(["Red Oak"]), "Register"),
        (ConditioningDialog("RO-70"), "Log conditioning"),
        (MountingDialog("RO-70"), "Log mounting"),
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
