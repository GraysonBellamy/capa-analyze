"""One-time import of the legacy specimen registry and samples workbook."""

from __future__ import annotations

import hashlib
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from capa_analyze.core.errors import SpecimenError
from capa_analyze.specimens import (
    MeasurementEntry,
    MountedEntry,
    NoteEntry,
    SpecimenDatabase,
    TestedEntry,
    importers,
)
from capa_analyze.specimens.importers import import_registry, import_samples_workbook

RUN = "2026-11-09_154440_OX25_RO-70"

REGISTRY = """\
# CAPA specimen masses, Red Oak (a small synthetic copy of the research registry).
schema_version = 1
material = "Red Oak"

[specimens.RO-70]
number = 70
foil_number = 114
foil_mass_g = 0.653401
dry_mass_g = 17.47692
dry_mass_date = 2026-10-27
note = "probably a typo on 10/06"
weighings = [
  { date = 2026-10-14, item = "wood", mass_g = 17.47838, balance = "analytical" },
  { date = 2026-10-27, item = "wood", mass_g = 17.47692, balance = "analytical", note = "final" },
  { date = 2026-10-27, item = "wood", mass_g = 17.48, balance = "high_capacity" },
  { date = 2026-11-06, item = "wood_foil_adhesive", mass_g = 20.92503, balance = "analytical" },
]

[specimens.RO-70.test]
run_id = "2026-11-09_154440_OX25_RO-70"
bundle = "25kW_21O2/2026-11-09_154440_OX25_RO-70"
note = "before: run bundle metadata"
[specimens.RO-70.test.before]
initial_mass_g = 17.4769
mounted_mass_g = 21.15
assembly_mass_g = 124.34
[specimens.RO-70.test.after]
mounted_mass_g = 3.64
ash_thickness_mm = 2.79
ash_mass_g = 0.08

[specimens.RO-75]
number = 75
nominal_thickness_mm = 12.0
dry_mass_g = 36.15
dry_mass_date = 2026-11-16
weighings = [
  { date = 2026-11-16, item = "wood", mass_g = 36.15, balance = "high_capacity" },
]
"""

HEADER = (
    "Sample No.",
    "Diam. (mm)",
    "Thickness (mm)",
    "Volume (m^3)",
    "Dry Mass (g)",
    "Oven Dry Mass (g)",
    "MC (%)",
    "Foil No.",
    "Epoxy",
    "Sample Assembly Mass",
    "Sample Assembly After Mass",
    "Sample After Mass",
    "Char Density",
    "Notes",
    "Mystery",
)
# openpyxl writes 16 significant digits, so these values survive the round trip exactly.
_EMPTY: tuple[None, ...] = (None,) * 7
ROWS: tuple[tuple[Any, ...], ...] = (
    (70, 69.09646666666666, 7.042149999999999, 2.6e-05, 17.47692, "-", None, 114.0, *_EMPTY),
    (
        *(71, 69.215, 7.029450000000001, 2.6e-05, 17.96297999999999, "17.5", 2.6, 116.0),
        *("Resbond 904", "124.5", 107.65, 4.48, "say 200", "Sample left on foil", "x"),
    ),
    (75, 69.3, 12.1, None, 36.2, None, None, 130.0, *_EMPTY),
    (None, 69.2, 7.0, None, 17.0, None, None, 10.2, *_EMPTY),  # a summary row
)


@pytest.fixture
def db(tmp_path: Path) -> SpecimenDatabase:
    return SpecimenDatabase.create(
        tmp_path / "db", "Test lab", {"Red Oak": "RO", "Douglas Fir": "DF"}
    )


@pytest.fixture
def registry(tmp_path: Path) -> Path:
    path = tmp_path / "research" / "red_oak" / "specimens.toml"
    path.parent.mkdir(parents=True)
    path.write_text(REGISTRY)
    return path


def _workbook(
    path: Path,
    rows: tuple[tuple[Any, ...], ...] = ROWS,
    header: tuple[str, ...] = HEADER,
) -> Path:
    from openpyxl import Workbook

    book = Workbook()
    sheet = book.active
    assert sheet is not None
    sheet.append(header)
    for row in rows:
        sheet.append(row)
    book.save(path)
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _by_key(db: SpecimenDatabase, specimen: str) -> dict[str, Any]:
    return {
        r.entry.source.key: r.entry for r in db.get(specimen).entries if r.entry.source is not None
    }


class TestRegistry:
    def test_import(self, db: SpecimenDatabase, registry: Path) -> None:
        before = _sha256(registry)
        report = import_registry(db, registry, by="importer")
        assert report.problems == ()
        assert _sha256(registry) == before
        ro70 = db.get("RO-70")
        assert ro70.status == "tested"
        dry = ro70.dry_mass()
        assert dry is not None and dry.value == 17.47692  # initial_mass_g 17.4769 is not a weighing
        assert ro70.record(dry.entries[0]).entry.at == date(2026, 10, 27)

        entries = _by_key(db, "RO-70")
        weighing = entries["registry:RO-70/weighing/2026-10-27/wood"]
        assert isinstance(weighing, MeasurementEntry)
        assert (weighing.instrument, weighing.resolution, weighing.note) == (
            "analytical",
            0.00001,
            "final",
        )
        assert weighing.source is not None and weighing.source.sha256 == before
        assert weighing.source.file == str(registry.resolve())
        assert "registry:RO-70/weighing/2026-10-27/wood#2" in entries
        assert not any("initial_mass_g" in key for key in entries)
        mounted = entries["registry:RO-70/foil_number"]
        assert isinstance(mounted, MountedEntry) and mounted.foil_number == 114
        foil = entries["registry:RO-70/foil_mass_g"]
        assert isinstance(foil, MeasurementEntry) and (foil.item, foil.value) == ("foil", 0.653401)
        assert isinstance(entries["registry:RO-70/note"], NoteEntry)
        tested = entries["registry:RO-70/test"]
        assert isinstance(tested, TestedEntry)
        assert (tested.run_id, tested.at) == (RUN, date(2026, 11, 9))
        ash = entries["registry:RO-70/test/after/ash_thickness_mm"]
        assert isinstance(ash, MeasurementEntry)
        assert (ash.quantity, ash.item, ash.phase, ash.value) == (
            "thickness",
            "residue",
            "after_test",
            2.79,
        )

        masses = ro70.test_masses(RUN)
        assert {k: v.value for k, v in masses.items()} == {
            "after_test.mounted": 3.64,
            "after_test.residue": 0.08,
            "before_test.assembly": 124.34,
            "before_test.mounted": 21.15,
        }
        assert db.get("RO-75").registration.nominal_thickness_mm == 12.0
        assert db.find_for_run(RUN, "OX25_RO-71", "Red Oak") is not None

    def test_reimport_skips_what_is_there(self, db: SpecimenDatabase, registry: Path) -> None:
        first = import_registry(db, registry, by="importer")
        files = sorted((db.root / "specimens").rglob("*.json"))
        second = import_registry(SpecimenDatabase.open(db.root), registry, by="someone else")
        assert second.written == ()
        assert second.problems == ()
        assert set(second.skipped) == set(first.written)
        assert sorted((db.root / "specimens").rglob("*.json")) == files

    def test_a_foil_on_record_is_the_number_written_on_it(
        self, tmp_path: Path, registry: Path
    ) -> None:
        db = SpecimenDatabase.create(
            tmp_path / "foils",
            "Test lab",
            {"Red Oak": "RO", "Copper foil": "CU"},
            {"Copper foil": {"form": "foil"}},
        )
        db.register("Red Oak", number=70, by="t")
        db.register("Copper foil", number=114, by="t")
        db.add(MountedEntry(specimen="RO-70", by="t", foil="CU-114"))
        report = import_registry(db, registry, by="importer")
        assert "registry:RO-70/foil_number" in report.skipped
        assert not [p for p in report.problems if "foil" in p]

    def test_changed_value_is_a_problem_not_an_entry(
        self, db: SpecimenDatabase, registry: Path
    ) -> None:
        import_registry(db, registry, by="importer")
        files = sorted((db.root / "specimens").rglob("*.json"))
        registry.write_text(
            REGISTRY.replace("mass_g = 17.47838", "mass_g = 17.47839").replace(
                "mounted_mass_g = 3.64", "mounted_mass_g = 3.64\nretainer_mass_g = 6.36"
            )
        )
        report = import_registry(db, registry, by="importer")
        assert report.written == ("registry:RO-70/test/after/retainer_mass_g",)
        assert len(report.problems) == 1
        assert report.problems[0].startswith("registry:RO-70/weighing/2026-10-14/wood:")
        assert "17.47838" in report.problems[0] and "supersede" in report.problems[0]
        assert len(sorted((db.root / "specimens").rglob("*.json"))) == len(files) + 1

    def test_dry_mass_mismatch_is_reported(self, db: SpecimenDatabase, registry: Path) -> None:
        registry.write_text(REGISTRY.replace("dry_mass_g = 17.47692", "dry_mass_g = 17.4769"))
        report = import_registry(db, registry, by="importer")
        assert len(report.problems) == 1
        assert "RO-70: the dry mass from the weighings is 17.47692 g" in report.problems[0]

    def test_unknown_material(self, db: SpecimenDatabase, registry: Path) -> None:
        registry.write_text(REGISTRY.replace('"Red Oak"', '"Balsa"'))
        with pytest.raises(SpecimenError, match="Balsa"):
            import_registry(db, registry, by="importer")

    def test_not_a_registry(self, db: SpecimenDatabase, tmp_path: Path) -> None:
        path = tmp_path / "other.toml"
        path.write_text('title = "x"\n')
        with pytest.raises(SpecimenError, match="not a specimen registry"):
            import_registry(db, path, by="importer")


class TestWorkbook:
    def test_import_after_the_registry(
        self, db: SpecimenDatabase, registry: Path, tmp_path: Path
    ) -> None:
        import_registry(db, registry, by="importer")
        book = _workbook(tmp_path / "samples.xlsx")
        before = _sha256(book)
        report = import_samples_workbook(db, book, "Red Oak", by="importer")
        assert _sha256(book) == before

        # The registry's weighings win over the workbook's Dry Mass, which is checked.
        assert "workbook:RO-70/Dry Mass (g)" in report.skipped
        assert "workbook:RO-70/mounted" in report.skipped
        assert "workbook:RO-75/Dry Mass (g)" in report.skipped
        assert sorted(report.problems) == sorted(
            [
                "samples.xlsx: column 'Mystery' is not imported: what it holds is not known. "
                "Ask for it to be added to the importer if it matters.",
                "workbook:RO-75/Dry Mass (g): the workbook gives 36.2 g, but the dry mass from "
                "RO-75's weighings is 36.15 g. The weighings are used; check which is right.",
            ]
        )
        ro70 = db.get("RO-70")
        diameter = ro70.diameter()
        assert diameter is not None and diameter.value == 69.09646666666666
        thickness = ro70.thickness()
        assert thickness is not None and thickness.value == 7.042149999999999
        dry = ro70.dry_mass()
        assert dry is not None and dry.value == 17.47692
        source = ro70.record(dry.entries[0]).entry.source
        assert source is not None and source.key.startswith("registry:")
        mounted75 = _by_key(db, "RO-75")["workbook:RO-75/mounted"]
        assert isinstance(mounted75, MountedEntry) and mounted75.foil_number == 130

        # RO-71 is only in the workbook.
        ro71 = db.get("RO-71")
        assert ro71.status == "tested"
        dry71 = ro71.dry_mass()
        assert dry71 is not None and dry71.value == 17.96297999999999
        entries = _by_key(db, "RO-71")
        assert entries["workbook:RO-71/Oven Dry Mass (g)"].value == 17.5
        assert entries["workbook:RO-71/Oven Dry Mass (g)"].item == "wood_oven_dry"
        assert entries["workbook:RO-71/MC (%)"].unit == "%"
        assert entries["workbook:RO-71/Sample Assembly Mass"].value == 124.5
        assert entries["workbook:RO-71/Sample Assembly Mass"].phase == "before_test"
        after = entries["workbook:RO-71/Sample After Mass"]
        assert (after.item, after.phase, after.value) == ("mounted", "after_test", 4.48)
        assert entries["workbook:RO-71/mounted"].adhesive == "Resbond 904"
        assert entries["workbook:RO-71/tested"].run_id is None
        assert entries["workbook:RO-71/Notes"].text == "Sample left on foil"
        assert entries["workbook:RO-71/Char Density"].text == "Workbook, Char Density: say 200"
        assert not any("Volume" in key for key in entries)
        assert [s.id for s in db.specimens()] == ["RO-70", "RO-71", "RO-75"]

    def test_reimport_skips_what_is_there(
        self, db: SpecimenDatabase, registry: Path, tmp_path: Path
    ) -> None:
        import_registry(db, registry, by="importer")
        book = _workbook(tmp_path / "samples.xlsx")
        first = import_samples_workbook(db, book, "Red Oak", by="importer")
        second = import_samples_workbook(SpecimenDatabase.open(db.root), book, "Red Oak", "x")
        assert second.written == ()
        assert set(second.skipped) == set(first.written) | set(first.skipped)
        assert second.problems == first.problems

    def test_changed_value_and_different_foil(
        self, db: SpecimenDatabase, registry: Path, tmp_path: Path
    ) -> None:
        import_registry(db, registry, by="importer")
        book = _workbook(tmp_path / "samples.xlsx")
        import_samples_workbook(db, book, "Red Oak", by="importer")
        rows = list(ROWS)
        rows[0] = (70, 69.1, *ROWS[0][2:7], 115.0, *ROWS[0][8:])
        _workbook(book, tuple(rows))
        report = import_samples_workbook(db, book, "Red Oak", by="importer")
        assert report.written == ()
        changed = [p for p in report.problems if p.startswith("workbook:RO-70/")]
        assert len(changed) == 2
        assert "69.09646666666666" in changed[0] and "69.1" in changed[0]
        assert "foil 115" in changed[1] and "foil 114" in changed[1]
        diameter = db.get("RO-70").diameter()
        assert diameter is not None and diameter.value == 69.09646666666666

    def test_workbook_alone_takes_its_dry_mass(self, db: SpecimenDatabase, tmp_path: Path) -> None:
        book = _workbook(tmp_path / "samples.xlsx")
        import_samples_workbook(db, book, "Red Oak", by="importer")
        dry = db.get("RO-70").dry_mass()
        assert dry is not None and dry.value == 17.47692

    def test_needs_the_excel_extra(
        self, db: SpecimenDatabase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(importers, "find_spec", lambda name: None)
        with pytest.raises(SpecimenError, match='"excel" extra'):
            import_samples_workbook(db, tmp_path / "samples.xlsx", "Red Oak", by="importer")

    def test_not_a_samples_workbook(self, db: SpecimenDatabase, tmp_path: Path) -> None:
        path = _workbook(tmp_path / "other.xlsx", (("a", 1),), ("Name", "Value"))
        with pytest.raises(SpecimenError, match="not a samples workbook"):
            import_samples_workbook(db, path, "Red Oak", by="importer")
