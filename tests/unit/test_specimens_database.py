"""The specimen database: folder, entries, corrections and derived values."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from capa_analyze.core.errors import SpecimenError
from capa_analyze.specimens import (
    ConditioningEntry,
    MeasurementEntry,
    MountedEntry,
    NoteEntry,
    OxidizedEntry,
    RegisteredEntry,
    RetiredEntry,
    SpecimenDatabase,
    TagsEntry,
    TestedEntry,
    parse_entry,
)

MATERIALS = {"Red Oak": "RO", "Douglas Fir": "DF"}
RUN = "2026-11-09_154440_OX25_RO-70"


@pytest.fixture
def db(tmp_path: Path) -> SpecimenDatabase:
    return SpecimenDatabase.create(tmp_path / "db", "Test lab", MATERIALS)


def _mass(specimen: str, *readings: float, **fields: Any) -> MeasurementEntry:
    return MeasurementEntry(
        specimen=specimen, by="tester", quantity="mass", readings=readings, **fields
    )


def _entry_files(db: SpecimenDatabase, specimen: str) -> list[Path]:
    return sorted((db.root / "specimens" / specimen / "entries").iterdir())


class TestFolder:
    def test_create_and_open(self, tmp_path: Path) -> None:
        path = tmp_path / "db"
        SpecimenDatabase.create(path, "Fire lab", MATERIALS)
        marker = (path / "capa-specimens.toml").read_text()
        assert "schema = 1" in marker
        assert '"Red Oak" = "RO"' in marker
        db = SpecimenDatabase.open(path)
        assert db.name == "Fire lab"
        assert db.materials == MATERIALS
        assert db.specimens() == ()
        assert db.problems == ()

    def test_open_refuses_a_folder_that_is_not_a_database(self, tmp_path: Path) -> None:
        with pytest.raises(SpecimenError, match="not a specimen database"):
            SpecimenDatabase.open(tmp_path)

    def test_open_refuses_a_newer_schema(self, tmp_path: Path) -> None:
        (tmp_path / "capa-specimens.toml").write_text('schema = 2\nname = "x"\n')
        with pytest.raises(SpecimenError, match="newer capa-analyze"):
            SpecimenDatabase.open(tmp_path)

    def test_create_refuses_a_folder_with_files(self, tmp_path: Path) -> None:
        (tmp_path / "something.txt").write_text("x")
        with pytest.raises(SpecimenError, match="not an empty folder"):
            SpecimenDatabase.create(tmp_path, "x", MATERIALS)

    def test_create_refuses_shared_or_bad_prefixes(self, tmp_path: Path) -> None:
        with pytest.raises(SpecimenError, match="share a prefix"):
            SpecimenDatabase.create(tmp_path / "a", "x", {"Red Oak": "RO", "Red Pine": "RO"})
        with pytest.raises(SpecimenError, match="capital letters"):
            SpecimenDatabase.create(tmp_path / "b", "x", {"Red Oak": "ro"})

    def test_unknown_material_names_the_remedy(self, db: SpecimenDatabase) -> None:
        with pytest.raises(SpecimenError, match=r"Add it under \[materials\]"):
            db.register("Balsa", by="tester")


class TestRegister:
    def test_next_free_number_and_explicit_number(self, db: SpecimenDatabase) -> None:
        assert db.register("Red Oak", by="tester").id == "RO-1"
        assert db.register("red oak", number=70, by="tester", form="disk").id == "RO-70"
        assert db.register("Red Oak", by="tester").id == "RO-71"
        assert db.register("Douglas Fir", by="tester").id == "DF-1"
        ro70 = db.get("RO-70")
        assert (ro70.material, ro70.number, ro70.status) == ("Red Oak", 70, "registered")
        assert ro70.registration.form == "disk"

    def test_taken_number_is_refused(self, db: SpecimenDatabase) -> None:
        db.register("Red Oak", number=5, by="tester")
        with pytest.raises(SpecimenError, match="already in the database"):
            db.register("Red Oak", number=5, by="tester")

    def test_clash_takes_the_next_number(
        self, db: SpecimenDatabase, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        db.register("Red Oak", by="tester")
        db.register("Red Oak", by="tester")
        # Another computer took RO-1 and RO-2 between our scan and our mkdir.
        monkeypatch.setattr(db, "_highest_number", lambda prefix: 0)
        assert db.register("Red Oak", by="tester").id == "RO-3"

    def test_two_computers_share_one_database(self, db: SpecimenDatabase) -> None:
        other = SpecimenDatabase.open(db.root)
        db.register("Red Oak", by="pc1")
        assert other.register("Red Oak", by="pc2").id == "RO-2"
        assert db.get("RO-2").registration.by == "pc2"  # found without a reload
        other.add(NoteEntry(specimen="RO-1", by="pc2", text="seen from the other PC"))
        assert len(db.get("RO-1").entries) == 1
        db.reload()
        assert len(db.get("RO-1").entries) == 2

    def test_bad_field_leaves_no_folder(self, db: SpecimenDatabase) -> None:
        with pytest.raises(SpecimenError, match="nominal_diameter_mm"):
            db.register("Red Oak", by="tester", nominal_diameter_mm=-1.0)
        assert list((db.root / "specimens").iterdir()) == []

    def test_correcting_the_registration(self, db: SpecimenDatabase) -> None:
        first = db.register("Red Oak", number=3, by="tester").registration
        with pytest.raises(SpecimenError, match="already registered"):
            db.add(RegisteredEntry(specimen="RO-3", by="t", material="Red Oak", number=3))
        with pytest.raises(SpecimenError, match="must keep material"):
            db.supersede(
                first.id,
                RegisteredEntry(specimen="RO-3", by="t", material="Red Oak", number=4),
                "typo",
            )
        db.supersede(
            first.id,
            RegisteredEntry(
                specimen="RO-3", by="t", material="Red Oak", number=3, nominal_thickness_mm=7.0
            ),
            "thickness was left out",
        )
        assert db.get("RO-3").registration.nominal_thickness_mm == 7.0


class TestEntries:
    def test_written_atomically_as_one_file_named_by_id(self, db: SpecimenDatabase) -> None:
        db.register("Red Oak", number=70, by="tester")
        entry = db.add(_mass("RO-70", 17.47692, item="wood", at=date(2026, 10, 27)))
        files = _entry_files(db, "RO-70")
        assert [p.name for p in files if p.stem == entry.id] == [f"{entry.id}.json"]
        assert not [p for p in files if p.name.startswith(".")]
        data = json.loads((files[-1].parent / f"{entry.id}.json").read_text())
        assert data["schema"] == 1
        assert data["kind"] == "measurement"
        assert data["at"] == "2026-10-27"
        assert data["unit"] == "g"
        assert entry.recorded_utc.tzinfo is not None

    def test_failed_write_leaves_nothing(
        self, db: SpecimenDatabase, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        db.register("Red Oak", number=70, by="tester")
        before = _entry_files(db, "RO-70")

        def fail(src: Any, dst: Any) -> None:
            raise OSError("disk full")

        monkeypatch.setattr(os, "rename", fail)
        with pytest.raises(SpecimenError, match="cannot be written"):
            db.add(NoteEntry(specimen="RO-70", by="tester", text="x"))
        assert _entry_files(db, "RO-70") == before
        assert len(db.get("RO-70").entries) == 1

    def test_ids_increase_in_writing_order(self, db: SpecimenDatabase) -> None:
        db.register("Red Oak", number=1, by="tester")
        ids = [db.add(NoteEntry(specimen="RO-1", by="t", text=str(i))).id for i in range(20)]
        assert ids == sorted(ids)
        assert len(set(ids)) == 20

    def test_round_trip_keeps_values_exact(self, db: SpecimenDatabase) -> None:
        db.register("Red Oak", number=70, by="tester")
        db.add(
            MeasurementEntry(
                specimen="RO-70",
                by="tester",
                quantity="diameter",
                item="wood",
                readings=(69.09646666666666,),
            )
        )
        reopened = SpecimenDatabase.open(db.root)
        diameter = reopened.get("RO-70").diameter()
        assert diameter is not None
        assert diameter.value == 69.09646666666666
        assert diameter.unit == "mm"

    def test_validation(self) -> None:
        with pytest.raises(ValidationError, match="convert the readings to g"):
            _mass("RO-1", 17476.92, item="wood", unit="mg")
        with pytest.raises(ValidationError, match="give the unit"):
            MeasurementEntry(specimen="RO-1", by="t", quantity="length", item="x", readings=(1.0,))
        corrected = NoteEntry(
            specimen="RO-1", by="t", text="x", supersedes=("20261119T120000000000Z_abcdef",)
        )
        assert corrected.reason is None  # a correction's reason is optional
        with pytest.raises(ValidationError, match="time zone"):
            NoteEntry(specimen="RO-1", by="t", text="x", at=datetime(2026, 11, 19, 12, 0))
        with pytest.raises(ValidationError, match="retired"):
            RetiredEntry(specimen="RO-1", by="t")
        with pytest.raises(ValidationError):
            _mass("RO-1", float("nan"), item="wood")
        with pytest.raises(ValidationError):
            NoteEntry(specimen="RO-01", by="t", text="x")
        other = MeasurementEntry(
            specimen="RO-1", by="t", quantity="length", item="x", readings=(1.0,), unit="m"
        )
        assert other.unit == "m"

    def test_at_may_be_a_time_a_date_or_unknown(self, db: SpecimenDatabase) -> None:
        db.register("Red Oak", number=1, by="tester")
        local = timezone(timedelta(hours=-5))
        for at in (datetime(2026, 11, 19, 9, 30, tzinfo=local), date(2026, 11, 19), None):
            stored = db.add(NoteEntry(specimen="RO-1", by="t", text="x", at=at))
            assert parse_entry(json.loads(stored.model_dump_json(by_alias=True))).at == at

    def test_unreadable_entries_are_reported_not_raised(self, db: SpecimenDatabase) -> None:
        db.register("Red Oak", number=70, by="tester")
        entries = db.root / "specimens" / "RO-70" / "entries"
        (entries / "20261119T120000000000Z_abcdef.json").write_text("{ not json")
        (entries / ".20261119T120000000001Z_abcdef.json.tmp").write_text("half written")
        reopened = SpecimenDatabase.open(db.root)
        assert len(reopened.get("RO-70").entries) == 1
        assert len(reopened.problems) == 1
        assert "20261119T120000000000Z_abcdef.json cannot be read" in reopened.problems[0]

    def test_entry_in_the_wrong_folder_is_reported(self, db: SpecimenDatabase) -> None:
        db.register("Red Oak", number=1, by="tester")
        db.register("Red Oak", number=2, by="tester")
        note = db.add(NoteEntry(specimen="RO-1", by="t", text="x"))
        src = db.root / "specimens" / "RO-1" / "entries" / f"{note.id}.json"
        os.replace(src, db.root / "specimens" / "RO-2" / "entries" / src.name)
        db.reload()
        assert any("Move the file back" in p for p in db.problems)

    def test_entry_for_an_unregistered_specimen_is_refused(self, db: SpecimenDatabase) -> None:
        with pytest.raises(SpecimenError, match="Register the specimen first"):
            db.add(NoteEntry(specimen="RO-9", by="t", text="x"))


class TestSupersede:
    def test_superseded_entries_stay_but_stop_counting(self, db: SpecimenDatabase) -> None:
        db.register("Red Oak", number=70, by="tester")
        typo = db.add(_mass("RO-70", 17.0, item="wood", at=date(2026, 10, 6)))
        good = db.add(_mass("RO-70", 17.5, item="wood", at=date(2026, 10, 7)))
        dry = db.get("RO-70").dry_mass()
        assert dry is not None and dry.entries == (typo.id,)
        fix = db.supersede(
            typo.id,
            _mass("RO-70", 17.6, item="wood", at=date(2026, 10, 6)),
            "17.0 was a typing error for 17.6",
        )
        specimen = db.get("RO-70")
        old = specimen.record(typo.id)
        assert not old.active and old.superseded_by == (fix.id,)
        assert specimen.record(fix.id).entry.supersedes == (typo.id,)
        dry = specimen.dry_mass()
        assert dry is not None and dry.value == 17.5 and dry.entries == (good.id,)
        assert len(_entry_files(db, "RO-70")) == 4  # nothing removed

    def test_supersede_checks_ids(self, db: SpecimenDatabase) -> None:
        db.register("Red Oak", number=1, by="tester")
        db.register("Red Oak", number=2, by="tester")
        note = db.add(NoteEntry(specimen="RO-1", by="t", text="x"))
        with pytest.raises(SpecimenError, match="own specimen"):
            db.supersede(note.id, NoteEntry(specimen="RO-2", by="t", text="y"), "wrong disc")
        fixed = db.supersede(note.id, NoteEntry(specimen="RO-1", by="t", text="y"), " ")
        assert fixed.reason is None and fixed.supersedes == (note.id,)
        with pytest.raises(SpecimenError, match="at least one"):
            db.supersede([], NoteEntry(specimen="RO-1", by="t", text="y"), "x")

    def test_retire_and_undo(self, db: SpecimenDatabase) -> None:
        db.register("Red Oak", number=1, by="tester")
        retired = db.add(RetiredEntry(specimen="RO-1", by="t", reason="cracked"))
        assert db.get("RO-1").status == "retired"
        db.supersede(
            retired.id, NoteEntry(specimen="RO-1", by="t", text="not cracked"), "wrong disc"
        )
        assert db.get("RO-1").status == "registered"


class TestSpecimen:
    def test_status_follows_the_furthest_stage(self, db: SpecimenDatabase) -> None:
        db.register("Red Oak", number=1, by="tester")
        db.add(ConditioningEntry(specimen="RO-1", by="t", method="vacuum_oven", temperature_c=40))
        assert db.get("RO-1").status == "conditioning"
        db.add(MountedEntry(specimen="RO-1", by="t", foil_number=114, adhesive="Resbond 904"))
        db.add(ConditioningEntry(specimen="RO-1", by="t", method="vacuum_oven"))
        assert db.get("RO-1").status == "mounted"
        db.add(TestedEntry(specimen="RO-1", by="t", run_id=RUN))
        assert db.get("RO-1").status == "tested"
        assert db.get("RO-1").run_ids() == (RUN,)

    def test_tags(self, db: SpecimenDatabase) -> None:
        db.register("Red Oak", number=1, by="tester", tags=("batch-a",))
        db.add(TagsEntry(specimen="RO-1", by="t", add=("oil", "12 mm")))
        db.add(TagsEntry(specimen="RO-1", by="t", remove=("oil",)))
        assert db.get("RO-1").tags == ("12 mm", "batch-a")

    def test_dry_mass_rule(self, db: SpecimenDatabase) -> None:
        db.register("Red Oak", number=1, by="tester")
        assert db.get("RO-1").dry_mass() is None
        db.add(_mass("RO-1", 17.6, item="wood", phase="preparation"))
        repeats = db.add(_mass("RO-1", 17.5, 17.3, item="wood"))  # mean 17.4 counts
        db.add(_mass("RO-1", 17.35, item="wood", phase="before_test"))
        db.add(_mass("RO-1", 3.0, item="wood", phase="after_test"))
        db.add(_mass("RO-1", 0.65, item="foil"))
        db.add(
            MeasurementEntry(
                specimen="RO-1", by="t", quantity="diameter", item="wood", readings=(1.0,)
            )
        )
        dry = db.get("RO-1").dry_mass()
        assert dry is not None
        assert dry.value == pytest.approx(17.4)
        assert dry.unit == "g"
        assert dry.entries == (repeats.id,)
        path = db.root / "specimens" / "RO-1" / "entries" / f"{repeats.id}.json"
        assert dry.entry_sha256 == {repeats.id: hashlib.sha256(path.read_bytes()).hexdigest()}
        assert "lowest" in dry.rule

    def test_dry_mass_of_one_reading_is_exact(self, db: SpecimenDatabase) -> None:
        db.register("Red Oak", number=1, by="tester")
        db.add(_mass("RO-1", 17.470419999999997, item="wood"))
        dry = SpecimenDatabase.open(db.root).get("RO-1").dry_mass()
        assert dry is not None and dry.value == 17.470419999999997

    def test_diameter_is_the_latest_before_the_test(self, db: SpecimenDatabase) -> None:
        db.register("Red Oak", number=1, by="tester")

        def caliper(*values: float, **fields: Any) -> MeasurementEntry:
            return db.add(
                MeasurementEntry(
                    specimen="RO-1", by="t", quantity="diameter", readings=values, **fields
                )
            )

        caliper(69.5, item="wood")  # no date: oldest
        dated = caliper(69.2, item="wood", at=date(2026, 10, 2))
        caliper(69.0, item="wood", at=date(2026, 10, 1))  # recorded later, happened earlier
        caliper(61.5, item="residue", phase="after_test", at=date(2026, 11, 1))
        caliper(68.0, item="wood", phase="after_test", at=date(2026, 11, 1))
        diameter = db.get("RO-1").diameter()
        assert diameter is not None and diameter.entries == (dated.id,)
        assert diameter.value == 69.2
        repeat = caliper(
            69.1, 69.3, 69.2, item="wood", at=date(2026, 10, 2)
        )  # same day: later recorded
        diameter = db.get("RO-1").diameter()
        assert diameter is not None and diameter.entries == (repeat.id,)
        assert diameter.value == pytest.approx(69.2)
        assert db.get("RO-1").thickness() is None

    def test_test_masses(self, db: SpecimenDatabase) -> None:
        db.register("Red Oak", number=70, by="tester")
        day = date(2026, 11, 9)
        db.add(_mass("RO-70", 21.0, item="mounted", phase="before_test", run_id=RUN, at=day))
        later = db.add(
            _mass("RO-70", 21.15, item="mounted", phase="before_test", run_id=RUN, at=day)
        )
        db.add(_mass("RO-70", 3.64, item="mounted", phase="after_test", run_id=RUN, at=day))
        db.add(_mass("RO-70", 9.9, item="mounted", phase="after_test", run_id="other", at=day))
        masses = db.get("RO-70").test_masses(RUN)
        assert sorted(masses) == ["after_test.mounted", "before_test.mounted"]
        assert masses["before_test.mounted"].value == 21.15
        assert masses["before_test.mounted"].entries == (later.id,)
        assert masses["after_test.mounted"].value == 3.64

    def test_entries_are_in_the_order_they_happened(self, db: SpecimenDatabase) -> None:
        db.register("Red Oak", number=1, by="tester")
        late = db.add(NoteEntry(specimen="RO-1", by="t", text="b", at=date(2026, 11, 2)))
        early = db.add(NoteEntry(specimen="RO-1", by="t", text="a", at=date(2026, 11, 1)))
        timed = db.add(
            NoteEntry(specimen="RO-1", by="t", text="c", at=datetime(2026, 11, 1, 9, tzinfo=UTC))
        )
        ids = [r.id for r in db.get("RO-1").entries]
        assert ids[1:] == [early.id, timed.id, late.id]

    def test_add_photo(self, db: SpecimenDatabase, tmp_path: Path) -> None:
        db.register("Red Oak", number=1, by="tester")
        photo = tmp_path / "Back Face.JPG"
        photo.write_bytes(b"\xff\xd8 a photo")
        digest = hashlib.sha256(photo.read_bytes()).hexdigest()
        first = db.add_photo("RO-1", photo, "back face after the test", "tester")
        second = db.add_photo("RO-1", photo, "the same photo again", "tester")
        assert first.file == second.file == f"files/{digest}.jpg"
        assert first.sha256 == digest
        files = list((db.root / "specimens" / "RO-1" / "files").iterdir())
        assert [p.name for p in files] == [f"{digest}.jpg"]
        files[0].unlink()
        db.reload()
        assert any("Copy the photo back" in p for p in db.problems)


FOIL_DEFAULTS = {
    "Copper foil": {
        "form": "foil",
        "batch": "C11000 copper, annealed",
        "nominal_thickness_mm": 0.0127,
        "nominal_diameter_mm": 83.69,
    }
}


class TestFoils:
    @pytest.fixture
    def lab(self, tmp_path: Path) -> SpecimenDatabase:
        return SpecimenDatabase.create(
            tmp_path / "lab", "Test lab", {**MATERIALS, "Copper foil": "CU"}, FOIL_DEFAULTS
        )

    def test_defaults_are_kept_in_the_marker_file(self, lab: SpecimenDatabase) -> None:
        text = (lab.root / "capa-specimens.toml").read_text()
        assert '[defaults."Copper foil"]' in text and "nominal_thickness_mm = 0.0127" in text
        reopened = SpecimenDatabase.open(lab.root)
        assert reopened.material_defaults("copper foil") == FOIL_DEFAULTS["Copper foil"]
        assert reopened.material_defaults("Red Oak") == {}
        assert reopened.foil_materials() == ("Copper foil",)

    def test_defaults_must_name_a_listed_material(self, tmp_path: Path) -> None:
        with pytest.raises(SpecimenError, match="not listed under"):
            SpecimenDatabase.create(tmp_path / "x", "lab", MATERIALS, {"Copper": {"form": "foil"}})
        (tmp_path / "y").mkdir()
        (tmp_path / "y" / "capa-specimens.toml").write_text(
            'schema = 1\nname = "lab"\n[materials]\n"Red Oak" = "RO"\n'
            '[defaults."Red Oak"]\nshape = "disk"\n'
        )
        with pytest.raises(SpecimenError, match="shape"):
            SpecimenDatabase.open(tmp_path / "y")

    def test_registration_takes_the_defaults_unless_given(self, lab: SpecimenDatabase) -> None:
        foil = lab.register("Copper foil", number=12, by="t")
        assert foil.is_foil and foil.item == "foil"
        assert foil.registration.batch == "C11000 copper, annealed"
        cut = lab.register("Copper foil", number=13, by="t", nominal_diameter_mm=None)
        assert cut.registration.nominal_diameter_mm is None  # given as empty: stays empty
        assert cut.registration.nominal_thickness_mm == 0.0127
        wood = lab.register("Red Oak", number=1, by="t")
        assert not wood.is_foil and wood.registration.form is None

    def test_register_many_numbers_on_and_writes_nothing_when_one_is_taken(
        self, lab: SpecimenDatabase
    ) -> None:
        found = lab.register_many("Copper foil", 3, number=20, by="t")
        assert [f.id for f in found] == ["CU-20", "CU-21", "CU-22"]
        with pytest.raises(SpecimenError, match="CU-20, CU-21, CU-22 are already in the"):
            lab.register_many("Copper foil", 4, number=19, by="t")
        assert [s.id for s in lab.specimens()] == ["CU-20", "CU-21", "CU-22"]
        more = lab.register_many("Copper foil", 2, by="t")
        assert [f.id for f in more] == ["CU-23", "CU-24"]
        with pytest.raises(SpecimenError, match="at least one"):
            lab.register_many("Copper foil", 0, by="t")

    def test_size_is_nominal_until_measured(self, lab: SpecimenDatabase) -> None:
        foil = lab.register("Copper foil", number=12, by="t")
        thickness = foil.thickness()
        assert thickness is not None and thickness.value == 0.0127
        assert thickness.rule.startswith("nominal thickness")
        assert thickness.entries == (foil.registration.id,)
        lab.add(
            MeasurementEntry(
                specimen="CU-12", by="t", quantity="diameter", item="foil", readings=(76.0, 76.4)
            )
        )
        diameter = lab.get("CU-12").diameter()
        assert diameter is not None and diameter.value == pytest.approx(76.2)
        assert "measurement of the foil (item foil)" in diameter.rule
        # A wood disc never takes a nominal size: processing has its own fallback.
        lab.register("Red Oak", number=1, by="t", nominal_diameter_mm=70.0)
        assert lab.get("RO-1").diameter() is None

    def test_foil_mass_is_the_latest_before_the_test(self, lab: SpecimenDatabase) -> None:
        lab.register("Copper foil", number=12, by="t")
        lab.add(_mass("CU-12", 0.5100, item="foil", at=date(2026, 11, 1)))
        assert lab.get("CU-12").foil_mass().value == 0.51  # type: ignore[union-attr]
        lab.add(_mass("CU-12", 0.5123, item="foil", at=date(2026, 11, 2)))  # after oxidation
        lab.add(_mass("CU-12", 0.9, item="foil", phase="after_test", run_id=RUN))
        mass = lab.get("CU-12").foil_mass()
        assert mass is not None and mass.value == 0.5123 and "latest" in mass.rule
        assert lab.get("CU-12").dry_mass() is None

    def test_oxidized_status(self, lab: SpecimenDatabase) -> None:
        lab.register("Copper foil", number=12, by="t")
        lab.add(
            OxidizedEntry(
                specimen="CU-12", by="t", temperature_c=400, duration_h=2, atmosphere="air"
            )
        )
        foil = lab.get("CU-12")
        assert foil.status == "oxidized"
        step = foil.oxidation()
        assert step is not None and (step.temperature_c, step.atmosphere) == (400, "air")

    def test_gluing_names_a_foil_that_is_free(self, lab: SpecimenDatabase) -> None:
        lab.register_many("Red Oak", 3, number=70, by="t")
        lab.register_many("Copper foil", 2, number=12, by="t")
        with pytest.raises(SpecimenError, match="CU-99 is not in the database"):
            lab.add(MountedEntry(specimen="RO-70", by="t", foil="CU-99"))
        with pytest.raises(SpecimenError, match="RO-71 is not a foil"):
            lab.add(MountedEntry(specimen="RO-70", by="t", foil="RO-71"))
        with pytest.raises(SpecimenError, match="CU-12 is a foil"):
            lab.add(MountedEntry(specimen="CU-12", by="t", foil="CU-13"))
        first = lab.add(MountedEntry(specimen="RO-70", by="t", foil="CU-12"))
        assert lab.foil_of("RO-70").id == "CU-12"  # type: ignore[union-attr]
        assert lab.glued_to("CU-12").id == "RO-70"  # type: ignore[union-attr]
        assert lab.glued_to("CU-13") is None
        with pytest.raises(SpecimenError, match="CU-12 is already glued to RO-70"):
            lab.add(MountedEntry(specimen="RO-71", by="t", foil="CU-12"))
        with pytest.raises(SpecimenError, match="RO-70 is already glued to CU-12"):
            lab.add(MountedEntry(specimen="RO-70", by="t", foil="CU-13"))
        again = lab.add(MountedEntry(specimen="RO-70", by="t", foil="CU-12", paint="Pyromark"))
        # A correction to another foil must replace every mounting naming the old one.
        to_13 = MountedEntry(specimen="RO-70", by="t", foil="CU-13")
        with pytest.raises(SpecimenError, match="RO-70 is already glued to CU-12"):
            lab.supersede(first.id, to_13, "wrong foil")
        lab.supersede([first.id, again.id], to_13, "wrong foil")
        assert lab.foil_of("RO-70").id == "CU-13"  # type: ignore[union-attr]
        assert lab.glued_to("CU-12") is None
        lab.add(MountedEntry(specimen="RO-71", by="t", foil="CU-12"))  # free again
        with pytest.raises(SpecimenError, match="CU-13 is already glued to RO-70"):
            lab.add(MountedEntry(specimen="RO-72", by="t", foil="CU-13"))
        lab.register("Copper foil", number=14, by="t")
        lab.add(RetiredEntry(specimen="CU-14", by="t", reason="torn"))
        with pytest.raises(SpecimenError, match="CU-14 is retired"):
            lab.add(MountedEntry(specimen="RO-72", by="t", foil="CU-14"))

    def test_mounting_takes_an_id_or_a_number(self) -> None:
        with pytest.raises(ValidationError, match="not both"):
            MountedEntry(specimen="RO-1", by="t", foil="CU-1", foil_number=1)
        with pytest.raises(ValidationError, match="itself"):
            MountedEntry(specimen="CU-1", by="t", foil="CU-1")
        assert MountedEntry(specimen="RO-1", by="t", foil_number=114).foil_label == "foil 114"
        assert MountedEntry(specimen="RO-1", by="t", foil="CU-1").foil_label == "CU-1"

    def test_a_foil_number_is_read_by_the_one_foil_material(
        self, lab: SpecimenDatabase, db: SpecimenDatabase
    ) -> None:
        assert lab.resolve_foil(" 12 ") == "CU-12"
        assert lab.resolve_foil("cu-12") == "CU-12"
        with pytest.raises(SpecimenError, match="not a foil number or id"):
            lab.resolve_foil("12a")
        with pytest.raises(SpecimenError, match="no foil material"):
            db.resolve_foil("12")
        db.register("Red Oak", number=1, by="t", form="foil")  # a foil registered by hand
        assert db.foil_materials() == ("Red Oak",)

    def test_two_computers_gluing_one_foil_is_reported(self, lab: SpecimenDatabase) -> None:
        lab.register_many("Red Oak", 2, number=70, by="t")
        lab.register("Copper foil", number=12, by="t")
        other = SpecimenDatabase.open(lab.root)  # another computer, before either glues
        lab.add(MountedEntry(specimen="RO-70", by="t", foil="CU-12"))
        other.add(MountedEntry(specimen="RO-71", by="t", foil="CU-12"))
        lab.reload()
        assert any("CU-12 is glued to more than one specimen" in p for p in lab.problems)


class TestFindForRun:
    @pytest.fixture
    def shared(self, db: SpecimenDatabase) -> SpecimenDatabase:
        db.register("Red Oak", number=70, by="tester")
        db.register("Douglas Fir", number=70, by="tester")
        db.register("Douglas Fir", number=72, by="tester")
        return db

    def test_by_tested_entry(self, shared: SpecimenDatabase) -> None:
        # The bundle's sample id is wrong; the tested entry wins.
        shared.add(TestedEntry(specimen="DF-72", by="t", run_id="2026-11-13_162336_OX30_DF-72"))
        match = shared.find_for_run("2026-11-13_162336_OX30_DF-72", "OX30_DF-70", "Douglas Fir")
        assert match is not None
        assert (match.specimen.id, match.how, match.warnings) == ("DF-72", "tested_entry", ())

    def test_by_sample_id_with_the_material(self, shared: SpecimenDatabase) -> None:
        match = shared.find_for_run(RUN, "OX25_RO-70", "Red Oak")
        assert match is not None and (match.specimen.id, match.how) == ("RO-70", "sample_id")
        match = shared.find_for_run("run-b", "OX25_DF-70", "douglas fir")
        assert match is not None and match.specimen.id == "DF-70"

    def test_never_by_number_alone(self, shared: SpecimenDatabase) -> None:
        assert shared.find_for_run(RUN, "OX25_DF-70", "Red Oak") is None
        assert shared.find_for_run(RUN, "OX25_RO-70", "Douglas Fir") is None
        assert shared.find_for_run(RUN, "70", "Red Oak") is None
        assert shared.find_for_run(RUN, "OX25_RO-70", None) is None
        assert shared.find_for_run(RUN, "OX25_RO-71", "Red Oak") is None
        assert shared.find_for_run(RUN, "OX25_RO-70", "Balsa") is None

    def test_warns_when_the_specimen_was_tested_in_another_run(
        self, shared: SpecimenDatabase
    ) -> None:
        shared.add(TestedEntry(specimen="RO-70", by="t", run_id="earlier-run"))
        match = shared.find_for_run(RUN, "OX25_RO-70", "Red Oak")
        assert match is not None and "earlier-run" in match.warnings[0]

    def test_one_run_one_specimen(self, shared: SpecimenDatabase) -> None:
        shared.add(TestedEntry(specimen="RO-70", by="t", run_id=RUN))
        with pytest.raises(SpecimenError, match="already linked to RO-70"):
            shared.add(TestedEntry(specimen="DF-70", by="t", run_id=RUN))
