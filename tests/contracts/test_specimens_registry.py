"""The real specimen registries and samples workbooks, imported into a new database.

Needs ``CAPA_ANALYZE_DATA`` pointing at the research data folder that holds
``<species>/specimens.toml`` and ``<species>/samples.xlsx``. The files are only
read; the database is written under the test's temporary folder.
"""

from __future__ import annotations

import hashlib
import os
import tomllib
from pathlib import Path

import pytest

from capa_analyze.specimens import SpecimenDatabase
from capa_analyze.specimens.importers import import_registry, import_samples_workbook

SPECIES = {"red_oak": "Red Oak", "douglas_fir": "Douglas Fir"}
MATERIALS = {"Red Oak": "RO", "Douglas Fir": "DF"}

# Diameters production read from the workbook for these runs, mm.
DIAMETERS = {
    "RO-70": 69.09646666666666,
    "RO-72": 68.961,
    "RO-64": 69.02026666666666,
    "RO-66": 69.25733333333332,
    "RO-65": 69.3166,
    "DF-72": 69.52826666666667,
    "DF-68": 69.74839999999999,
    "DF-75": 69.4944,
}
DRY_MASSES = {"RO-70": 17.47692, "DF-72": 13.23093, "DF-68": 14.04754, "DF-75": 12.23947}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def sources() -> dict[str, tuple[Path, Path]]:
    value = os.environ.get("CAPA_ANALYZE_DATA")
    if not value:
        pytest.skip("CAPA_ANALYZE_DATA is not set")
    data = Path(value)
    out = {}
    for species in SPECIES:
        registry = data / species / "specimens.toml"
        workbook = data / species / "samples.xlsx"
        if not (registry.is_file() and workbook.is_file()):
            pytest.skip(f"{species}/specimens.toml or samples.xlsx is not under {data}")
        out[species] = (registry, workbook)
    return out


@pytest.fixture(scope="module")
def imported(
    sources: dict[str, tuple[Path, Path]], tmp_path_factory: pytest.TempPathFactory
) -> SpecimenDatabase:
    before = {p: _sha256(p) for pair in sources.values() for p in pair}
    db = SpecimenDatabase.create(tmp_path_factory.mktemp("specimens") / "db", "Lab", MATERIALS)
    for registry, _ in sources.values():
        report = import_registry(db, registry, by="contract test")
        assert report.problems == ()
        assert report.written
    for species, (_, workbook) in sources.items():
        report = import_samples_workbook(db, workbook, SPECIES[species], by="contract test")
        assert report.problems == ()
    assert {p: _sha256(p) for p in before} == before
    assert db.problems == ()
    return db


def test_every_dry_mass_matches_the_registry(
    sources: dict[str, tuple[Path, Path]], imported: SpecimenDatabase
) -> None:
    checked = 0
    for registry, _ in sources.values():
        doc = tomllib.loads(registry.read_text(encoding="utf-8"))
        for specimen_id, spec in doc["specimens"].items():
            dry = imported.get(specimen_id).dry_mass()
            assert dry is not None, specimen_id
            assert dry.value == spec["dry_mass_g"], specimen_id
            checked += 1
    assert checked > 0


def test_diameters_and_dry_masses_of_the_production_runs(imported: SpecimenDatabase) -> None:
    for specimen_id, expected in DIAMETERS.items():
        diameter = imported.get(specimen_id).diameter()
        assert diameter is not None and diameter.value == expected, specimen_id
        assert diameter.unit == "mm"
    for specimen_id, expected in DRY_MASSES.items():
        dry = imported.get(specimen_id).dry_mass()
        assert dry is not None and dry.value == expected, specimen_id


def test_runs_are_found(imported: SpecimenDatabase) -> None:
    match = imported.find_for_run("2026-11-09_154440_OX25_RO-70", "OX25_RO-70", "Red Oak")
    assert match is not None and (match.specimen.id, match.how) == ("RO-70", "tested_entry")
    masses = match.specimen.test_masses("2026-11-09_154440_OX25_RO-70")
    assert masses["before_test.mounted"].value == 21.15
    assert masses["after_test.assembly"].value == 107.03
    match = imported.find_for_run("2026-11-13_190748_OX30_DF-68", "OX30_DF-68", "Douglas Fir")
    assert match is not None and match.specimen.id == "DF-68"


def test_reimport_writes_nothing(
    sources: dict[str, tuple[Path, Path]], imported: SpecimenDatabase
) -> None:
    db = SpecimenDatabase.open(imported.root)
    for species, (registry, workbook) in sources.items():
        assert import_registry(db, registry, by="again").written == ()
        assert import_samples_workbook(db, workbook, SPECIES[species], by="again").written == ()
