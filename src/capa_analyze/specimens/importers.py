"""One-time import of the legacy specimen files into a specimen database.

Two files are read:

- the research repository's specimen registry, ``<species>/specimens.toml``
  (weighings, foil, test-day masses), with :func:`import_registry`;
- the legacy per-species samples workbook, ``<species>/samples.xlsx``
  (diameter, thickness, older tests), with :func:`import_samples_workbook`.

Import the registry first. The workbook's ``Dry Mass (g)`` is imported only
for specimens that have no bare-wood weighing, which is how production chose
between the two.

Every imported entry carries ``source = {file, sha256, key}``. Importing the
same file again is safe: a key already imported with the same value is
skipped, and a key whose value has changed is reported as a problem and not
written. The source files are only read.
"""

from __future__ import annotations

import hashlib
import io
import math
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Final

import polars as pl
from pydantic import ValidationError

from capa_analyze.core.errors import SpecimenError
from capa_analyze.specimens.database import SpecimenDatabase
from capa_analyze.specimens.entries import (
    EntryBase,
    MeasurementEntry,
    MountedEntry,
    NoteEntry,
    Phase,
    Source,
    TestedEntry,
)
from capa_analyze.specimens.specimen import Specimen, day_of

REGISTRY: Final = "registry"
WORKBOOK: Final = "workbook"

# Resolutions the registry's header states for its two balances, g.
BALANCE_RESOLUTION_G: Final[dict[str, float]] = {"analytical": 0.00001, "high_capacity": 0.01}

# Test-day keys of the registry (the run bundle's [specimen] names) -> item weighed.
_TEST_MASS_ITEMS: Final[dict[str, str]] = {
    "mounted_mass_g": "mounted",
    "insulation_mass_g": "insulation",
    "specimen_holder_mass_g": "specimen_holder",
    "retainer_mass_g": "retainer",
    "assembly_mass_g": "assembly",
    "ash_mass_g": "residue",
}
_SPECIMEN_KEYS: Final = frozenset(
    {
        "number",
        "foil_number",
        "foil_mass_g",
        "dry_mass_g",
        "dry_mass_date",
        "nominal_thickness_mm",
        "nominal_diameter_mm",
        "note",
        "weighings",
        "test",
    }
)
_WEIGHING_KEYS: Final = frozenset({"date", "item", "mass_g", "balance", "note"})
_TEST_KEYS: Final = frozenset({"run_id", "bundle", "note", "before", "after"})
_RUN_DATE = re.compile(r"^(\d{4}-\d{2}-\d{2})_")

# Workbook columns measured on the specimen -> (quantity, item, phase).
WORKBOOK_MEASUREMENTS: Final[dict[str, tuple[str, str, Phase]]] = {
    "Diam. (mm)": ("diameter", "wood", "preparation"),
    "Thickness (mm)": ("thickness", "wood", "preparation"),
    "Oven Dry Mass (g)": ("mass", "wood_oven_dry", "preparation"),
    "MC from Dessicator (%)": ("moisture_content", "wood", "preparation"),
    "MC (%)": ("moisture_content", "wood", "preparation"),
    "Assembly Mass after Epoxy": ("mass", "wood_foil_adhesive", "preparation"),
    "Assembly Mass after Paint": ("mass", "mounted", "preparation"),
    "Insulation Mass": ("mass", "insulation", "before_test"),
    "Sample Cup Mass": ("mass", "specimen_holder", "before_test"),
    "Sample Assembly Mass": ("mass", "assembly", "before_test"),
    "Sample Assembly After Mass": ("mass", "assembly", "after_test"),
    "Sample After Mass": ("mass", "mounted", "after_test"),
    "Insulation After Mass": ("mass", "insulation", "after_test"),
    # The sheet does not say which copper part (foil or retainer ring), so the item keeps its word.
    "Copper After Mass": ("mass", "copper", "after_test"),
    "Sample Cup After Mass": ("mass", "specimen_holder", "after_test"),
    "Diam after (mm)": ("diameter", "residue", "after_test"),
    "Thickness after (mm)": ("thickness", "residue", "after_test"),
}
WORKBOOK_NUMBER: Final = "Sample No."
WORKBOOK_DRY_MASS: Final = "Dry Mass (g)"
WORKBOOK_FOIL: Final = "Foil No."
WORKBOOK_ADHESIVE: Final = "Epoxy"
WORKBOOK_NOTES: Final = "Notes"
# Numbers whose unit the workbook does not state: kept as a note, not as a measurement.
WORKBOOK_UNSTATED: Final = ("Sample Dim", "Sample After Thickness")
# Values the workbook computes from other columns. Derived values are never stored;
# a cell holding words rather than a number is kept as a note.
WORKBOOK_DERIVED: Final = (
    "Volume (m^3)",
    "Density",
    "Epoxy Mass",
    "Char Density",
    "Density after (kg/m^3)",
    "Sample Assembly Mass Loss",
    "Char Yield",
)
_EMPTY_TEXT: Final = frozenset({"", "-", "--", "n/a", "na"})
_DRY_MASS_TOLERANCE_G: Final = 1e-9


@dataclass(frozen=True, slots=True)
class ImportReport:
    """What an import did.

    Attributes:
        written: Source keys of the entries written.
        skipped: Source keys not written: imported before with the same value,
            or a fact the database already holds (a registration, a foil, a
            bare-wood weighing).
        problems: What needs a person's attention, in plain words.
    """

    written: tuple[str, ...] = ()
    skipped: tuple[str, ...] = ()
    problems: tuple[str, ...] = ()


@dataclass
class _Run:
    """One import: the file, its hash, and what has been done so far."""

    db: SpecimenDatabase
    path: Path
    sha256: str
    namespace: str
    by: str
    written: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    index: dict[str, list[EntryBase]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for specimen in self.db.specimens():
            for record in specimen.entries:
                if record.entry.source is not None:
                    self.index.setdefault(record.entry.source.key, []).append(record.entry)

    def key(self, specimen_id: str, *parts: str) -> str:
        return f"{self.namespace}:{specimen_id}/" + "/".join(parts)

    def source(self, key: str) -> Source:
        return Source(file=str(self.path), sha256=self.sha256, key=key)

    def make[E: EntryBase](self, key: str, cls: type[E], **fields: Any) -> E | None:
        try:
            return cls(by=self.by, source=self.source(key), **fields)
        except ValidationError as exc:
            self.problems.append(f"{key}: not imported: {_errors(exc)}.")
            return None

    def seen(self, key: str, candidate: EntryBase) -> bool:
        """True when the key was imported before; records a skip or a changed value."""
        earlier = self.index.get(key)
        if not earlier:
            return False
        new = _payload(candidate)
        if any(_payload(e) == new for e in earlier):
            self.skipped.append(key)
            return True
        old = _payload(earlier[-1])
        changes = "; ".join(
            f"{name} was {old.get(name)!r}, now {new.get(name)!r}"
            for name in sorted(set(old) | set(new))
            if old.get(name) != new.get(name)
        )
        self.problems.append(
            f"{key}: the file has changed since it was imported ({changes}). Nothing was "
            f"written. If the file is right, supersede entry {earlier[-1].id} with a corrected "
            "entry."
        )
        return True

    def put[E: EntryBase](self, key: str, cls: type[E], **fields: Any) -> E | None:
        """Write an entry unless its key was imported before."""
        candidate = self.make(key, cls, **fields)
        if candidate is None or self.seen(key, candidate):
            return None
        return self.write(key, candidate)

    def write[E: EntryBase](self, key: str, candidate: E) -> E | None:
        try:
            stored = self.db.add(candidate)
        except SpecimenError as exc:
            self.problems.append(f"{key}: not imported: {exc}")
            return None
        self.index[key] = [stored]
        self.written.append(key)
        return stored

    def register(self, material: str, number: int, **fields: Any) -> Specimen | None:
        """The specimen, registering it from this file when the database lacks it."""
        specimen_id = f"{self.db.prefix(material)}-{number}"
        key = self.key(specimen_id, "registered")
        try:
            existing = self.db.get(specimen_id)
        except KeyError:
            existing = None
        if existing is not None:
            self.skipped.append(key)
            return existing
        try:
            specimen = self.db.register(
                material, number=number, by=self.by, source=self.source(key), **fields
            )
        except SpecimenError as exc:
            self.problems.append(f"{key}: not imported: {exc}")
            return None
        self.index[key] = [specimen.registration]
        self.written.append(key)
        return specimen

    def report(self) -> ImportReport:
        return ImportReport(tuple(self.written), tuple(self.skipped), tuple(self.problems))


def _payload(entry: EntryBase) -> dict[str, Any]:
    # What an import compares: everything but who wrote it, when, and from which copy.
    return entry.model_dump(
        mode="json", exclude={"schema_version", "id", "recorded_utc", "by", "source"}
    )


def _errors(exc: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(p) for p in e['loc'])}: {str(e['msg']).removeprefix('Value error, ')}"
        for e in exc.errors()
    )


def _read(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise SpecimenError(f"{path} cannot be read ({exc}). Check the path.") from exc


# The registry -----------------------------------------------------------------------


def import_registry(db: SpecimenDatabase, path: Path | str, by: str) -> ImportReport:
    """Import a research-repository specimen registry (``specimens.toml``).

    Each specimen becomes a ``registered`` entry; each weighing a mass
    measurement (item, balance as instrument, date, note); ``foil_number`` a
    ``mounted`` entry; ``foil_mass_g`` a mass of item ``foil``; a specimen's
    ``note`` a note; and ``[test]`` a ``tested`` entry with before- and
    after-test masses per item. ``initial_mass_g`` is not imported: it is the
    dry mass as typed at the rig, rounded, and would become the lowest
    weighing. ``dry_mass_g`` is not stored; instead each specimen's derived
    dry mass is checked against it, and a difference is reported as a problem.

    Args:
        db: The database to import into.
        path: The registry file.
        by: Who imports it.

    Raises:
        SpecimenError: The file cannot be read, is not a registry, or names a
            material the database does not list.
    """
    path = Path(path).resolve()
    raw = _read(path)
    try:
        doc = tomllib.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise SpecimenError(f"{path} is not a TOML file ({exc}). Check the path.") from exc
    if doc.get("schema_version") != 1:
        raise SpecimenError(
            f"{path} is not a specimen registry of a known version (schema_version "
            f"{doc.get('schema_version')!r}; 1 is read). Check the path."
        )
    specimens = doc.get("specimens")
    material = doc.get("material")
    if not isinstance(material, str) or not isinstance(specimens, dict):
        raise SpecimenError(
            f"{path} has no material or no [specimens] table, so it is not a specimen registry."
        )
    material = db.material_name(material)
    run = _Run(db, path, hashlib.sha256(raw).hexdigest(), REGISTRY, by)
    extra = sorted(set(doc) - {"schema_version", "material", "specimens"})
    if extra:
        run.problems.append(f"{path.name}: not imported: {', '.join(extra)} (not understood).")
    for specimen_id, spec in specimens.items():
        if isinstance(spec, dict):
            _registry_specimen(run, material, specimen_id, spec)
        else:
            run.problems.append(f"{specimen_id}: not imported: it is not a table.")
    for specimen_id, spec in specimens.items():
        if isinstance(spec, dict) and "dry_mass_g" in spec:
            _check_dry_mass(run, specimen_id, spec)
    return run.report()


def _registry_specimen(run: _Run, material: str, specimen_id: str, spec: dict[str, Any]) -> None:
    number = spec.get("number")
    expected = f"{run.db.prefix(material)}-{number}"
    if not isinstance(number, int) or expected != specimen_id:
        run.problems.append(
            f"{specimen_id}: not imported: its number {number!r} does not match its id for "
            f"{material}. Correct the registry."
        )
        return
    extra = sorted(set(spec) - _SPECIMEN_KEYS)
    if extra:
        run.problems.append(f"{specimen_id}: not imported: {', '.join(extra)} (not understood).")
    fields = {k: spec[k] for k in ("nominal_thickness_mm", "nominal_diameter_mm") if k in spec}
    specimen = run.register(material, number, **fields)
    if specimen is None:
        return

    seen: dict[tuple[str, str], int] = {}
    for weighing in spec.get("weighings", ()):
        _registry_weighing(run, specimen_id, weighing, seen)

    if "foil_number" in spec:
        key = run.key(specimen_id, "foil_number")
        mounted = run.make(key, MountedEntry, specimen=specimen_id, foil_number=spec["foil_number"])
        if (
            mounted is not None
            and not run.seen(key, mounted)
            and not _foil_known(run, key, run.db.get(specimen_id), mounted.foil_number)
        ):
            run.write(key, mounted)
    if "foil_mass_g" in spec:
        run.put(
            run.key(specimen_id, "foil_mass_g"),
            MeasurementEntry,
            specimen=specimen_id,
            quantity="mass",
            item="foil",
            readings=(spec["foil_mass_g"],),
            phase="preparation",
        )
    if "note" in spec:
        run.put(run.key(specimen_id, "note"), NoteEntry, specimen=specimen_id, text=spec["note"])

    tests = spec.get("test")
    if isinstance(tests, dict):
        _registry_test(run, specimen_id, "test", tests)
    elif isinstance(tests, list):
        for i, test in enumerate(tests, start=1):
            _registry_test(run, specimen_id, f"test/{i}", test)


def _registry_weighing(
    run: _Run, specimen_id: str, weighing: Any, seen: dict[tuple[str, str], int]
) -> None:
    if not isinstance(weighing, dict):
        run.problems.append(f"{specimen_id}: a weighing is not a table and is not imported.")
        return
    when = weighing.get("date")
    item = weighing.get("item")
    day = when.isoformat() if isinstance(when, date) else str(when)
    n = seen[(day, str(item))] = seen.get((day, str(item)), 0) + 1
    key = run.key(specimen_id, "weighing", day, str(item)) + (f"#{n}" if n > 1 else "")
    extra = sorted(set(weighing) - _WEIGHING_KEYS)
    if extra:
        run.problems.append(f"{key}: not imported: {', '.join(extra)} (not understood).")
    balance = weighing.get("balance")
    run.put(
        key,
        MeasurementEntry,
        specimen=specimen_id,
        at=when,
        quantity="mass",
        item=item,
        readings=(weighing.get("mass_g"),),
        instrument=balance,
        resolution=BALANCE_RESOLUTION_G.get(str(balance)),
        phase="preparation",
        note=weighing.get("note"),
    )


def _registry_test(run: _Run, specimen_id: str, name: str, test: Any) -> None:
    if not isinstance(test, dict):
        run.problems.append(f"{specimen_id}: {name} is not a table and is not imported.")
        return
    key = run.key(specimen_id, name)
    extra = sorted(set(test) - _TEST_KEYS)
    if extra:
        run.problems.append(f"{key}: not imported: {', '.join(extra)} (not understood).")
    run_id = test.get("run_id")
    m = _RUN_DATE.match(run_id) if isinstance(run_id, str) else None
    at = date.fromisoformat(m[1]) if m else None
    run.put(
        key,
        TestedEntry,
        specimen=specimen_id,
        at=at,
        run_id=run_id,
        bundle=test.get("bundle"),
        note=test.get("note"),
    )
    for phase, table in (("before_test", test.get("before")), ("after_test", test.get("after"))):
        if table is None:
            continue
        if not isinstance(table, dict):
            run.problems.append(f"{key}: {phase} is not a table and is not imported.")
            continue
        side = "before" if phase == "before_test" else "after"
        for field_name, value in table.items():
            entry_key = run.key(specimen_id, name, side, field_name)
            if field_name == "initial_mass_g":
                continue  # the rig's rounded copy of the dry mass, not a weighing
            if field_name in _TEST_MASS_ITEMS:
                quantity, item = "mass", _TEST_MASS_ITEMS[field_name]
            elif field_name == "ash_thickness_mm":
                quantity, item = "thickness", "residue"
            else:
                run.problems.append(f"{entry_key}: not imported (not understood).")
                continue
            run.put(
                entry_key,
                MeasurementEntry,
                specimen=specimen_id,
                at=at,
                quantity=quantity,
                item=item,
                readings=(value,),
                phase=phase,
                run_id=run_id,
            )


def _check_dry_mass(run: _Run, specimen_id: str, spec: dict[str, Any]) -> None:
    expected = spec["dry_mass_g"]
    try:
        specimen = run.db.get(specimen_id)
    except KeyError:
        return  # already reported: the specimen was not imported
    derived = specimen.dry_mass()
    if derived is None:
        run.problems.append(
            f"{specimen_id}: the registry gives dry_mass_g = {expected!r} g but the database has "
            "no bare-wood weighing for it. Check the weighings."
        )
        return
    if not _is_number(expected) or derived.value != float(expected):
        run.problems.append(
            f"{specimen_id}: the dry mass from the weighings is {derived.value!r} g, but the "
            f"registry gives dry_mass_g = {expected!r} g. Check the weighings, and supersede "
            "any that are wrong."
        )
        return
    when = spec.get("dry_mass_date")
    used = specimen.record(derived.entries[0]).entry
    if isinstance(when, date) and day_of(used.at) != when:
        run.problems.append(
            f"{specimen_id}: the lowest weighing is dated {day_of(used.at)}, but the registry "
            f"gives dry_mass_date = {when}. Check the weighings."
        )


def _foil_known(run: _Run, key: str, specimen: Specimen, foil_number: int | None) -> bool:
    """True when the specimen already has a mounted entry; reports a different foil."""
    mounted = [r.entry for r in specimen.active() if isinstance(r.entry, MountedEntry)]
    if not mounted:
        return False
    numbers = {m.foil_number for m in mounted}
    if foil_number in numbers:
        run.skipped.append(key)
    else:
        known = ", ".join(str(n) for n in sorted(n for n in numbers if n is not None)) or "none"
        run.problems.append(
            f"{key}: the file gives foil {foil_number}, but {specimen.id} is already mounted "
            f"(foil {known}). Nothing was written; check which is right."
        )
    return True


def _is_number(value: Any) -> bool:
    # A bool is an int to Python but never a reading.
    return isinstance(value, int | float) and not isinstance(value, bool)


# The samples workbook ---------------------------------------------------------------


def import_samples_workbook(
    db: SpecimenDatabase, path: Path | str, material: str, by: str
) -> ImportReport:
    """Import a legacy per-species samples workbook (``samples.xlsx``).

    The first sheet is read; a row with no ``Sample No.`` (the summary rows)
    is skipped. A specimen not yet in the database is registered. Values are
    imported exactly as read; the column mapping is in the reference page on
    the specimen database.

    Args:
        db: The database to import into.
        path: The workbook.
        material: The material of every specimen in it, such as ``Red Oak``.
        by: Who imports it.

    Raises:
        SpecimenError: The ``excel`` extra is not installed, the file cannot
            be read as a samples workbook, or the material is not listed.
    """
    if find_spec("fastexcel") is None:
        raise SpecimenError(
            'Reading .xlsx workbooks needs the "excel" extra. Install it with: '
            'uv pip install "capa-analyze[excel]"'
        )
    material = db.material_name(material)
    path = Path(path).resolve()
    raw = _read(path)
    try:
        frame = pl.read_excel(io.BytesIO(raw), infer_schema_length=None)
    except Exception as exc:  # the Excel reader raises its own error types
        raise SpecimenError(
            f"{path} cannot be read as a workbook ({exc}). Check the file."
        ) from exc
    if WORKBOOK_NUMBER not in frame.columns:
        raise SpecimenError(
            f"{path} has no {WORKBOOK_NUMBER!r} column in its first sheet, so it is not a "
            "samples workbook. Check the file."
        )
    run = _Run(db, path, hashlib.sha256(raw).hexdigest(), WORKBOOK, by)
    known = {
        WORKBOOK_NUMBER,
        WORKBOOK_DRY_MASS,
        WORKBOOK_FOIL,
        WORKBOOK_ADHESIVE,
        WORKBOOK_NOTES,
        *WORKBOOK_MEASUREMENTS,
        *WORKBOOK_UNSTATED,
        *WORKBOOK_DERIVED,
    }
    for column in frame.columns:
        if column not in known:
            run.problems.append(
                f"{path.name}: column {column!r} is not imported: what it holds is not known. "
                "Ask for it to be added to the importer if it matters."
            )
    for row in frame.iter_rows(named=True):
        cell = row.get(WORKBOOK_NUMBER)
        if cell is None:
            continue
        number = _integer(cell)
        if number is None:
            run.problems.append(
                f"{path.name}: a row with {WORKBOOK_NUMBER} {cell!r} is not imported: it is not "
                "a specimen number."
            )
            continue
        _workbook_row(run, material, number, row)
    return run.report()


def _workbook_row(run: _Run, material: str, number: int, row: Mapping[str, Any]) -> None:
    specimen = run.register(material, number)
    if specimen is None:
        return
    sid = specimen.id
    notes: list[tuple[str, str]] = []

    def value(column: str) -> float | None:
        v = _cell(row.get(column))
        if isinstance(v, str):
            notes.append((column, v))
            return None
        return v

    for column, (quantity, item, phase) in WORKBOOK_MEASUREMENTS.items():
        reading = value(column)
        if reading is not None:
            run.put(
                run.key(sid, column),
                MeasurementEntry,
                specimen=sid,
                quantity=quantity,
                item=item,
                readings=(reading,),
                phase=phase,
            )

    dry = value(WORKBOOK_DRY_MASS)
    if dry is not None:
        _workbook_dry_mass(run, sid, dry)

    foil = value(WORKBOOK_FOIL)
    adhesive = _cell(row.get(WORKBOOK_ADHESIVE))
    if foil is not None or adhesive is not None:
        foil_number = _integer(foil) if foil is not None else None
        if foil is not None and foil_number is None:
            run.problems.append(f"{run.key(sid, WORKBOOK_FOIL)}: {foil!r} is not a foil number.")
        key = run.key(sid, "mounted")
        mounted = run.make(
            key,
            MountedEntry,
            specimen=sid,
            foil_number=foil_number,
            adhesive=str(adhesive) if adhesive is not None else None,
        )
        if (
            mounted is not None
            and not run.seen(key, mounted)
            and not _foil_known(run, key, run.db.get(sid), foil_number)
        ):
            run.write(key, mounted)

    after = any(
        _cell(row.get(c)) is not None
        for c, (_, _, phase) in WORKBOOK_MEASUREMENTS.items()
        if phase == "after_test"
    )
    if after:
        key = run.key(sid, "tested")
        tested = any(isinstance(r.entry, TestedEntry) for r in run.db.get(sid).active())
        if tested and key not in run.index:
            run.skipped.append(key)
        else:
            run.put(
                key,
                TestedEntry,
                specimen=sid,
                note="Tested: the workbook has after-test values for it. It does not name the run.",
            )

    for column in WORKBOOK_UNSTATED:
        v = _cell(row.get(column))
        if v is not None:
            notes.append((column, f"{v!r} (the workbook does not state the unit)"))
    for column in WORKBOOK_DERIVED:
        v = _cell(row.get(column))
        if isinstance(v, str):
            notes.append((column, v))
    for column, text in notes:
        run.put(run.key(sid, column), NoteEntry, specimen=sid, text=f"Workbook, {column}: {text}")
    remark = _cell(row.get(WORKBOOK_NOTES))
    if remark is not None:
        run.put(run.key(sid, WORKBOOK_NOTES), NoteEntry, specimen=sid, text=str(remark))


def _workbook_dry_mass(run: _Run, sid: str, dry: float) -> None:
    key = run.key(sid, WORKBOOK_DRY_MASS)
    fields: dict[str, Any] = {
        "specimen": sid,
        "quantity": "mass",
        "item": "wood",
        "readings": (dry,),
        "phase": "preparation",
    }
    candidate = run.make(key, MeasurementEntry, **fields)
    if candidate is None or run.seen(key, candidate):
        return
    specimen = run.db.get(sid)
    if not specimen.measurements("mass", "wood"):
        run.write(key, candidate)
        return
    run.skipped.append(key)
    derived = specimen.dry_mass()
    if derived is not None and abs(derived.value - dry) > _DRY_MASS_TOLERANCE_G:
        run.problems.append(
            f"{key}: the workbook gives {dry!r} g, but the dry mass from {sid}'s weighings is "
            f"{derived.value!r} g. The weighings are used; check which is right."
        )


def _cell(value: Any) -> float | str | None:
    """A cell as a number, as text that is not a number, or None when empty."""
    if value is None:
        return None
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int | float):
        return None if isinstance(value, float) and math.isnan(value) else float(value)
    if isinstance(value, datetime | date):
        return value.isoformat()
    text = str(value).strip()
    if text.casefold() in _EMPTY_TEXT:
        return None
    try:
        number = float(text)
    except ValueError:
        return text
    return number if math.isfinite(number) else text


def _integer(value: Any) -> int | None:
    v = _cell(value)
    if isinstance(v, float) and v.is_integer() and v >= 0:
        return int(v)
    return None
