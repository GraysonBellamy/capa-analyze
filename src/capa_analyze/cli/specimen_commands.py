"""``specimens``: the lab's specimen database from the command line."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Annotated, Any

import typer

from capa_analyze.app.processing import DEFAULT_DATABASE
from capa_analyze.app.settings import Settings, user_name
from capa_analyze.cli import common
from capa_analyze.core.errors import CapaAnalyzeError, SpecimenError
from capa_analyze.export.specimens_excel import export_specimens
from capa_analyze.specimens import Specimen, SpecimenDatabase
from capa_analyze.specimens.database import NEW_DATABASE_DEFAULTS, NEW_DATABASE_MATERIALS
from capa_analyze.specimens.entries import (
    QUANTITY_UNITS,
    MeasurementEntry,
    balance_resolution,
    inches_to_mm,
    instrument_name,
    is_inches,
)
from capa_analyze.specimens.importers import import_registry, import_samples_workbook

specimens_app = typer.Typer(
    rich_markup_mode="markdown",
    help="The lab's specimen database: weighings, dimensions, conditioning, tests.",
    no_args_is_help=True,
)

PHASES = ("preparation", "before_test", "after_test")
"""When a measurement can be said to have been made."""

DbOpt = Annotated[
    Path | None,
    typer.Option("--db", help="The specimen database folder (default: your default database)."),
]
JsonOpt = Annotated[
    bool, typer.Option("--json", help="Print the result as JSON for scripts.", metavar="")
]


_fail = common.fail


def _db(path: Path | None) -> SpecimenDatabase:
    if path is not None:
        return SpecimenDatabase.open(path)
    chosen = Settings().specimen_database()
    if chosen is None:
        raise CapaAnalyzeError(
            "No specimen database given. Use --db, or set a default with "
            '"capa-analyze specimens use FOLDER".'
        )
    try:
        return SpecimenDatabase.open(chosen)
    except SpecimenError as exc:
        raise SpecimenError(f"{DEFAULT_DATABASE} cannot be used. {exc}") from exc


def _materials(values: list[str]) -> dict[str, str]:
    """``"Red Oak=RO"`` options as a material-to-prefix map."""
    out = {}
    for value in values:
        material, sep, prefix = value.partition("=")
        if not sep or not material.strip() or not prefix.strip():
            raise CapaAnalyzeError(
                f'--material {value!r} needs a name and a prefix, such as "Red Oak=RO".'
            )
        out[material.strip()] = prefix.strip()
    return out


def _make_default(root: Path) -> None:
    """Make ``root`` the user's default database and say so, with the one it replaces."""
    settings = Settings()
    before = settings.specimen_database()
    settings.set_specimen_database(root)
    now = settings.specimen_database()
    was = "" if before is None or before == now else f" (it was {before})"
    typer.echo(f"{now} is now your default specimen database{was}.")


@specimens_app.command("init")
def init(
    folder: Annotated[Path, typer.Argument(help="A new, empty folder (a shared drive is fine).")],
    name: Annotated[str, typer.Option("--name", help="A name for the database.")] = "lab",
    materials: Annotated[
        list[str] | None,
        typer.Option(
            "--material",
            help='A material and the prefix of its specimen ids, such as "Red Oak=RO". Repeat '
            "for more. Default: Red Oak=RO, Douglas Fir=DF and Copper foil=CU (foils, "
            "12.7 µm thick, 83.69 mm across).",
        ),
    ] = None,
    use: Annotated[
        bool,
        typer.Option(
            "--use/--no-use",
            help="Make it your default (it is, unless --no-use is given).",
            metavar="",
        ),
    ] = True,
) -> None:
    """Create a specimen database, by default for red oak (RO), Douglas fir (DF) and copper foil (CU).

    It becomes your default database unless --no-use is given. To work with the
    lab's shared database instead, use "capa-analyze specimens use FOLDER".

    Example:

        capa-analyze specimens init S:/lab/capa-specimens
    """
    try:
        if materials:
            db = SpecimenDatabase.create(folder, name, materials=_materials(materials))
        else:
            db = SpecimenDatabase.create(
                folder, name, materials=NEW_DATABASE_MATERIALS, defaults=NEW_DATABASE_DEFAULTS
            )
    except (CapaAnalyzeError, OSError) as exc:
        raise _fail(exc) from exc
    typer.echo(f"Created the specimen database {db.root}")
    if use:
        _make_default(db.root)


@specimens_app.command("use")
def use(folder: Annotated[Path, typer.Argument(help="A specimen database folder.")]) -> None:
    """Make a specimen database your default.

    Example:

        capa-analyze specimens use S:/lab/capa-specimens
    """
    try:
        db = SpecimenDatabase.open(folder)
    except (CapaAnalyzeError, OSError) as exc:
        raise _fail(exc) from exc
    _make_default(db.root)


@specimens_app.command("import")
def import_(
    file: Annotated[Path, typer.Argument(help="specimens.toml or a samples .xlsx workbook.")],
    db: DbOpt = None,
    material: Annotated[
        str | None,
        typer.Option("--material", help='Material of a workbook, such as "Red Oak".'),
    ] = None,
    as_json: JsonOpt = False,
) -> None:
    """Import a specimen registry (.toml) or samples workbook (.xlsx, needs the excel extra).

    Importing again writes nothing new; changed values are reported, not added.

    Example:

        capa-analyze specimens import samples.xlsx --material "Red Oak"
    """
    try:
        database = _db(db)
        if file.suffix.lower() == ".toml":
            report = import_registry(database, file, by=user_name())
        else:
            if material is None:
                raise CapaAnalyzeError('A workbook needs --material, such as --material "Red Oak".')
            report = import_samples_workbook(database, file, material, by=user_name())
    except (CapaAnalyzeError, OSError) as exc:
        raise _fail(exc) from exc
    out = {
        "written": len(report.written),
        "skipped": len(report.skipped),
        "problems": list(report.problems),
    }
    if as_json:
        typer.echo(json.dumps(out, indent=2))
        return
    typer.echo(f"{out['written']} entries written, {out['skipped']} already there.")
    for problem in report.problems:
        typer.echo(f"  check: {problem}")


def _glued(db: SpecimenDatabase, s: Specimen) -> str | None:
    """For a specimen, the foil it is glued to; for a foil, the specimen glued to it."""
    if s.is_foil:
        partner = db.glued_to(s.id)
        return None if partner is None else partner.id
    mounting = s.mounting()
    return None if mounting is None else mounting.foil_label


def _row(db: SpecimenDatabase, s: Specimen) -> dict[str, Any]:
    dry = s.dry_mass()
    dia = s.diameter()
    foil = s.foil_mass()
    return {
        "id": s.id,
        "material": s.material,
        "form": s.registration.form,
        "status": s.status,
        "tags": list(s.tags),
        "dry_mass_g": None if dry is None else dry.value,
        "foil_mass_g": None if foil is None else foil.value,
        "diameter_mm": None if dia is None else dia.value,
        "glued_to": _glued(db, s),
        "runs": list(s.run_ids()),
    }


def _oxidation(entry: Any) -> str:
    """An oxidation step in words: ``400 °C for 2 h in air``."""
    parts = []
    if entry["temperature_c"] is not None:
        parts.append(f"{entry['temperature_c']:g} °C")
    if entry["duration_h"] is not None:
        parts.append(f"for {entry['duration_h']:g} h")
    if entry["atmosphere"]:
        parts.append(f"in {entry['atmosphere']}")
    if entry["furnace"]:
        parts.append(f"({entry['furnace']})")
    return " ".join(parts)


@specimens_app.command("list")
def list_(
    db: DbOpt = None,
    material: Annotated[str | None, typer.Option("--material", help="Only this material.")] = None,
    as_json: JsonOpt = False,
) -> None:
    """List specimens and foils with their status, mass, diameter and what they are glued to.

    The mass is a specimen's dry mass and a foil's latest mass before gluing.

    Example:

        capa-analyze specimens list --material "Red Oak"
    """
    try:
        database = _db(db)
        rows = [
            _row(database, s)
            for s in database.specimens()
            if material is None or s.material.lower() == material.lower()
        ]
    except (CapaAnalyzeError, OSError) as exc:
        raise _fail(exc) from exc
    if as_json:
        typer.echo(json.dumps(rows, indent=2))
        return
    if rows:
        typer.echo(
            f"{'Specimen':<8} {'Status':<12} {'Mass':>12} {'Diameter':>12}  {'Glued to':<9} Runs"
        )
    for r in rows:
        mass = r["foil_mass_g"] if r["form"] == "foil" else r["dry_mass_g"]
        shown = "—" if mass is None else f"{mass:.5f} g"
        dia = "—" if r["diameter_mm"] is None else f"{r['diameter_mm']:.4f} mm"
        glued = r["glued_to"] or "—"
        typer.echo(
            f"{r['id']:<8} {r['status']:<12} {shown:>12} {dia:>12}  {glued:<9} "
            f"{', '.join(r['runs'])}"
        )
    which = f" of {material}" if material else ""
    typer.echo(f"{common.count(len(rows), 'specimen')}{which} in {database.root}.")
    for problem in database.problems:
        typer.echo(f"check: {problem}", err=True)


@specimens_app.command("show")
def show(
    specimen: Annotated[str, typer.Argument(help="Specimen id, such as RO-70.")],
    db: DbOpt = None,
    as_json: JsonOpt = False,
) -> None:
    """Show one specimen's history and derived values.

    Example:

        capa-analyze specimens show RO-70
    """
    try:
        database = _db(db)
        s = database.get(specimen)
    except KeyError as exc:
        raise _fail(
            CapaAnalyzeError(
                f"There is no specimen {specimen} in the database at {database.root}. "
                '"capa-analyze specimens list" lists them.'
            )
        ) from exc
    except (CapaAnalyzeError, OSError) as exc:
        raise _fail(exc) from exc
    history = [
        {
            "id": r.id,
            "active": r.active,
            **r.entry.model_dump(mode="json", exclude={"schema_version"}),
        }
        for r in s.entries
    ]
    if as_json:
        typer.echo(json.dumps({**_row(database, s), "entries": history}, indent=2, default=str))
        return
    row = _row(database, s)
    typer.echo(f"{s.id}  {s.material}  {s.status}  tags: {', '.join(s.tags) or '—'}")
    values = (
        (("Mass", s.foil_mass()), ("Diameter", s.diameter()), ("Thickness", s.thickness()))
        if s.is_foil
        else (("Dry mass", s.dry_mass()), ("Diameter", s.diameter()))
    )
    for label, derived in values:
        if derived is not None:
            typer.echo(f"{label:<10} {derived.value} {derived.unit}  ({derived.rule})")
    typer.echo(f"{'Glued to':<10} {row['glued_to'] or '—'}")
    foil = None if s.is_foil else database.foil_of(s.id)
    if foil is not None:
        mass = foil.foil_mass()
        shown = "not weighed" if mass is None else f"{mass.value} g  ({mass.rule})"
        typer.echo(f"{'Foil mass':<10} {shown}")
    typer.echo(f"{'Runs':<10} {', '.join(row['runs']) or '—'}")
    for h in history:
        mark = " " if h["active"] else "x"
        what = h["kind"]
        if what == "measurement":
            readings = ", ".join(str(r) for r in h["readings"])
            what = f"{h['quantity']} of {h['item']}: {readings} {h['unit']}"
            if h["instrument"]:
                what += f", {instrument_name(h['instrument'])}"
        elif what == "oxidized":
            what = f"oxidized: {_oxidation(h)}"
        elif what == "mounted":
            number = h["foil_number"]
            foil_label = h["foil"] or (None if number is None else f"foil {number}")
            what = "mounted" if foil_label is None else f"mounted on {foil_label}"
        typer.echo(f" {mark} {h.get('at') or '—'!s:<26} {what}  {h.get('note') or ''}")


@specimens_app.command("log")
def log(
    specimen: Annotated[str, typer.Argument(help="Specimen id, such as RO-70.")],
    quantity: Annotated[str, typer.Argument(help="mass, diameter, thickness or moisture_content.")],
    readings: Annotated[list[float], typer.Argument(help="One or more readings.")],
    item: Annotated[
        str | None,
        typer.Option("--item", help="What was measured. Default: wood, or foil for a foil."),
    ] = None,
    instrument: Annotated[
        str | None,
        typer.Option(
            "--instrument",
            help="Balance or caliper used: analytical (semi-micro balance, 0.01 mg), "
            "high_capacity (precision balance, 10 mg), caliper or micrometer.",
        ),
    ] = None,
    unit: Annotated[
        str | None,
        typer.Option(
            "--unit",
            help="Unit of the readings: needed for a quantity other than mass (g), diameter "
            "and thickness (mm) and moisture_content (%). Lengths read in inches (in) are "
            "stored in mm.",
        ),
    ] = None,
    phase: Annotated[
        str | None,
        typer.Option(
            "--phase",
            help=f"When it was measured: {', '.join(PHASES)}.",
            callback=common.one_of(PHASES),
        ),
    ] = None,
    on: Annotated[
        str | None, typer.Option("--on", help="Date measured, YYYY-MM-DD (default: today).")
    ] = None,
    note: Annotated[str | None, typer.Option("--note", help="A note.")] = None,
    db: DbOpt = None,
) -> None:
    """Log a measurement (one entry; repeats as several readings).

    Example:

        capa-analyze specimens log RO-70 mass 17.4769 17.4771 --phase before_test
    """
    try:
        if quantity not in QUANTITY_UNITS and not unit:
            raise CapaAnalyzeError(
                f"{quantity!r} is not one of {', '.join(QUANTITY_UNITS)}. For another quantity, "
                "give its unit with --unit."
            )
        database = _db(db)
        if item is None:
            try:
                item = database.get(specimen).item
            except KeyError:
                item = "wood"  # adding the entry says the specimen is not registered
        values = tuple(readings)
        converted = is_inches(unit or "") and QUANTITY_UNITS.get(quantity, "mm") == "mm"
        if converted:
            values, unit = inches_to_mm(values), "mm"
        entry = MeasurementEntry.model_validate(
            {
                "specimen": specimen,
                "quantity": quantity,
                "item": item,
                "readings": values,
                "instrument": instrument,
                "resolution": balance_resolution(
                    instrument, unit or QUANTITY_UNITS.get(quantity, "")
                ),
                "unit": unit or "",
                "phase": phase,
                "at": common.read_date(on) if on else date.today(),
                "note": note,
                "by": user_name(),
            }
        )
        written = database.add(entry)
    except (CapaAnalyzeError, OSError, ValueError) as exc:
        raise _fail(exc) from exc
    typer.echo(f"Logged {quantity} of {item} for {specimen} ({written.id})")
    if converted:
        typer.echo(f"Read in inches; saved as {', '.join(f'{v:g}' for v in values)} mm.")


@specimens_app.command("export")
def export(
    file: Annotated[Path, typer.Argument(help="The workbook to write (.xlsx).")],
    db: DbOpt = None,
) -> None:
    """Write the whole database to an Excel workbook (a view; the database stays the record).

    Example:

        capa-analyze specimens export specimens.xlsx
    """
    try:
        if file.suffix.lower() != ".xlsx":
            raise CapaAnalyzeError(
                f"The specimen export is an Excel workbook; give a file name ending in .xlsx, "
                f"such as {file.with_suffix('.xlsx').name}."
            )
        written = export_specimens(_db(db), file)
    except (CapaAnalyzeError, OSError) as exc:
        raise _fail(exc) from exc
    typer.echo(f"Wrote {written[0]}")
