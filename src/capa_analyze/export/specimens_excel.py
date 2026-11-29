"""The specimen database as one Excel workbook, for people who want a sheet view.

Sheets:

- **Specimens**: one row per specimen with its status, derived dry mass,
  diameter and thickness (and which rule gave them), tags and runs.
- **Entries**: every entry of every specimen, oldest first, superseded ones
  marked, with the measurement readings spread into columns.

The workbook is a view: the database stays the record. Needs the ``excel``
extra. A ``.provenance.json`` beside it names the database and the time.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from capa_analyze.core.errors import MissingCapabilityError
from capa_analyze.core.install import extra_remedy
from capa_analyze.export.files import write_sidecar
from capa_analyze.pipeline.provenance import install_facts
from capa_analyze.specimens import SpecimenDatabase
from capa_analyze.specimens.entries import instrument_name

SPECIMEN_HEADER = (
    "Specimen",
    "Material",
    "Number",
    "Status",
    "Tags",
    "Dry mass (g)",
    "Dry mass rule",
    "Diameter (mm)",
    "Thickness (mm)",
    "Runs",
)
ENTRY_HEADER = (
    "Specimen",
    "Entry",
    "Active",
    "When",
    "Kind",
    "Quantity",
    "Item",
    "Readings",
    "Mean",
    "Unit",
    "Instrument",
    "Phase",
    "Run",
    "Details",
    "Note",
    "By",
    "Recorded (UTC)",
    "Source",
    "Supersedes",
    "Reason",
)
_COMMON = {
    "schema_version",
    "id",
    "specimen",
    "kind",
    "at",
    "recorded_utc",
    "by",
    "source",
    "note",
    "supersedes",
    "reason",
}
_MEASUREMENT = {"quantity", "item", "readings", "unit", "instrument", "phase", "run_id"}


def _text(value: Any) -> Any:
    if value is None or isinstance(value, (int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v) for v in value)
    return str(value)


def export_specimens(db: SpecimenDatabase, path: Path) -> list[Path]:
    """Write the database to ``path`` (``.xlsx``) and its provenance file.

    Raises:
        MissingCapabilityError: openpyxl (the ``excel`` extra) is not installed.
    """
    try:
        from openpyxl import Workbook  # noqa: PLC0415 (the excel extra)
    except ImportError as exc:
        raise MissingCapabilityError("Excel export", extra_remedy("excel")) from exc
    db.reload()
    book = Workbook(write_only=True)
    sheet = book.create_sheet("Specimens")
    sheet.append(SPECIMEN_HEADER)
    entries = book.create_sheet("Entries")
    entries.append(ENTRY_HEADER)
    count = 0
    for s in db.specimens():
        dry, dia, thick = s.dry_mass(), s.diameter(), s.thickness()
        sheet.append(
            (
                s.id,
                s.material,
                s.number,
                s.status,
                ", ".join(s.tags),
                None if dry is None else dry.value,
                None if dry is None else dry.rule,
                None if dia is None else dia.value,
                None if thick is None else thick.value,
                ", ".join(s.run_ids()),
            )
        )
        for record in s.entries:
            e = record.entry
            data = e.model_dump(mode="json")
            measurement = e.kind == "measurement"
            readings = data.get("readings") or ()
            details = {k: v for k, v in data.items() if k not in _COMMON and k not in _MEASUREMENT}
            entries.append(
                (
                    s.id,
                    record.id,
                    "yes" if record.active else f"superseded by {record.superseded_by}",
                    _text(data.get("at")),
                    e.kind,
                    data.get("quantity") if measurement else None,
                    data.get("item") if measurement else None,
                    _text(readings) if measurement else None,
                    (sum(readings) / len(readings)) if measurement and readings else None,
                    data.get("unit") if measurement else None,
                    instrument_name(data["instrument"])
                    if measurement and data.get("instrument")
                    else None,
                    data.get("phase") if measurement else None,
                    data.get("run_id"),
                    "; ".join(f"{k}={_text(v)}" for k, v in details.items() if v is not None),
                    data.get("note"),
                    data.get("by"),
                    _text(data.get("recorded_utc")),
                    None if e.source is None else f"{e.source.file} ({e.source.key})",
                    _text(data.get("supersedes")) or None,
                    data.get("reason"),
                )
            )
            count += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    book.save(tmp)
    os.replace(tmp, path)
    sidecar = write_sidecar(
        path,
        {
            "format": "specimens_excel",
            "database": str(db.root),
            "database_name": db.name,
            "exported_utc": datetime.now(UTC).isoformat(),
            "code": install_facts(),
            "note": "A view of the specimen database; the database is the record.",
        },
        count,
    )
    return [path, sidecar]
