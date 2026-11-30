"""The lab-wide specimen database: what happened to each specimen, as it happened.

People log receipt and preparation, conditioning, dimensions and moisture,
mounting, the test and what was found after it. Foils are specimens too: each
is measured and oxidized under its own id, and a specimen's mounting names the
foil it is glued to. Each record is one small,
append-only JSON file, so several lab computers can write to one database on a
shared drive. Derived values (dry mass, diameter) come from rules over the
entries and name the entries they used. The legacy registry and workbook are
read once by :mod:`capa_analyze.specimens.importers`.

Imports ``capa_analyze.core`` only.
"""

from capa_analyze.specimens.database import (
    MARKER,
    DatabaseInfo,
    MaterialDefaults,
    SpecimenDatabase,
    SpecimenMatch,
)
from capa_analyze.specimens.entries import (
    QUANTITY_UNITS,
    ConditioningEntry,
    Entry,
    EntryBase,
    MeasurementEntry,
    MountedEntry,
    NoteEntry,
    OxidizedEntry,
    PhotoEntry,
    RegisteredEntry,
    RetiredEntry,
    Source,
    TagsEntry,
    TestedEntry,
    parse_entry,
)
from capa_analyze.specimens.specimen import Derived, EntryRecord, Specimen, Status

__all__ = [
    "MARKER",
    "QUANTITY_UNITS",
    "ConditioningEntry",
    "DatabaseInfo",
    "Derived",
    "Entry",
    "EntryBase",
    "EntryRecord",
    "MaterialDefaults",
    "MeasurementEntry",
    "MountedEntry",
    "NoteEntry",
    "OxidizedEntry",
    "PhotoEntry",
    "RegisteredEntry",
    "RetiredEntry",
    "Source",
    "Specimen",
    "SpecimenDatabase",
    "SpecimenMatch",
    "Status",
    "TagsEntry",
    "TestedEntry",
    "parse_entry",
]
