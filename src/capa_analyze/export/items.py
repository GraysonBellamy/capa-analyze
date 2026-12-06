"""What can be exported: the data tables, their formats, and the other items, with file names.

An export is three choices:

- **data**: tables (:mod:`capa_analyze.export.tables`). A run has ``results``,
  ``balance``, ``ir_frames`` and ``cavity_bands``; a group has ``average``.
- **formats** of the data: ``excel`` (one workbook, a sheet per table), ``csv``
  and ``parquet`` (a file per table). Every format holds the same columns.
- **also**: items with their own formats. A run has ``plots`` (PDF, PNG),
  ``report`` (HTML, PDF), ``ir_maps`` (PNG, CSV), ``video`` (MP4),
  ``band_table`` (NPZ) and ``tsurr`` (CSV); a group has ``plots`` and ``report``.
"""

from __future__ import annotations

from collections.abc import Sequence

from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.export.tables import Table

FORMATS = ("excel", "csv", "parquet")
"""Formats of the data, in the order they are offered."""

EXTENSIONS = {"excel": "xlsx", "csv": "csv", "parquet": "parquet"}

DATA = {"run": ("results", "balance", "ir_frames", "cavity_bands"), "group": ("average",)}
"""Data tables of a run and of a group, in the order they are offered."""

ALSO = {
    "run": ("plots", "report", "ir_maps", "video", "band_table", "tsurr"),
    "group": ("plots", "report"),
}
"""Other items of a run and of a group, in the order they are offered."""

DEFAULT_DATA = {"run": ("results",), "group": ("average",)}
DEFAULT_FORMATS = ("excel", "csv")

NEEDS_BUNDLE = frozenset({"ir_maps", "video"})
"""Items that read the run's own files, not only its result."""

STEMS = {
    "results": "detailed",
    "balance": "balance",
    "ir_frames": "ir_frames",
    "cavity_bands": "cavity_bands",
}
"""File name of each run table after ``<run_id>_``."""


def data_file(stem: str, table: Table, fmt: str) -> str:
    """The file of one table in one format (CSV or Parquet).

    ``stem`` is the run id, or the group's file stem for the average
    (``averaged.csv``, whatever the group).
    """
    ext = EXTENSIONS[fmt]
    if table.key == "average":
        return f"averaged.{ext}"
    return f"{stem}_{STEMS[table.key]}.{ext}"


def workbook_file(stem: str) -> str:
    """The workbook of a run or a group."""
    return f"{stem}.xlsx"


def check(kind: str, data: Sequence[str], formats: Sequence[str], also: Sequence[str]) -> None:
    """Refuse an export that names something a run or a group does not have.

    Raises:
        CapaAnalyzeError: An unknown name, data without a format, or nothing chosen.
    """
    for what, given, known in (
        ("data", data, DATA[kind]),
        ("format", formats, FORMATS),
        ("item", also, ALSO[kind]),
    ):
        for name in given:
            if name not in known:
                raise CapaAnalyzeError(
                    f"A {kind} has no {what} {name!r}. Choose from: {', '.join(known)}."
                )
    if data and not formats:
        raise CapaAnalyzeError("Choose a format for the data: " + ", ".join(FORMATS) + ".")
    if not data and not also:
        raise CapaAnalyzeError("Choose something to export.")


__all__ = [
    "ALSO",
    "DATA",
    "DEFAULT_DATA",
    "DEFAULT_FORMATS",
    "EXTENSIONS",
    "FORMATS",
    "NEEDS_BUNDLE",
    "STEMS",
    "check",
    "data_file",
    "workbook_file",
]
