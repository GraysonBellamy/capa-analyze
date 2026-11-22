"""The run's workbook: the chosen tables, each on its own sheet, with a summary.

Sheets:

- **Summary**: the run, the revision, the specimen and where its dry mass and
  diameter came from, the exposure window, tare and heater steps, peak mass
  loss rate, total loss, closure and the worst QA finding.
- One sheet per table asked for (**Results**, **Balance**, **IR frames**), with
  the columns of :mod:`capa_analyze.export.tables`, as in the CSV and Parquet files.
- **QA**: every finding of the revision.
- **Columns**: what each column of each table means.

Needs the ``excel`` extra (openpyxl). The workbook is written under a
temporary name and renamed, then a ``.provenance.json`` is written beside it.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import polars as pl

from capa_analyze.core.errors import CapaAnalyzeError, MissingCapabilityError
from capa_analyze.export.files import write_sidecar
from capa_analyze.export.tables import Table
from capa_analyze.pipeline.process import SUMMARY
from capa_analyze.pipeline.revision import Revision

EXCEL_ROWS = 1_048_576
"""Rows in an Excel sheet, the header included."""


def _cell(value: Any) -> Any:
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, (dict, list, tuple)):
        return str(value)
    return value


def _summary_rows(summary: dict[str, Any], revision: Revision) -> list[tuple[Any, ...]]:
    exposure = summary.get("exposure", {})
    fit = summary.get("fit", {})
    rows: list[tuple[Any, ...]] = [
        ("Run", summary.get("run_id"), ""),
        ("Revision", revision.rev_id, ""),
        ("Revision created (UTC)", revision.manifest.get("created_utc"), ""),
        ("Mass fit", fit.get("smoother"), ""),
        ("Specimen", summary.get("specimen_id"), ""),
        ("Dry mass", summary.get("dry_mass_g"), "g"),
        ("Dry mass source", summary.get("dry_mass_source"), ""),
        ("Diameter", summary.get("diameter_mm"), "mm"),
        ("Diameter source", summary.get("diameter_source"), ""),
        ("Exposed area", summary.get("area_m2"), "m2"),
        ("Exposure source", exposure.get("source"), ""),
        ("Exposure window start", exposure.get("start_s"), "s (run time)"),
        ("Exposure window end", exposure.get("end_s"), "s (run time)"),
        ("Exposure time zero", summary.get("exposure_origin_run_s"), "s (run time)"),
        ("Exposure duration", summary.get("exposure_duration_s"), "s"),
        ("Tare", summary.get("tare_g"), "g"),
        ("Tare source", summary.get("tare_source"), ""),
        ("Pre-contact mean (comparison)", summary.get("pre_contact_g"), "g"),
        ("Heater step on (force, not removed)", summary.get("heater_step_on_g"), "g"),
        ("Heater step off (force, not removed)", summary.get("heater_step_off_g"), "g"),
        ("Balance spikes dropped", summary.get("spikes_dropped"), ""),
        ("Peak MLR", summary.get("peak_mlr_kg_m2_s"), "kg/m2/s"),
        ("Peak MLR time", summary.get("peak_mlr_time_s"), "s"),
        ("Total mass loss", summary.get("total_mass_loss_g"), "g"),
        ("Integral of MLR x area", summary.get("mlr_integral_g"), "g"),
        ("Closure error", summary.get("closure_error_g"), "g"),
        ("Residue fraction", summary.get("residue_fraction"), ""),
        ("Worst QA finding", summary.get("worst_qa"), ""),
    ]
    return rows


def workbook() -> Any:
    """An empty write-only openpyxl workbook.

    Raises:
        MissingCapabilityError: openpyxl (the ``excel`` extra) is not installed.
    """
    try:
        from openpyxl import Workbook  # noqa: PLC0415 (the excel extra)
    except ImportError as exc:
        raise MissingCapabilityError(
            "Excel export", 'Install the "excel" extra: uv pip install "capa-analyze[excel]"'
        ) from exc
    return Workbook(write_only=True)


def add_table(book: Any, title: str, table: pl.DataFrame) -> None:
    """A sheet holding a table, its header first.

    Raises:
        CapaAnalyzeError: The table has more rows than a sheet holds.
    """
    if table.height >= EXCEL_ROWS:
        raise CapaAnalyzeError(
            f"{title} has {table.height:,} rows, more than an Excel sheet holds; "
            "export it as CSV or Parquet."
        )
    sheet = book.create_sheet(title)
    sheet.append(tuple(table.columns))
    for row in table.iter_rows():
        sheet.append(tuple(_cell(v) for v in row))


def add_qa(book: Any, qa: Sequence[dict[str, Any]]) -> None:
    """The QA sheet."""
    findings = book.create_sheet("QA")
    findings.append(("Severity", "Code", "Message", "Value", "Limit", "Stage"))
    for item in qa:
        findings.append(
            tuple(
                _cell(item.get(k))
                for k in ("severity", "code", "message", "value", "limit", "stage")
            )
        )


def add_columns(book: Any, tables: Sequence[tuple[Table, pl.DataFrame]]) -> None:
    """The Columns sheet: each column of each table and what it holds."""
    notes = book.create_sheet("Columns")
    notes.append(("Sheet", "Column", "Meaning"))
    for spec, table in tables:
        meanings = {c.name: c.meaning for c in spec.columns}
        for name in table.columns:
            notes.append((spec.title, name, meanings.get(name, "")))


def save(book: Any, path: Path) -> None:
    """Save under a temporary name, then rename."""
    tmp = path.with_name(path.name + ".partial")
    book.save(tmp)
    os.replace(tmp, path)


def write_run_workbook(
    revision: Revision,
    tables: Sequence[tuple[Table, pl.DataFrame]],
    path: Path,
    provenance: dict[str, Any],
) -> list[Path]:
    """Write a run's workbook with these tables, and its provenance file.

    Raises:
        MissingCapabilityError: openpyxl (the ``excel`` extra) is not installed.
        CapaAnalyzeError: A table has more rows than a sheet holds.
    """
    book = workbook()
    summary = revision.json(SUMMARY) if SUMMARY in revision.manifest.get("files", {}) else {}
    sheet = book.create_sheet("Summary")
    sheet.append(("Item", "Value", "Unit"))
    for row in _summary_rows(summary, revision):
        sheet.append(tuple(_cell(v) for v in row))
    for spec, table in tables:
        add_table(book, spec.title, table)
    add_qa(book, revision.json("qa.json"))
    add_columns(book, tables)
    save(book, path)
    rows = tables[0][1].height if tables else None
    return [path, write_sidecar(path, provenance, rows)]


__all__ = [
    "EXCEL_ROWS",
    "add_columns",
    "add_qa",
    "add_table",
    "save",
    "workbook",
    "write_run_workbook",
]
