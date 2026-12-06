"""What an export will write, before it writes anything (the Export workspace's preview).

File names follow from the run or group and the revision, so the plan is
computed without reading the bundle or making any figure. Row and column
counts come from the revision's manifest where the file is a table.
``tests/integration/test_export_plan.py`` checks every plan against the files
written.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.export.band_table import MISSING as BAND_TABLE_MISSING
from capa_analyze.export.band_table import band_table_file, has_band_table
from capa_analyze.export.group import file_stem
from capa_analyze.export.ir_maps import default_times
from capa_analyze.export.items import check, data_file, workbook_file
from capa_analyze.export.tables import AVERAGE, RUN_TABLES, Table, columns_of, has, missing
from capa_analyze.export.tsurr import MISSING as TSURR_MISSING
from capa_analyze.export.tsurr import has_tsurr, tsurr_file
from capa_analyze.pipeline.process import SUMMARY
from capa_analyze.pipeline.revision import Revision

SIDE = ".provenance.json"
MOMENTS = {
    "start": "start of exposure",
    "peak_mlr": "peak mass loss rate",
    "peak_temperature": "peak back-face temperature",
    "end": "end of exposure",
}


@dataclass(frozen=True)
class PlannedFile:
    """One file an export will write.

    Attributes:
        item: The data table or item it belongs to (``results``, ``plots``, ...);
            ``excel`` for the workbook, which holds every table.
        name: The file name.
        rows: Data rows, when the file is a table.
        columns: Columns, when the file is a table.
        note: What it holds, in a few words.
    """

    item: str
    name: str
    rows: int | None = None
    columns: int | None = None
    note: str = ""

    @property
    def is_provenance(self) -> bool:
        """True for a ``.provenance.json`` record beside another file."""
        return self.name.endswith(SIDE)


def _rows(revision: Revision, name: str) -> int | None:
    facts = revision.manifest.get("files", {}).get(name, {})
    rows = facts.get("rows")
    return int(rows) if isinstance(rows, int) else None


def _with_sidecar(
    item: str, name: str, rows: int | None = None, columns: int | None = None, note: str = ""
) -> list[PlannedFile]:
    return [
        PlannedFile(item, name, rows, columns, note),
        PlannedFile(item, name + SIDE, note="provenance"),
    ]


def _has_temperature(revision: Revision) -> bool:
    summary = revision.json(SUMMARY) if SUMMARY in revision.manifest.get("files", {}) else {}
    peak = summary.get("peak_back_temperature_k")
    return isinstance(peak, (int, float)) and math.isfinite(peak)


def _tables(
    tables: list[Table],
    formats: Sequence[str],
    stem: str,
    revision: Revision,
    workbook_sheets: str,
) -> list[PlannedFile]:
    out: list[PlannedFile] = []
    if not tables:
        return out
    if "excel" in formats:
        first = tables[0]
        out += _with_sidecar(
            "excel",
            workbook_file(stem),
            _rows(revision, first.product),
            None,
            workbook_sheets,
        )
    for fmt in formats:
        if fmt == "excel":
            continue
        for spec in tables:
            name = data_file(stem, spec, fmt)
            rows, cols = _rows(revision, spec.product), columns_of(spec, revision)
            if fmt == "csv":
                out += _with_sidecar(spec.key, name, rows, cols, spec.title)
            else:
                out.append(PlannedFile(spec.key, name, rows, cols, spec.title))
    return out


def plan_run(
    revision: Revision,
    data: Sequence[str],
    formats: Sequence[str],
    also: Sequence[str] = (),
) -> list[PlannedFile]:
    """The files a run export will write.

    Raises:
        CapaAnalyzeError: An unknown name, or a table the revision does not have.
    """
    data, formats, also = (
        list(dict.fromkeys(data)),
        list(dict.fromkeys(formats)),
        list(dict.fromkeys(also)),
    )
    check("run", data, formats, also)
    run_id = revision.run.run_id
    tables = [RUN_TABLES[k] for k in data]
    for spec in tables:
        if not has(spec, revision):
            raise CapaAnalyzeError(missing(spec, revision))
    sheets = ", ".join(["Summary", *(t.title for t in tables), "QA", "Columns"])
    out = _tables(tables, formats, run_id, revision, sheets)
    files = revision.manifest.get("files", {})
    for item in also:
        if item == "plots":
            quantities = ["mass", "mlr"] + (["tc"] if _has_temperature(revision) else [])
            what = {"mass": "mass", "mlr": "mass loss rate", "tc": "back-face temperature"}
            for q in quantities:
                for fmt in ("pdf", "png"):
                    out += _with_sidecar(item, f"{run_id}_{q}.{fmt}", note=f"plot of {what[q]}")
        elif item == "report":
            for fmt in ("html", "pdf"):
                out += _with_sidecar(item, f"{run_id}_report.{fmt}", note="one-page report")
        elif item == "video":
            out += _with_sidecar(item, f"{run_id}_video.mp4", note="composite video")
        elif item == "band_table":
            if not has_band_table(revision):
                raise CapaAnalyzeError(BAND_TABLE_MISSING)
            out += _with_sidecar(item, band_table_file(run_id), note="the run's camera-band table")
        elif item == "tsurr":
            if not has_tsurr(revision):
                raise CapaAnalyzeError(TSURR_MISSING)
            out += _with_sidecar(
                item, tsurr_file(run_id), note="the back boundary's surroundings temperature"
            )
        elif item == "ir_maps":
            summary = revision.json(SUMMARY) if SUMMARY in files else {}
            for label, at in default_times(summary):
                stem = f"{run_id}_ir_map_{label}_{at:.0f}s"
                moment = MOMENTS.get(label, label.replace("_", " "))
                out += _with_sidecar(item, f"{stem}.csv", None, None, f"temperature map, {moment}")
                out += _with_sidecar(item, f"{stem}.png", note=f"temperature map, {moment}")
            out += _with_sidecar(
                item, f"{run_id}_ir_radial.csv", note="temperature in rings from the centre"
            )
    return out


def plan_group(
    revision: Revision,
    data: Sequence[str],
    formats: Sequence[str],
    also: Sequence[str] = (),
) -> list[PlannedFile]:
    """The files a group export will write.

    Raises:
        CapaAnalyzeError: An unknown name.
    """
    data, formats, also = (
        list(dict.fromkeys(data)),
        list(dict.fromkeys(formats)),
        list(dict.fromkeys(also)),
    )
    check("group", data, formats, also)
    group_id = revision.group_id
    assert group_id is not None
    stem = file_stem(group_id)
    sheets = "Summary, Runs, Average, Members, Decisions, QA, Columns"
    out = _tables([AVERAGE] if data else [], formats, stem, revision, sheets)
    for item in also:
        if item == "plots":
            what = {
                "tc_avg": "back-face temperature",
                "mlr_avg": "mass loss rate",
                "mass_avg": "mass",
            }
            for q in ("tc_avg", "mlr_avg", "mass_avg"):
                for fmt in ("pdf", "png"):
                    out += _with_sidecar(item, f"{q}.{fmt}", note=f"plot of {what[q]}")
        elif item == "report":
            for fmt in ("html", "pdf"):
                out += _with_sidecar(item, f"{stem}_report.{fmt}", note="one-page report")
    return out


def describe(plan: list[PlannedFile]) -> list[dict[str, Any]]:
    """The plan as plain records (for ``--json`` and the GUI)."""
    return [
        {
            "item": p.item,
            "file": p.name,
            "rows": p.rows,
            "columns": p.columns,
            "note": p.note,
        }
        for p in plan
    ]


__all__ = ["PlannedFile", "describe", "plan_group", "plan_run"]
