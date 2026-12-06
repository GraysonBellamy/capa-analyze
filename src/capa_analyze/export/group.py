"""A group's exports: the average as CSV and Parquet, and the group's workbook.

The average's columns are :data:`capa_analyze.export.tables.AVERAGE`, the same
in every format; ``averaged.csv`` starts with the columns the research repo
reads (``AVERAGED_HEADER``), formatted as it always was. The workbook holds the
group, each run's metrics with their mean and standard deviation, the
average, the members and their revisions, the decisions, QA and the
columns' meanings. Every file names the group revision it came from.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from capa_analyze.bundle.layout import refuse_inside_bundle
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.export.excel import add_columns, add_qa, add_table, save, workbook
from capa_analyze.export.files import write_sidecar
from capa_analyze.export.tables import AVERAGE
from capa_analyze.pipeline.group import KIND_GROUP, METRICS
from capa_analyze.pipeline.process import SUMMARY
from capa_analyze.pipeline.provenance import install_facts
from capa_analyze.pipeline.revision import Revision


def file_stem(group_id: str) -> str:
    """A file name for a group id (``red_oak/25kW_21O2`` → ``red_oak_25kW_21O2``)."""
    return group_id.replace("/", "_")


def prepare_group(revision: Revision, members: Sequence[Revision], folder: Path) -> dict[str, Any]:
    """Check a group export and return the provenance its files share.

    Raises:
        BundleError: ``folder`` is inside a bundle.
        CapaAnalyzeError: The revision is not a group's, or the members are not its own.
    """
    if revision.kind != KIND_GROUP:
        raise CapaAnalyzeError(f"Revision {revision.rev_id} is not a group's average.")
    listed = [(m["run_id"], m["rev_id"]) for m in revision.manifest["group"]["members"]]
    given = sorted((m.run.run_id, m.rev_id) for m in members)
    if members and given != sorted(listed):
        raise CapaAnalyzeError(
            f"The runs given are not the members of group revision {revision.rev_id}."
        )
    by_id = {m.run.run_id: m for m in members}
    records = []
    for record in revision.manifest["group"]["members"]:
        member = by_id.get(record["run_id"])
        entry = (
            {**record, "background_provider": member.background.get("provider")}
            if "background_provider" not in record and member is not None
            else record
        )
        records.append(entry)
    refuse_inside_bundle(folder, "An export")
    folder.mkdir(parents=True, exist_ok=True)
    return {
        "revision": revision.rev_id,
        "revision_kind": KIND_GROUP,
        "group": revision.group_id,
        "members": records,
        "exported_utc": datetime.now(UTC).isoformat(),
        "code": install_facts(),
    }


def _cell(value: Any) -> Any:
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, default=str)
    return value


def write_group_workbook(
    revision: Revision, average: pl.DataFrame, path: Path, provenance: dict[str, Any]
) -> list[Path]:
    """Write a group's workbook with its average, and its provenance file.

    Raises:
        MissingCapabilityError: openpyxl (the ``excel`` extra) is not installed.
    """
    group = revision.manifest["group"]
    summary = revision.json(SUMMARY)
    book = workbook()

    sheet = book.create_sheet("Summary")
    sheet.append(("Item", "Value", "Unit"))
    rows: list[tuple[Any, ...]] = [
        ("Group", group["id"], ""),
        ("Revision", revision.rev_id, ""),
        ("Revision created (UTC)", revision.manifest.get("created_utc"), ""),
        ("Runs averaged", summary.get("n_runs"), ""),
        ("Rows", summary.get("rows"), ""),
        ("Length policy", summary.get("length"), ""),
        ("Peak mean MLR", summary.get("peak_mean_mlr_kg_m2_s"), "kg/m2/s"),
        ("Peak mean MLR time", summary.get("peak_mean_mlr_time_s"), "s"),
        ("Peak mean back-face temperature", summary.get("peak_mean_back_temperature_k"), "K"),
        ("Worst QA finding", revision.manifest.get("summary", {}).get("worst_qa"), ""),
    ]
    for name, value in (group.get("rule") or {}).items():
        rows.append((f"Rule: {name}", value, ""))
    for row in rows:
        sheet.append(tuple(_cell(v) for v in row))

    runs = book.create_sheet("Runs")
    metric_names = [name for name, _, _ in METRICS]
    runs.append(
        (
            "Run",
            "Revision",
            "Specimen",
            "Dry mass (g)",
            "Worst QA",
            *tuple(f"{label} ({unit})" if unit else label for _, label, unit in METRICS),
        )
    )
    for run in summary.get("runs", []):
        runs.append(
            tuple(
                _cell(run.get(k))
                for k in ("run_id", "rev_id", "specimen_id", "dry_mass_g", "worst_qa")
            )
            + tuple(_cell(run.get(k)) for k in metric_names)
        )
    stats = summary.get("statistics", {})
    for label, key in (("Mean", "mean"), ("Standard deviation", "sd"), ("n", "n")):
        runs.append(
            (label, "", "", "", "", *tuple(_cell(stats.get(k, {}).get(key)) for k in metric_names))
        )

    add_table(book, AVERAGE.title, average)

    listing = book.create_sheet("Members")
    listing.append(
        ("Run", "Revision", "Seal digest", "1 s product SHA-256", "Reflected background")
    )
    for m in provenance["members"]:
        listing.append(
            (
                m["run_id"],
                m["rev_id"],
                m["seal_digest"],
                m["product_sha256"],
                m.get("background_provider"),
            )
        )

    decisions = book.create_sheet("Decisions")
    decisions.append(("Decision", "Run or setting", "Value", "Author", "Date", "Reason"))
    for kind, key in (("Excluded", "excluded"), ("Included", "included")):
        for d in group.get(key, []):
            decisions.append(
                (kind, d["run_id"], "", d["author"], str(d["date"]), d.get("reason") or "")
            )
    for path, d in (group.get("settings") or {}).items():
        decisions.append(
            (
                "Setting",
                path,
                _cell(d.get("value")),
                d.get("author"),
                str(d.get("date")),
                d.get("reason") or "",
            )
        )

    add_qa(book, revision.json("qa.json"))
    add_columns(book, [(AVERAGE, average)])
    save(book, path)
    return [path, write_sidecar(path, provenance, average.height)]


__all__ = ["file_stem", "prepare_group", "write_group_workbook"]
