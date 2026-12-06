"""Exports of a run's or a group's result: data tables in chosen formats, and other items.

:func:`export_run` and :func:`export_group` take what to write as three lists
(:mod:`capa_analyze.export.items`): the data tables, their formats, and the
other items. Every file written names its revision: a ``.provenance.json``
beside it, or inside a Parquet file.

Imports ``pipeline``, ``plotting`` and the packages below them.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from capa_analyze.bundle import Run
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.export.band_table import export_band_table
from capa_analyze.export.excel import write_run_workbook
from capa_analyze.export.figures import export_group_figures, export_run_figures
from capa_analyze.export.files import prepare, write_csv, write_parquet
from capa_analyze.export.group import file_stem, prepare_group, write_group_workbook
from capa_analyze.export.ir_maps import export_ir
from capa_analyze.export.items import (
    ALSO,
    DATA,
    DEFAULT_DATA,
    DEFAULT_FORMATS,
    FORMATS,
    NEEDS_BUNDLE,
    check,
    data_file,
    workbook_file,
)
from capa_analyze.export.report import export_group_report, export_run_report
from capa_analyze.export.tables import (
    AVERAGE,
    AVERAGED_HEADER,
    LEGACY_HEADER,
    RUN_TABLES,
    Table,
    build,
    has,
    missing,
)
from capa_analyze.export.tsurr import export_tsurr
from capa_analyze.export.video import VideoSettings, export_video
from capa_analyze.pipeline.revision import Revision

DEFINITIONS = "https://analyze.graysonbellamy.dev/reference/uncertainty-fields/"
"""Where every exported column is defined: the documentation page, which a lab user can
open (the page's source in the repository is ``docs/reference/uncertainty-fields.md``)."""


def _unique(names: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(names))


def _write_tables(
    built: list[tuple[Table, Any]],
    formats: Sequence[str],
    stem: str,
    folder: Path,
    common: dict[str, Any],
    revision: Revision,
) -> list[Path]:
    written: list[Path] = []
    for fmt in formats:
        if fmt == "excel":
            continue
        for spec, table in built:
            path = folder / data_file(stem, spec, fmt)
            facts = {
                **common,
                "format": fmt,
                "table": spec.key,
                "source": f"revision {revision.rev_id}, {spec.product}",
                "definitions": DEFINITIONS,
            }
            if fmt == "csv":
                written += write_csv(table, path, facts)
            else:
                written.append(write_parquet(table, path, facts))
    return written


def export_run(
    run: Run | None,
    revision: Revision,
    folder: Path,
    data: Sequence[str] = DEFAULT_DATA["run"],
    formats: Sequence[str] = DEFAULT_FORMATS,
    also: Sequence[str] = (),
    *,
    video: VideoSettings | None = None,
    report: Callable[[int, int, str], None] | None = None,
) -> list[Path]:
    """Write a run's data tables in the chosen formats, and the other items.

    Args:
        run: The open run; needed for ``ir_maps`` and ``video``, which read its files.
        revision: The run's revision.
        folder: Where to write.
        data: ``results``, ``balance``, ``ir_frames``, ``cavity_bands``.
        formats: ``excel``, ``csv``, ``parquet``.
        also: ``plots``, ``report``, ``ir_maps``, ``video``, ``band_table``, ``tsurr``.
        video: Window and speed of the video; the whole recording in real time by default.
        report: Progress of the video: frames done, frames in all, what is being done.

    Raises:
        CapaAnalyzeError: An unknown name, a table the revision does not have, or an
            item that needs the run's files without the run.
    """
    data, formats, also = _unique(data), _unique(formats), _unique(also)
    check("run", data, formats, also)
    if run is None and NEEDS_BUNDLE & set(also):
        raise CapaAnalyzeError("IR maps and the video read the run's files; open the run.")
    tables = [RUN_TABLES[k] for k in data]
    for spec in tables:
        if not has(spec, revision):
            raise CapaAnalyzeError(missing(spec, revision))
    written: list[Path] = []
    if tables:
        common = prepare(run, revision, folder)
        built = [(spec, build(spec, revision)) for spec in tables]
        run_id = revision.run.run_id
        if "excel" in formats:
            written += write_run_workbook(
                revision,
                built,
                folder / workbook_file(run_id),
                {**common, "format": "excel", "tables": data, "definitions": DEFINITIONS},
            )
        written += _write_tables(built, formats, run_id, folder, common, revision)
    for item in also:
        if item == "plots":
            written += export_run_figures(run, revision, folder)
        elif item == "report":
            written += export_run_report(run, revision, folder)
        elif item == "ir_maps":
            written += export_ir(run, revision, folder)
        elif item == "video":
            written += export_video(run, revision, folder, video, report=report)
        elif item == "band_table":
            written += export_band_table(revision, folder, prepare(run, revision, folder))
        elif item == "tsurr":
            written += export_tsurr(revision, folder, prepare(run, revision, folder))
    return written


def export_group(
    revision: Revision,
    members: Sequence[Revision],
    folder: Path,
    data: Sequence[str] = DEFAULT_DATA["group"],
    formats: Sequence[str] = DEFAULT_FORMATS,
    also: Sequence[str] = (),
) -> list[Path]:
    """Write a group's average in the chosen formats, and the other items.

    Args:
        revision: The group's revision.
        members: The member runs' revisions (the plots and the report draw each run).
        folder: Where to write.
        data: ``average``.
        formats: ``excel``, ``csv``, ``parquet``.
        also: ``plots``, ``report``.

    Raises:
        CapaAnalyzeError: An unknown name, or a revision that is not the group's.
    """
    data, formats, also = _unique(data), _unique(formats), _unique(also)
    check("group", data, formats, also)
    written: list[Path] = []
    common = prepare_group(revision, members, folder)
    if data:
        assert revision.group_id is not None
        average = build(AVERAGE, revision)
        if "excel" in formats:
            written += write_group_workbook(
                revision,
                average,
                folder / workbook_file(file_stem(revision.group_id)),
                {**common, "format": "excel", "definitions": DEFINITIONS},
            )
        written += _write_tables(
            [(AVERAGE, average)], formats, file_stem(revision.group_id), folder, common, revision
        )
    for item in also:
        if item == "plots":
            written += export_group_figures(revision, members, folder)
        elif item == "report":
            written += export_group_report(revision, members, folder)
    return written


__all__ = [
    "ALSO",
    "AVERAGED_HEADER",
    "DATA",
    "DEFAULT_DATA",
    "DEFAULT_FORMATS",
    "FORMATS",
    "LEGACY_HEADER",
    "NEEDS_BUNDLE",
    "VideoSettings",
    "export_group",
    "export_run",
]
