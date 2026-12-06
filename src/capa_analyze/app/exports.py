"""Exports of a run or a group in a project: what they will write, and writing them.

Shared by the Export workspace (which writes in a worker process, because the
composite video takes minutes) and scripts. A target is a run or a group, at
its accepted revision unless one is named.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from capa_analyze.app.batch import open_known_run
from capa_analyze.app.groups import GroupResult
from capa_analyze.app.results import Result
from capa_analyze.bundle import Run
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.export.band_table import has_band_table
from capa_analyze.export.group import file_stem
from capa_analyze.export.items import ALSO, DATA, NEEDS_BUNDLE
from capa_analyze.export.plan import PlannedFile, plan_group, plan_run
from capa_analyze.export.tables import GROUP_TABLES, RUN_TABLES, has
from capa_analyze.export.tsurr import has_tsurr
from capa_analyze.pipeline.revision import Revision
from capa_analyze.project import Project


@dataclass(frozen=True)
class Target:
    """What to export.

    Attributes:
        kind: ``run`` or ``group``.
        id: The run id or the group id.
        rev_id: The revision; None for the accepted one.
    """

    kind: Literal["run", "group"]
    id: str
    rev_id: str | None = None


def choices(kind: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """``(data, also)``: the data tables and other items of a run or a group."""
    return DATA[kind], ALSO[kind]


def available(project: Project, target: Target) -> set[str]:
    """The data tables and items the target's result can export.

    A table needs its product in the revision; the IR maps need IR data; the
    plots, report and video need the results (a group's, the average).
    """
    try:
        rev = revision(project, target)
    except CapaAnalyzeError:
        return set()
    if target.kind == "group":
        tables = {k for k, t in GROUP_TABLES.items() if has(t, rev)}
        return tables | set(ALSO["group"]) if tables else set()
    out = {k for k, t in RUN_TABLES.items() if has(t, rev)}
    if "results" in out:
        out |= {"plots", "report", "video"}
    if "ir_frames" in out:
        out.add("ir_maps")
    if has_band_table(rev):
        out.add("band_table")
    if has_tsurr(rev):
        out.add("tsurr")
    return out


def revision(project: Project, target: Target) -> Revision:
    """The target's revision.

    Raises:
        CapaAnalyzeError: It has none accepted, or no such revision.
    """
    store = (
        project.revisions(target.id) if target.kind == "run" else project.group_revisions(target.id)
    )
    rev_id = target.rev_id or store.current()
    if rev_id is None:
        what = "process the run" if target.kind == "run" else "average the group"
        raise CapaAnalyzeError(f"{target.id} has no accepted result yet; {what} first.")
    return store.load(rev_id)


def default_folder(project: Project, target: Target) -> Path:
    """``exports/<run_id>`` or ``exports/<group as a file name>`` in the project."""
    name = target.id if target.kind == "run" else file_stem(target.id)
    return project.exports_dir / name


def existing_files(folder: Path) -> set[Path]:
    """The files already in an export folder (and its subfolders), to tell which an export replaces."""
    return {p for p in folder.rglob("*") if p.is_file()} if folder.is_dir() else set()


def replaced(folder: Path, planned: Sequence[PlannedFile]) -> list[str]:
    """The names of planned files that would replace a file already in ``folder``."""
    return [f.name for f in planned if (folder / f.name).is_file()]


def plan(
    project: Project,
    target: Target,
    data: Sequence[str],
    formats: Sequence[str],
    also: Sequence[str] = (),
) -> list[PlannedFile]:
    """The files the export will write.

    Raises:
        CapaAnalyzeError: No accepted result, an unknown name, or a table the result
            does not have.
    """
    rev = revision(project, target)
    if target.kind == "run":
        return plan_run(rev, data, formats, also)
    return plan_group(rev, data, formats, also)


def write(
    project: Project,
    target: Target,
    data: Sequence[str],
    formats: Sequence[str],
    also: Sequence[str] = (),
    folder: Path | None = None,
) -> list[Path]:
    """Write the exports of a run or a group.

    Raises:
        CapaAnalyzeError: No accepted result, a bundle that an item needs is not
            reachable, or an export failed.
    """
    rev = revision(project, target)
    folder = folder or default_folder(project, target)
    if target.kind == "group":
        return GroupResult(rev, project).export(folder, data, formats, also)
    run: Run | None = None
    try:
        run = open_known_run(project, target.id)
    except CapaAnalyzeError:
        if NEEDS_BUNDLE & set(also):
            raise
    return Result(rev, run).export(folder, data, formats, also)


__all__ = [
    "Target",
    "available",
    "choices",
    "default_folder",
    "existing_files",
    "plan",
    "replaced",
    "revision",
    "write",
]
