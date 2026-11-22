"""Imported inputs and the instrument registry, for the command line, GUI and API.

A run's band table (the research repo's cavity model writes one ``.npz`` per
run) is imported into the project; the run's latest imported table is the
background it is processed with. :func:`find_band_tables` matches
the tables in a folder to the project's runs, by the run each table names, and
says what importing each would do; :func:`import_band_tables` imports the ones
chosen.
"""

from __future__ import annotations

import hashlib
import shutil
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from capa_analyze.app.settings import user_name
from capa_analyze.bundle import Run
from capa_analyze.core.errors import CapaAnalyzeError, InstrumentError
from capa_analyze.instrument import BUILTIN, Registry
from capa_analyze.pipeline.inputs import StoredInput, read_band_table
from capa_analyze.project import Project


def run_id_of(run: str | Path | Run) -> str:
    """A run id from a run, a bundle folder or the id itself."""
    if isinstance(run, Run):
        return run.run_id
    path = Path(run)
    if (path / "manifest.json").is_file():
        return Run.open(path).run_id
    return str(run)


def import_band_table(
    project: Project,
    run: str | Path | Run,
    source: Path,
    *,
    reason: str = "",
    by: str | None = None,
) -> StoredInput:
    """Import a run's band table into a project.

    Raises:
        CapaAnalyzeError: Not a band table, or made for another run.
    """
    return project.inputs(run_id_of(run)).import_band_table(
        Path(source), by=by or user_name(), reason=reason
    )


def band_tables(project: Project, run: str | Path | Run) -> list[StoredInput]:
    """The band tables imported for a run, oldest first."""
    return project.inputs(run_id_of(run)).list()


@dataclass(frozen=True)
class FoundTable:
    """A ``.npz`` file found in a folder, and what importing it would do.

    Attributes:
        path: The file.
        run_id: The project's run it is for, or None.
        kind: ``new`` (importing makes it the run's table), ``in_use`` (imported,
            the run's table), ``imported`` (imported before; a later one is in
            use), ``other_run`` (for a run this project does not have) or
            ``not_a_table``.
        note: The same, in words.
    """

    path: Path
    run_id: str | None
    kind: str
    note: str

    @property
    def can_import(self) -> bool:
        """True for a table of one of the project's runs that is not imported yet."""
        return self.kind == "new"


def find_band_tables(project: Project, folder: Path) -> list[FoundTable]:
    """The band tables in a folder (not its subfolders), matched to the project's runs.

    A table is matched by the run it names (``meta.run``), else by its file name.
    Nothing is written.

    Raises:
        NotADirectoryError: ``folder`` is not a folder.
    """
    root = Path(folder).expanduser().absolute()
    if not root.is_dir():
        raise NotADirectoryError(f"{root} is not a folder")
    out = []
    for path in sorted(p for p in root.glob("*.npz") if p.is_file()):
        try:
            table = read_band_table(path)
        except (CapaAnalyzeError, OSError, ValueError, KeyError) as exc:
            out.append(FoundTable(path, None, "not_a_table", f"not a band table ({exc})"))
            continue
        run_id = str(table.meta.get("run") or path.stem)
        if run_id not in project.config.runs:
            out.append(
                FoundTable(path, None, "other_run", f"for {run_id}, not a run of this project")
            )
            continue
        ref = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
        imported = [i.ref for i in project.inputs(run_id).list()]
        if imported and imported[-1] == ref:
            out.append(FoundTable(path, run_id, "in_use", "imported; the run's table"))
        elif ref in imported:
            out.append(
                FoundTable(path, run_id, "imported", "imported before; a later table is in use")
            )
        elif imported:
            out.append(FoundTable(path, run_id, "new", "new; replaces the run's table"))
        else:
            out.append(FoundTable(path, run_id, "new", "new"))
    return out


def import_band_tables(
    project: Project, chosen: Iterable[FoundTable], *, reason: str = "", by: str | None = None
) -> list[StoredInput]:
    """Import the chosen tables; each becomes its run's table, so its result goes out of date.

    Raises:
        CapaAnalyzeError: A chosen table cannot be imported.
    """
    out = []
    for found in chosen:
        if not found.can_import or found.run_id is None:
            raise CapaAnalyzeError(f"{found.path.name} cannot be imported: {found.note}.")
        out.append(import_band_table(project, found.run_id, found.path, reason=reason, by=by))
    return out


def registry(path: Path | None = None) -> Registry:
    """A registry folder, or the package's UMD CAPA snapshot."""
    return Registry(path) if path is not None else Registry.builtin()


def init_registry(folder: Path) -> Registry:
    """Copy the package's UMD CAPA snapshot into ``folder``, a registry that can be added to.

    Raises:
        InstrumentError: ``folder`` exists and is not empty.
    """
    target = Path(folder).expanduser().absolute()
    if target.exists() and any(target.iterdir()):
        raise InstrumentError(f"{target} is not empty; choose an empty or new folder")
    shutil.copytree(
        BUILTIN, target, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__")
    )
    return Registry(target)


def registry_rows(reg: Registry) -> list[dict[str, Any]]:
    """One row per entry: id, kind, dates, digest, description."""
    return [
        {
            "id": e.id,
            "kind": e.entry.kind,
            "measured_on": e.entry.measured_on.isoformat(),
            "applies_from": e.entry.applies_from.isoformat(),
            "sha256": e.digest,
            "file": str(e.path.relative_to(reg.root)),
            "description": e.entry.description,
        }
        for e in reg.entries()
    ]


__all__ = [
    "FoundTable",
    "band_tables",
    "find_band_tables",
    "import_band_table",
    "import_band_tables",
    "init_registry",
    "registry",
    "registry_rows",
    "run_id_of",
]
