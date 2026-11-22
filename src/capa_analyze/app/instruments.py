"""The instrument registry for the GUI and the command line: which runs a change moves.

A registry change is either a new entry (a calibration workflow, or a file
added by hand) or a new ``applies_from`` or description of an existing entry.
Before a change is saved, :func:`affected_runs` lists the project's runs whose
resolved entry of that kind would change, from the run dates the project
recorded, so it works with the bundles offline.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from capa_analyze.app.inputs import init_registry
from capa_analyze.app.settings import user_name
from capa_analyze.core.errors import InstrumentError
from capa_analyze.instrument import LoadedEntry, Registry
from capa_analyze.instrument.write import revise_entry, write_entry
from capa_analyze.project import Project


@dataclass(frozen=True, slots=True)
class AffectedRun:
    """A run whose resolved entry would change.

    Attributes:
        run_id: The run.
        run_date: Its date.
        before: The entry it resolves to now, or None.
        after: The entry it would resolve to, or None.
    """

    run_id: str
    run_date: date
    before: str | None
    after: str | None


def run_dates(project: Project) -> dict[str, date]:
    """Each run's date as the project recorded it."""
    out = {}
    for run_id in project.run_ids():
        meta = project.run_meta(run_id)
        if meta is not None and meta.started_utc:
            out[run_id] = datetime.fromisoformat(meta.started_utc).date()
    return out


def _pick(dates: list[tuple[date, str]], on: date) -> str | None:
    found = [entry_id for applies, entry_id in sorted(dates) if applies <= on]
    return found[-1] if found else None


def affected_runs(
    project: Project, registry: Registry, entry_id: str, applies_from: date
) -> list[AffectedRun]:
    """The project's runs whose entry of ``entry_id``'s kind changes if it applied from ``applies_from``."""
    entry = registry.get(entry_id).entry
    same_kind = [(e.entry.applies_from, e.id) for e in registry.entries(entry.kind)]
    changed = [(applies_from if i == entry_id else d, i) for d, i in same_kind]
    out = []
    for run_id, day in sorted(run_dates(project).items()):
        before, after = _pick(same_kind, day), _pick(changed, day)
        if before != after:
            out.append(AffectedRun(run_id, day, before, after))
    return out


def change_entry(
    root: Path,
    entry_id: str,
    *,
    reason: str | None = None,
    applies_from: date | None = None,
    description: str | None = None,
    author: str | None = None,
) -> LoadedEntry:
    """Give an entry another ``applies_from`` or description, recording who and when.

    An optional reason is added to the entry's note.

    Raises:
        InstrumentError: Nothing to change, or the package's snapshot.
    """
    changes: dict[str, Any] = {}
    old = Registry(root).get(entry_id).entry
    if applies_from is not None and applies_from != old.applies_from:
        changes["applies_from"] = applies_from.isoformat()
    if description is not None and description != old.description:
        changes["description"] = description
    if not changes:
        raise InstrumentError("nothing changed")
    what = "; ".join(
        f"applies_from {old.applies_from.isoformat()} -> {v}"
        if k == "applies_from"
        else "description changed"
        for k, v in changes.items()
    )
    now = datetime.now(UTC)
    why = " ".join((reason or "").split())
    return revise_entry(
        root,
        entry_id,
        changes,
        note=f"{now:%Y-%m-%d} by {author or user_name()}: {what}." + (f" {why}" if why else ""),
        stamp=f"{now:%Y%m%dT%H%M%S%f}",
    )


def add_entry_file(root: Path, toml_file: Path) -> LoadedEntry:
    """Add an entry written elsewhere (by a workflow), with its table for an emissivity entry.

    Raises:
        InstrumentError: The file is not a valid entry, or its id exists.
    """
    try:
        text = toml_file.read_text(encoding="utf-8")
        data = tomllib.loads(text)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise InstrumentError(f"cannot read {toml_file}: {exc}") from exc
    table = None
    if data.get("kind") == "emissivity" and isinstance(data.get("table"), str):
        table_path = toml_file.parent / data["table"]
        try:
            table = table_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise InstrumentError(f"cannot read its table {table_path}: {exc}") from exc
    header = "\n".join(line.lstrip("# ") for line in text.splitlines() if line.startswith("#"))
    return write_entry(root, data, header=header, table=table)


def make_project_registry(project: Project) -> Registry:
    """Copy the package's snapshot to ``<project>/instrument`` and process the project with it."""
    reg = init_registry(project.root / "instrument")
    project.use_registry(reg.root)
    return reg


__all__ = [
    "AffectedRun",
    "add_entry_file",
    "affected_runs",
    "change_entry",
    "make_project_registry",
    "run_dates",
]
