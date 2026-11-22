"""Find runs under a folder and add them to a project, saying what adding would do.

Shared by ``capa-analyze project add`` and the GUI's Add runs dialog, so both
report the same. Each bundle found is one of:

| Kind | Added by default | Meaning |
|---|---|---|
| ``new`` | yes | the project does not have this run yet |
| ``moved`` | yes | the project has this run (same seal), but its bundle is gone from where the project saw it; adding records the new place |
| ``known`` | cannot be added | already in the project, at this place |
| ``other_copy`` | no | another copy with the same seal, while the project's copy is still where it was; adding switches the project to this one (its result stays current) |
| ``different`` | no | the project has this run, but this copy's seal differs; adding switches to it and the run's result becomes out of date |
| ``duplicate`` | no | a second copy of a run found by this same search |
| ``unreadable`` | cannot be added | the manifest cannot be read |

Folders with no run anywhere beneath them are listed as skipped, and so are
project folders: a project's revisions have manifests of their own, which are
not bundles. Nothing is written until :func:`add`.

```python
found = scan(project, "/data/capa/red_oak")
add(project, found.to_add)
```
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from capa_analyze.app.status import bundle_state
from capa_analyze.bundle import Run, discover
from capa_analyze.bundle.discover import folders_without_bundles
from capa_analyze.core.errors import CapaAnalyzeError, JobCancelledError
from capa_analyze.core.identity import RunIdentity
from capa_analyze.project import Project, RunMeta
from capa_analyze.project.groups import build_groups
from capa_analyze.project.project import PROJECT_FILE

ADDED_BY_DEFAULT = ("new", "moved")
CANNOT_ADD = ("known", "unreadable")


@dataclass(frozen=True)
class Found:
    """A bundle found by :func:`scan`, and what adding it would do.

    Attributes:
        path: The bundle folder.
        run_id: The run id (the folder name when the manifest cannot be read).
        kind: One of the kinds in the module's table.
        note: What adding would do, in words.
        started_utc: Run start, or None when unreadable.
        identity: Run id and seal digest, or None when unreadable.
        meta: The facts that place the run in a group, or None when unreadable.
        group: The group it would join, or None.
    """

    path: Path
    run_id: str
    kind: str
    note: str
    started_utc: datetime | None = None
    identity: RunIdentity | None = None
    meta: RunMeta | None = None
    group: str | None = None

    @property
    def label(self) -> str:
        """The sample id, else the run id."""
        return (self.meta.sample_id if self.meta is not None else None) or self.run_id

    @property
    def can_add(self) -> bool:
        """False for a run already in the project at this place, or one that cannot be read."""
        return self.kind not in CANNOT_ADD

    @property
    def added_by_default(self) -> bool:
        """True for a new run and for one that moved here."""
        return self.kind in ADDED_BY_DEFAULT


@dataclass(frozen=True)
class Scan:
    """What a search of one folder found.

    Attributes:
        folder: The folder searched.
        found: Every bundle found, oldest first.
        skipped: Folders with no run anywhere beneath them.
    """

    folder: Path
    found: tuple[Found, ...]
    skipped: tuple[Path, ...]

    @property
    def to_add(self) -> list[Found]:
        """The bundles added by default: new runs and runs that moved here."""
        return [f for f in self.found if f.added_by_default]


@dataclass
class _Opened:
    path: Path
    run_id: str
    started_utc: datetime | None
    identity: RunIdentity | None = None
    meta: RunMeta | None = None
    error: str | None = None


def scan(
    project: Project,
    folder: str | Path,
    progress: Callable[[int, int, str], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> Scan:
    """Search a folder for bundles and say what adding each would do. Writes nothing.

    Args:
        project: The project the runs would join.
        folder: A bundle folder, or a folder to search.
        progress: ``(done, total, path)`` for each bundle read.
        cancelled: Polled between bundles.

    Raises:
        NotADirectoryError: ``folder`` is not a folder.
        JobCancelledError: ``cancelled`` said so.
    """
    root = Path(folder).expanduser().absolute()
    bundles = tuple(b for b in discover(root) if not _in_project(b.path, root))
    skipped = tuple(folders_without_bundles(root, bundles))
    opened: list[_Opened] = []
    for i, bundle in enumerate(bundles):
        if cancelled is not None and cancelled():
            raise JobCancelledError("search cancelled")
        if progress is not None:
            progress(i, len(bundles), str(bundle.path))
        entry = _Opened(bundle.path, bundle.run_id, bundle.started_utc, error=bundle.error)
        if entry.error is None:
            try:
                run = Run.open(bundle.path)
                entry.identity = run.identity
                entry.meta = RunMeta.from_run(run)
            except (CapaAnalyzeError, OSError, ValueError) as exc:
                entry.error = str(exc)
        opened.append(entry)
    if progress is not None:
        progress(len(bundles), len(bundles), "")

    found: dict[int, Found] = {}
    by_run: dict[str, list[int]] = {}
    for i, entry in enumerate(opened):
        if entry.error is not None:
            found[i] = Found(
                entry.path, entry.run_id, "unreadable", f"cannot be read: {entry.error}"
            )
        else:
            by_run.setdefault(entry.run_id, []).append(i)
    for run_id, indices in by_run.items():
        kinds = _kinds(project, run_id, [opened[i] for i in indices])
        for i, (kind, note) in zip(indices, kinds, strict=True):
            e = opened[i]
            found[i] = Found(e.path, run_id, kind, note, e.started_utc, e.identity, e.meta)
    ordered = [found[i] for i in range(len(opened))]
    return Scan(root, tuple(_with_groups(project, ordered)), skipped)


def _in_project(path: Path, root: Path) -> bool:
    """True when ``path`` is inside a project folder at or under ``root``."""
    for folder in (path, *path.parents):
        if (folder / PROJECT_FILE).is_file():
            return True
        if folder == root:
            return False
    return False


def _kinds(project: Project, run_id: str, copies: list[_Opened]) -> list[tuple[str, str]]:
    """Kind and note of each copy of one run found by a search."""
    known = project.location(run_id)
    if known is None:
        first = copies[0].path
        return [("new", "new")] + [
            ("duplicate", f"another copy in this folder; the one at {first} is added")
            for _ in copies[1:]
        ]

    def seal(entry: _Opened) -> str | None:
        return None if entry.identity is None else entry.identity.seal_digest

    def same_seal(entry: _Opened) -> bool:
        return not known.seal_digest or seal(entry) == known.seal_digest

    different = (
        f"a different copy: its seal is not the one the project saw at {known.path}; "
        "adding it makes the run's result out of date"
    )
    out: list[tuple[str, str]] = []
    if any(str(c.path) == known.path for c in copies):
        for c in copies:
            if str(c.path) == known.path:
                if same_seal(c):
                    out.append(("known", "already in the project"))
                else:
                    out.append(
                        (
                            "different",
                            "the bundle here is not the copy the project saw (its seal "
                            "differs); adding it makes the run's result out of date",
                        )
                    )
            elif same_seal(c):
                out.append(("other_copy", f"another copy; the project uses {known.path}"))
            else:
                out.append(("different", different))
        return out
    gone = bundle_state(project, run_id) != "found"
    moved_seen = False
    for c in copies:
        if same_seal(c) and gone and not moved_seen:
            moved_seen = True
            out.append(("moved", f"moved here; nothing at {known.path} now"))
        elif same_seal(c):
            out.append(("other_copy", f"another copy; the project uses {known.path}"))
        else:
            out.append(("different", different))
    return out


def _with_groups(project: Project, found: list[Found]) -> list[Found]:
    """The same entries with the group each run would join."""
    metas: dict[str, RunMeta | None] = {r: project.run_meta(r) for r in project.run_ids()}
    for f in found:
        if f.meta is not None and f.kind in ("new", "moved", "different"):
            metas[f.run_id] = f.meta
    groups = build_groups(metas, project.config.groups)
    group_of: dict[str, str] = {}
    for g in groups.groups.values():
        for run_id in g.matched or g.members:
            group_of.setdefault(run_id, g.id)
    out = []
    for f in found:
        note = f.note
        if f.kind == "new" and f.run_id in groups.unplaced:
            note = f"new; in no group: {groups.unplaced[f.run_id]}"
        out.append(
            Found(
                f.path,
                f.run_id,
                f.kind,
                note,
                f.started_utc,
                f.identity,
                f.meta,
                group_of.get(f.run_id),
            )
        )
    return out


def add(project: Project, chosen: Iterable[Found]) -> list[Found]:
    """Add the chosen bundles to the project, in one write of its file.

    Returns:
        What was added.

    Raises:
        CapaAnalyzeError: A chosen bundle cannot be added (already there, or
            unreadable), or two copies of one run were chosen.
    """
    picked = list(chosen)
    seen: dict[str, Path] = {}
    for f in picked:
        if not f.can_add or f.identity is None:
            raise CapaAnalyzeError(f"{f.path} cannot be added: {f.note}.")
        if f.run_id in seen:
            raise CapaAnalyzeError(
                f"Two copies of {f.run_id} were chosen ({seen[f.run_id]} and {f.path}). Choose one."
            )
        seen[f.run_id] = f.path
    project.remember_runs([(f.identity, f.path, f.meta) for f in picked if f.identity])
    return picked


__all__ = ["Found", "Scan", "add", "scan"]
