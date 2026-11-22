"""Find the bundles under a folder.

A bundle is a folder with a ``manifest.json``. The search does not descend into
a bundle. A manifest that cannot be read is listed with its error, so a damaged
bundle is seen rather than skipped. :func:`folders_without_bundles` names the
folders the search passed over, so a caller can say what it skipped.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from capa_analyze.bundle.layout import MANIFEST

_FAR_PAST = datetime.min.replace(tzinfo=UTC)


@dataclass(frozen=True, slots=True)
class FoundBundle:
    """A bundle folder and the few manifest fields needed to list it.

    Attributes:
        path: The bundle folder.
        run_id: ``run_id`` from the manifest, or the folder name if unreadable.
        started_utc: Run start, or None if unreadable.
        schema_version: ``bundle_schema_version``, or None if unreadable.
        error: Why the manifest could not be read, or None.
    """

    path: Path
    run_id: str
    started_utc: datetime | None
    schema_version: int | None
    error: str | None = None


def _summarise(folder: Path) -> FoundBundle:
    try:
        raw = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
        started = datetime.fromisoformat(str(raw["started_utc"]))
        if started.tzinfo is None:
            started = started.replace(tzinfo=UTC)
        version = raw.get("bundle_schema_version")
        return FoundBundle(
            folder,
            str(raw["run_id"]),
            started,
            version if isinstance(version, int) else None,
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return FoundBundle(folder, folder.name, None, None, f"{type(exc).__name__}: {exc}")


def discover(folder: str | Path) -> tuple[FoundBundle, ...]:
    """Every bundle under ``folder`` (the folder itself included), oldest first.

    Raises:
        NotADirectoryError: ``folder`` is not a folder.
    """
    root = Path(folder).expanduser().absolute()
    if not root.is_dir():
        raise NotADirectoryError(f"{root} is not a folder")
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        if MANIFEST in filenames:
            found.append(_summarise(Path(dirpath)))
            dirnames.clear()
        else:
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
    return tuple(sorted(found, key=lambda b: (b.started_utc or _FAR_PAST, str(b.path))))


def folders_without_bundles(folder: str | Path, found: Iterable[FoundBundle]) -> list[Path]:
    """The folders under ``folder`` that hold no bundle at any depth, the highest only.

    ``found`` is what :func:`discover` returned for ``folder``. Hidden folders are
    left out, as :func:`discover` leaves them.
    """
    root = Path(folder).expanduser().absolute()
    bundles = {b.path for b in found}
    above = {parent for path in bundles for parent in path.parents}
    out: list[Path] = []
    todo = [root] if root not in bundles else []
    while todo:
        here = todo.pop()
        try:
            children = sorted(
                p for p in here.iterdir() if p.is_dir() and not p.name.startswith(".")
            )
        except OSError:
            continue
        for child in children:
            if child in bundles:
                continue
            if child in above:
                todo.append(child)
            else:
                out.append(child)
    return sorted(out)
