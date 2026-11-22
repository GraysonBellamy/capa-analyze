"""Writing new registry entries.

An entry is never overwritten: a new calibration is a new dated entry beside
the old ones, and ``applies_from`` decides which runs it is for. The
entry is checked against its model before anything is
written, its table (an emissivity entry's CSV) is written first, and each file
is written to a temporary name and renamed.

Paths follow the shipped snapshot: an entry ``camera/<id>.toml`` for a camera
fit whose id is ``E40_49033158/2026-10_blackbody``, and ``<id>.toml`` for ids
that start with their kind (``mirror/2026-10-12``, ``emissivity/paint_mdh5``).
"""

from __future__ import annotations

import os
import tempfile
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import tomli_w
from pydantic import ValidationError

from capa_analyze.core.errors import InstrumentError
from capa_analyze.instrument.models import ENTRY_MODELS, KINDS, EmissivityEntry
from capa_analyze.instrument.registry import LoadedEntry, Registry, _read_entry


def entry_path(root: Path, kind: str, entry_id: str) -> Path:
    """Where an entry of ``kind`` with ``entry_id`` lives under ``root``."""
    rel = entry_id if entry_id.startswith(f"{kind}/") else f"{kind}/{entry_id}"
    parts = [p for p in rel.split("/") if p]
    if any(p in (".", "..") for p in parts) or not parts:
        raise InstrumentError(f"{entry_id!r} is not a usable entry id")
    return root.joinpath(*parts[:-1], parts[-1] + ".toml")


def _atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def existing_ids(root: Path) -> set[str]:
    """Ids of the entries under ``root`` (empty for a folder without entries)."""
    if not root.is_dir() or not any(root.rglob("*.toml")):
        return set()
    return {e.id for e in Registry(root).entries()}


def write_entry(
    root: Path,
    data: Mapping[str, Any],
    *,
    header: str = "",
    table: str | None = None,
) -> LoadedEntry:
    """Write a new entry into the registry folder ``root``.

    Args:
        root: The registry folder (created if needed).
        data: The entry's fields, as its TOML holds them.
        header: Comment lines for the top of the file.
        table: The CSV text of an emissivity entry's table (named by ``data["table"]``).

    Raises:
        InstrumentError: The entry is not valid, its id or file exists, or an
            emissivity entry comes without its table.
    """
    kind = str(data.get("kind"))
    model = ENTRY_MODELS.get(kind)
    if model is None:
        raise InstrumentError(f"unknown entry kind {kind!r}; known kinds: {', '.join(KINDS)}")
    try:
        entry = model.model_validate(dict(data))
    except ValidationError as exc:
        raise InstrumentError(f"not a valid {kind} entry: {exc}") from exc
    if entry.id in existing_ids(root):
        raise InstrumentError(
            f"the registry at {root} already has an entry {entry.id!r}; entries are never "
            "overwritten, so give the new one another id"
        )
    path = entry_path(root, kind, entry.id)
    if path.exists():
        raise InstrumentError(f"{path} already exists")
    table_path = None
    if isinstance(entry, EmissivityEntry):
        if table is None:
            raise InstrumentError(f"{entry.id}: an emissivity entry needs its table")
        table_path = path.parent / entry.table
        if table_path.exists():
            raise InstrumentError(f"{table_path} already exists")
        _atomic(table_path, table)
    text = "".join(f"# {line}\n" if line else "#\n" for line in header.splitlines())
    try:
        _atomic(path, (text + "\n" if text else "") + tomli_w.dumps(dict(data)))
        return _read_entry(path)
    except BaseException:
        path.unlink(missing_ok=True)
        if table_path is not None:
            table_path.unlink(missing_ok=True)
        raise


EDITABLE = ("applies_from", "description")
"""The fields a person may change in an existing entry; the values themselves never change."""


def revise_entry(
    root: Path,
    entry_id: str,
    changes: Mapping[str, Any],
    *,
    note: str,
    stamp: str,
) -> LoadedEntry:
    """Change an entry's ``applies_from`` or description, recording why in its ``[source]``.

    The entry's digest changes with it, so results made with it get new keys.

    Args:
        root: The registry folder.
        entry_id: The entry.
        changes: New values of ``applies_from`` (ISO date) or ``description``.
        note: Who changed what and why, one line.
        stamp: Key suffix of the record (a UTC time), unique per change.

    Raises:
        InstrumentError: Another field is named, the entry is unknown, or the
            changed entry is not valid.
    """
    bad = [k for k in changes if k not in EDITABLE]
    if bad:
        raise InstrumentError(
            f"only {', '.join(EDITABLE)} can be changed in an entry; a new value of "
            f"{', '.join(bad)} is a new entry"
        )
    loaded = Registry(root).get(entry_id)
    text = loaded.path.read_text(encoding="utf-8")
    head: list[str] = []
    for line in text.splitlines():  # the comment lines at the top of the file
        if line.startswith("#"):
            head.append(line)
        elif line.strip():
            break
    data = tomllib.loads(text)
    data.update({k: str(v) for k, v in changes.items()})
    data.setdefault("source", {})[f"revised_{stamp}"] = note
    model = ENTRY_MODELS[data["kind"]]
    try:
        model.model_validate(data)
    except ValidationError as exc:
        raise InstrumentError(f"{entry_id}: the change is not valid: {exc}") from exc
    top = "\n".join(head) + "\n\n" if head else ""
    _atomic(loaded.path, top + tomli_w.dumps(data))
    return _read_entry(loaded.path)


__all__ = ["EDITABLE", "entry_path", "existing_ids", "revise_entry", "write_entry"]
