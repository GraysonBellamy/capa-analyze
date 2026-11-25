"""The event log and the method windows.

Method windows are pairs of ``method.step.entered`` and ``method.step.exited``
events whose ``notes`` hold ``win=<name>``. An exit closes the latest open
entry with the same name and step index. Entries without an exit and exits
without an entry are kept as windows with one end missing.
"""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any

from capa_analyze.bundle.layout import unreadable
from capa_analyze.bundle.sqlite import connect_immutable
from capa_analyze.core.events import Event, EventLog
from capa_analyze.core.time import RunClock
from capa_analyze.core.windows import Window, WindowSet

WINDOW_SOURCE = "method_events"
_WIN = re.compile(r"(?:^|\s)win=(\S+)")


def _metadata(text: str | None) -> dict[str, Any]:
    if not text:
        return {}
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return {"_unparsed": text}
    return value if isinstance(value, dict) else {"_value": value}


def read_events(path: Path, clock: RunClock) -> EventLog:
    """Every event in an ``events.sqlite`` file, opened immutable.

    Raises:
        BundleError: The file cannot be read as a database.
    """
    con = connect_immutable(path)
    try:
        rows = con.execute(
            "SELECT id, t_mono_ns, t_utc, kind, severity, source, message, metadata_json "
            "FROM events ORDER BY t_mono_ns, id"
        ).fetchall()
    except sqlite3.DatabaseError as exc:
        raise unreadable(path, exc) from exc
    finally:
        con.close()
    events = [
        Event(
            id=int(r[0]),
            t_mono_ns=int(r[1]),
            t_utc=datetime.fromisoformat(str(r[2])),
            kind=str(r[3]),
            severity=str(r[4]),
            source=str(r[5]),
            message=str(r[6] or ""),
            metadata=MappingProxyType(_metadata(r[7])),
        )
        for r in rows
    ]
    return EventLog(events, clock)


def window_name(event: Event) -> str | None:
    """The ``win=`` label in an event's notes, or None."""
    notes = event.metadata.get("notes")
    if not isinstance(notes, str):
        return None
    match = _WIN.search(notes)
    return match.group(1) if match else None


def method_windows(log: EventLog) -> WindowSet:
    """Windows from the method step events of a log."""
    open_entries: dict[tuple[str, object], list[int]] = {}
    found: list[tuple[int, int, str, int | None, int | None]] = []
    for order, event in enumerate(log.of_kind("method.step.entered", "method.step.exited")):
        name = window_name(event)
        if name is None:
            continue
        key = (name, event.metadata.get("step_index"))
        if event.kind == "method.step.entered":
            open_entries.setdefault(key, []).append(event.t_mono_ns)
            continue
        starts = open_entries.get(key)
        if starts:
            start = starts.pop()
            found.append((start, order, name, start, event.t_mono_ns))
        else:
            found.append((event.t_mono_ns, order, name, None, event.t_mono_ns))
    for (name, _), starts in open_entries.items():
        for start in starts:
            found.append((start, len(found) + 10**9, name, start, None))
    found.sort(key=lambda f: (f[0], f[1]))
    instances: dict[str, int] = {}
    windows = []
    for _, _, name, begin, end in found:
        n = instances.get(name, 0)
        instances[name] = n + 1
        windows.append(Window(name, begin, end, WINDOW_SOURCE, n))
    return WindowSet(windows)
