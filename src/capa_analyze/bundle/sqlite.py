"""Read-only, immutable SQLite access.

A plain read-only open still lets SQLite create or update ``-shm`` and ``-wal``
files beside the database when the file is in WAL mode. Such files were found
in a sealed bundle, dated after sealing. ``immutable=1`` tells SQLite the file
cannot change, so it takes no locks and writes nothing.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from urllib.parse import quote


def sqlite_uri(path: Path) -> str:
    """``file:`` URI that opens ``path`` read-only and immutable.

    Handles spaces, ``#``, ``?``, ``%``, Windows drive letters and UNC shares.
    """
    posix = path.resolve().as_posix()
    # POSIX paths and UNC shares (//server/share) start with "/" and need two
    # more slashes; a Windows drive letter (C:/...) needs three.
    prefix = "file://" if posix.startswith("/") else "file:///"
    return f"{prefix}{quote(posix, safe='/:')}?mode=ro&immutable=1"


def connect_immutable(path: Path) -> sqlite3.Connection:
    """Open a SQLite file read-only and immutable.

    Raises:
        FileNotFoundError: The file does not exist (SQLite would otherwise
            report a less clear error).
    """
    if not path.is_file():
        raise FileNotFoundError(path)
    return sqlite3.connect(sqlite_uri(path), uri=True)
