"""Read-only access to CAPA run bundles (schema version 2).

Manifest, channels, events, method windows, camera file references and the
seal report. Imports ``capa_analyze.core`` only, so it can later move into a
shared package unchanged. Reading writes nothing into a bundle, and SQLite
files are opened read-only and immutable. The one write is an addition after
the run (``bundle.addenda``), into its own sealed folder.
"""

from __future__ import annotations

from capa_analyze.bundle.discover import FoundBundle, discover
from capa_analyze.bundle.run import Run, RunHealth

__all__ = ["FoundBundle", "Run", "RunHealth", "discover"]
