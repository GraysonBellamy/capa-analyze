"""Schema adapters, one per ``bundle_schema_version``.

An adapter turns the raw manifest of its version into the typed
:class:`~capa_analyze.bundle.manifest.Manifest`. Reading schema version 3 is
one new module and one line in :data:`ADAPTERS`.
"""

from __future__ import annotations

from typing import Any, Protocol

from capa_analyze import __version__
from capa_analyze.bundle.adapters import v2
from capa_analyze.bundle.manifest import Manifest
from capa_analyze.core.errors import BundleSchemaError


class SchemaAdapter(Protocol):
    """Reads the manifest of one bundle schema version."""

    version: int

    def manifest(self, raw: dict[str, Any]) -> Manifest:
        """Typed manifest from the parsed JSON."""
        ...


ADAPTERS: dict[int, SchemaAdapter] = {v2.ADAPTER.version: v2.ADAPTER}


def adapter_for(raw: dict[str, Any]) -> SchemaAdapter:
    """The adapter for a parsed manifest.

    Raises:
        BundleSchemaError: The manifest has no version, or one no adapter reads.
    """
    version = raw.get("bundle_schema_version")
    if not isinstance(version, int) or isinstance(version, bool):
        raise BundleSchemaError(
            "manifest.json has no bundle_schema_version number. The folder is not a CAPA "
            "run bundle, or its manifest is damaged."
        )
    adapter = ADAPTERS.get(version)
    if adapter is None:
        readable = ", ".join(str(v) for v in sorted(ADAPTERS))
        remedy = (
            "Install a newer capa-analyze."
            if version > max(ADAPTERS)
            else "Bundles this old are read with capa-tools."
        )
        raise BundleSchemaError(
            f"This bundle uses schema version {version}; capa-analyze {__version__} reads "
            f"version {readable}. {remedy}"
        )
    return adapter
