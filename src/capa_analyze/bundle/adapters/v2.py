"""Bundle schema version 2, as written by capa since the Arrow IPC change.

The manifest is read as it is; version 2 needs no field mapping.
"""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from capa_analyze.bundle.manifest import Manifest
from capa_analyze.core.errors import BundleSchemaError


class V2Adapter:
    """Reads schema version 2 manifests."""

    version = 2

    def manifest(self, raw: dict[str, Any]) -> Manifest:
        """Typed manifest from the parsed JSON.

        Raises:
            BundleSchemaError: A required field is missing or has the wrong type.
        """
        try:
            return Manifest.model_validate(raw)
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()
            )
            raise BundleSchemaError(
                f"manifest.json does not match bundle schema version 2 ({problems})."
            ) from exc


ADAPTER = V2Adapter()
