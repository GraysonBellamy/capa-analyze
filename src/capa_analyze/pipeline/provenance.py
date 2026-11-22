"""What a result was made from: code, recipe, run and inputs.

Recorded by content where possible, never by path or name alone.
"""

from __future__ import annotations

import json
import platform
import sys
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, distribution
from typing import Any

from capa_analyze import __version__
from capa_analyze.core.identity import RunIdentity


def install_facts() -> dict[str, Any]:
    """How this copy of capa-analyze is installed.

    ``editable`` is True for a development install. A version ending in
    ``.dYYYYMMDD`` (from hatch-vcs) means the working tree had uncommitted
    changes when it was installed.
    """
    editable: bool | None = None
    url: str | None = None
    try:
        text = distribution("capa-analyze").read_text("direct_url.json")
    except PackageNotFoundError:
        text = None
    if text:
        info = json.loads(text)
        url = info.get("url")
        editable = bool(info.get("dir_info", {}).get("editable", False))
    return {
        "package": "capa-analyze",
        "version": __version__,
        "editable": editable,
        "source": url,
        "modified": ".d2" in __version__,
    }


def provenance(
    *,
    kind: str,
    run: RunIdentity,
    bundle_path: str,
    recipe_digest: str,
    inputs: dict[str, Any],
    started_utc: datetime,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The provenance record of one result."""
    return {
        "kind": kind,
        "code": install_facts(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "executable": sys.executable,
        "run": run.to_dict(),
        "bundle_path_hint": bundle_path,
        "recipe_sha256": recipe_digest,
        "inputs": inputs,
        "hash_verified_files": [],
        "started_utc": started_utc.isoformat(),
        "finished_utc": datetime.now(UTC).isoformat(),
        **(extra or {}),
    }
