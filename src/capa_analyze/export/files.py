"""Writing export files: complete files only, each with its provenance beside it."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from capa_analyze.bundle import Run
from capa_analyze.bundle.layout import refuse_inside_bundle
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.pipeline.provenance import install_facts
from capa_analyze.pipeline.revision import Revision


def sha256(path: Path) -> str:
    """SHA-256 of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def write_sidecar(path: Path, provenance: dict[str, Any], rows: int | None = None) -> Path:
    """Write ``<file>.provenance.json`` beside a finished file."""
    sidecar = path.with_name(path.name + ".provenance.json")
    record = {"file": path.name, "sha256": sha256(path), "rows": rows, **provenance}
    tmp = sidecar.with_name(sidecar.name + ".partial")
    tmp.write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, sidecar)
    return sidecar


def write_csv(table: pl.DataFrame, path: Path, provenance: dict[str, Any]) -> list[Path]:
    """Write a CSV under a temporary name, rename it, then write its provenance file.

    Returns:
        The CSV and its provenance file.
    """
    tmp = path.with_name(path.name + ".partial")
    table.write_csv(tmp)
    os.replace(tmp, path)
    return [path, write_sidecar(path, provenance, table.height)]


def write_parquet(table: pl.DataFrame, path: Path, provenance: dict[str, Any]) -> Path:
    """Write a Parquet file with its provenance in the file metadata (``capa_analyze``)."""
    tmp = path.with_name(path.name + ".partial")
    table.write_parquet(
        tmp, metadata={"capa_analyze": json.dumps(provenance, default=str, sort_keys=True)}
    )
    os.replace(tmp, path)
    return path


def prepare(run: Run | None, revision: Revision, folder: Path) -> dict[str, Any]:
    """Check an export target and return the provenance every exported file shares.

    Raises:
        BundleError: ``folder`` is inside a bundle.
        CapaAnalyzeError: The revision belongs to another run.
    """
    refuse_inside_bundle(folder, "An export")
    if run is not None and revision.run != run.identity:
        raise CapaAnalyzeError(
            f"revision {revision.rev_id} belongs to {revision.run}, not to the open run "
            f"{run.identity}"
        )
    folder.mkdir(parents=True, exist_ok=True)
    return {
        "revision": revision.rev_id,
        "revision_kind": revision.manifest.get("kind"),
        "run": revision.run.to_dict(),
        "background_provider": revision.background.get("provider"),
        "bundle_path_hint": None if run is None else str(run.path),
        "exported_utc": datetime.now(UTC).isoformat(),
        "code": install_facts(),
    }


def project_cache(revision: Revision) -> Path | None:
    """The cache folder of the project a run revision lives in, or None.

    A run revision sits at ``<project>/analysis/<run_id>/revisions/<rev_id>``.
    """
    parents = revision.path.parents
    project = parents[3] if len(parents) > 3 else None
    if project is not None and (project / "capa-project.toml").is_file():
        return project / "cache"
    return None
