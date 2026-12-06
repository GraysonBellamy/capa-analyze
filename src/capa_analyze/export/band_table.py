"""The run's camera-band table, exported in the band-table format.

The revision's ``band_table_camera.npz`` copied as ``<run>_band_table.npz``,
so it can be imported into another project or read by the research code
(``docs/reference/band-table.md``), with its provenance beside it.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.export.files import write_sidecar
from capa_analyze.pipeline.process import CAMERA_BAND_TABLE
from capa_analyze.pipeline.revision import Revision

MISSING = (
    "This result has no camera-band table: the cavity bands stage did not fit the run, or "
    "the run was processed before it existed. Process the run again."
)


def has_band_table(revision: Revision) -> bool:
    """Whether the revision holds the run's camera-band table."""
    return CAMERA_BAND_TABLE in revision.manifest.get("files", {})


def band_table_file(run_id: str) -> str:
    """The exported table's file name."""
    return f"{run_id}_band_table.npz"


def export_band_table(revision: Revision, folder: Path, common: dict[str, Any]) -> list[Path]:
    """Copy the camera-band table into ``folder``, with its provenance.

    Raises:
        CapaAnalyzeError: The revision has no camera-band table.
    """
    if not has_band_table(revision):
        raise CapaAnalyzeError(MISSING)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / band_table_file(revision.run.run_id)
    tmp = target.with_name(target.name + ".partial")
    shutil.copyfile(revision.path / CAMERA_BAND_TABLE, tmp)
    os.replace(tmp, target)
    facts = {
        **common,
        "format": "npz",
        "table": "band_table",
        "source": f"revision {revision.rev_id}, {CAMERA_BAND_TABLE}",
        "definitions": "https://analyze.graysonbellamy.dev/reference/band-table/",
    }
    return [target, write_sidecar(target, facts)]


__all__ = ["MISSING", "band_table_file", "export_band_table", "has_band_table"]
