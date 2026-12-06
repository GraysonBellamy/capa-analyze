"""The back boundary's surroundings temperature, exported for an inverse model.

The revision's ``product_tsurr.parquet`` as ``<run>_tsurr.csv``, one row per
second from the exposure's start, with its provenance beside it: the receivers'
view factors of the cavity's bands and the range's definition
(``docs/reference/cavity-bands.md``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.export.files import write_csv
from capa_analyze.pipeline.process import CAVITY_JSON, PRODUCT_TSURR
from capa_analyze.pipeline.revision import Revision

MISSING = (
    "This result has no back boundary T_surr: it is made on coupon runs whose cavity bands "
    "stage ran (ir.cavity.tsurr), or the run was processed before it existed. Process the run "
    "again."
)


def has_tsurr(revision: Revision) -> bool:
    """Whether the revision holds the run's T_surr."""
    return PRODUCT_TSURR in revision.manifest.get("files", {})


def tsurr_file(run_id: str) -> str:
    """The exported table's file name."""
    return f"{run_id}_tsurr.csv"


def export_tsurr(revision: Revision, folder: Path, common: dict[str, Any]) -> list[Path]:
    """Write the run's T_surr as a CSV into ``folder``, with its provenance.

    Raises:
        CapaAnalyzeError: The revision has no T_surr.
    """
    if not has_tsurr(revision):
        raise CapaAnalyzeError(MISSING)
    folder.mkdir(parents=True, exist_ok=True)
    table = revision.table(PRODUCT_TSURR)
    table = table.with_columns(table["covered"].cast(int))
    facts = revision.json(CAVITY_JSON).get("tsurr", {})
    provenance = {
        **common,
        "format": "csv",
        "table": "tsurr",
        "receiver": facts.get("receiver"),
        "view_factors": facts.get("view_factors"),
        "bore_disc_view_factors": facts.get("bore_disc_view_factors"),
        "range": facts.get("range"),
        "ring_board": facts.get("ring_board"),
        "ring_board_source": facts.get("ring_board_source"),
        "paint_exchange_eps": facts.get("paint_exchange_eps"),
        "definitions": "https://analyze.graysonbellamy.dev/reference/cavity-bands/",
    }
    return write_csv(table, folder / tsurr_file(revision.run.run_id), provenance)


__all__ = ["MISSING", "export_tsurr", "has_tsurr", "tsurr_file"]
