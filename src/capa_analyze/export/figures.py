"""The plots as files: PDF and PNG in the paper style (``capa_analyze.plotting``).

| Item | Files |
|---|---|
| ``plots`` of a run | ``<run_id>_mass``, ``<run_id>_mlr``, and with a temperature ``<run_id>_tc``: the curve with its band (95 % for mass and MLR, ±1 σ for temperature) |
| ``plots`` of a group | production's ``mass_avg``, ``mlr_avg`` and ``tc_avg``: every run in grey, the mean, the band of ``replicates.band`` standard errors |

Each file names its revision in its own metadata (PDF document information,
PNG text) and in a ``.provenance.json`` beside it. Needs matplotlib (the
``plots`` extra).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from capa_analyze.bundle import Run
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.export.files import prepare, write_sidecar
from capa_analyze.export.group import file_stem, prepare_group
from capa_analyze.pipeline.group import PRODUCT_AVG
from capa_analyze.pipeline.process import PRODUCT_1S
from capa_analyze.pipeline.recipe import Recipe
from capa_analyze.pipeline.revision import Revision
from capa_analyze.plotting.figures import (
    QUANTITIES,
    GroupPanel,
    RunPanel,
    Series,
    figure,
    group_title,
    save,
    style,
)

if TYPE_CHECKING:
    from matplotlib.figure import Figure

FORMATS = ("pdf", "png")


def _write(
    figure: Figure, folder: Path, stem: str, provenance: dict[str, Any], what: str
) -> list[Path]:
    meta = {
        "Title": what,
        "Subject": f"capa-analyze revision {provenance['revision']}",
        "Keywords": str(provenance.get("group") or provenance.get("run", {}).get("run_id")),
    }
    written = []
    for fmt in FORMATS:
        path = save(figure, folder / f"{stem}.{fmt}", meta)
        written += [path, write_sidecar(path, {**provenance, "format": "figures", "figure": what})]
    return written


def run_panels(product: pl.DataFrame, run_id: str) -> list[tuple[RunPanel, str]]:
    """A run's mass, MLR and (when it has one) temperature panels from its 1 s product."""
    t = product["time_s"].to_numpy()

    def col(name: str) -> np.ndarray:
        return product[name].to_numpy().astype(float)

    panels = [
        (
            RunPanel(
                "mass",
                t,
                col("mass_g"),
                col("mass_lower_g"),
                col("mass_upper_g"),
                run_id,
                "95 % band",
            ),
            "mass",
        ),
        (
            RunPanel("mlr", t, col("mlr"), col("mlr_p2_5"), col("mlr_p97_5"), run_id, "95 % band"),
            "mlr",
        ),
    ]
    tc = col("tc_back_1_k")
    if np.isfinite(tc).any():
        sigma = col("tc_back_1_sigma_k")
        panels.append(
            (RunPanel("tc", t, tc, tc - sigma, tc + sigma, run_id, r"$\pm 1\sigma$"), "tc")
        )
    return panels


GROUP_COLUMNS = {
    "tc": ("tc_back_1_k", "tc_combined_se_k"),
    "mlr": ("mlr", "mlr_sem"),
    "mass": ("mass_g", "mass_g_sem"),
}
"""Quantity: the average's mean column and the standard error of its band."""


def group_panels(revision: Revision, members: Sequence[Revision]) -> list[tuple[GroupPanel, str]]:
    """A group's ``tc``, ``mlr`` and ``mass`` panels (production's order)."""
    k = Recipe.from_toml(revision.text("recipe.resolved.toml")).replicates.band
    average = revision.table(PRODUCT_AVG)
    t = average["time_s"].to_numpy()
    products = [m.table(PRODUCT_1S) for m in sorted(members, key=lambda m: m.run.run_id)]
    panels = []
    for quantity, (value, se) in GROUP_COLUMNS.items():
        runs = [Series(p["time_s"].to_numpy(), p[value].to_numpy().astype(float)) for p in products]
        mean = average[value].to_numpy().astype(float)
        band = average[se].to_numpy().astype(float)
        panels.append((GroupPanel(quantity, runs, t, mean, band, k), quantity))
    return panels


def export_run_figures(run: Run | None, revision: Revision, folder: Path) -> list[Path]:
    """Write a run's mass, MLR and (when it has one) temperature figures."""
    if PRODUCT_1S not in revision.manifest.get("files", {}):
        raise CapaAnalyzeError(f"Revision {revision.rev_id} has no 1 s product; process the run.")
    common = prepare(run, revision, folder)
    run_id = revision.run.run_id
    written: list[Path] = []
    with style():
        for panel, quantity in run_panels(revision.table(PRODUCT_1S), run_id):
            written += _write(
                figure(panel, run_id),
                folder,
                f"{run_id}_{quantity}",
                common,
                f"{run_id} {quantity}",
            )
    return written


def export_group_figures(
    revision: Revision, members: Sequence[Revision], folder: Path
) -> list[Path]:
    """Write production's ``mass_avg``, ``mlr_avg`` and ``tc_avg`` for a group.

    Raises:
        CapaAnalyzeError: The member revisions are not given (they draw the grey curves).
    """
    common = prepare_group(revision, members, folder)
    if not members:
        raise CapaAnalyzeError("The group figures draw every run: give the member revisions.")
    group_id = revision.group_id
    assert group_id is not None
    title = group_title(group_id)
    written: list[Path] = []
    with style():
        for panel, quantity in group_panels(revision, members):
            stem = QUANTITIES[quantity][1]
            written += _write(
                figure(panel, title), folder, stem, common, f"{file_stem(group_id)} {stem}"
            )
    return written


__all__ = [
    "FORMATS",
    "export_group_figures",
    "export_run_figures",
    "group_panels",
    "run_panels",
]
