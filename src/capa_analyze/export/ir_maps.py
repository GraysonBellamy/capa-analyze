"""Detailed IR exports: object-temperature maps and radial profiles.

| File | Content |
|---|---|
| ``<run_id>_ir_map_<label>_<t>s.csv`` | the map: one line per image row, one value per pixel, K with 2 decimals, ``nan`` where the inversion has no answer; no header |
| ``<run_id>_ir_map_<label>_<t>s.png`` | the same map with a colour bar and the region outlined |
| ``<run_id>_ir_radial.csv`` | the mean temperature in rings of 1 px about the region's centre, one column per map, with the pixel count of each ring |

By default the maps are at four times of the exposure: its start, the peak
mass loss rate, the peak back-face temperature and its end (exposure seconds).
Each map is the timed frame whose clock row is the last at or before that
time, every pixel inverted with its own ε(T) and that frame's background
(:mod:`capa_analyze.pipeline.ir_images`), as the back-face temperature's pixel
temperatures are. Coordinates are the IR file's
pixels (320 × 240, an upsample of the camera's 160 × 120).

A clip of raw frames as ``.csq`` or HDF5 is :mod:`capa_analyze.export.ir_clip`
(``capa-analyze ir clip``).
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from capa_analyze.bundle import Run
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.core.geometry import EllipseRoi
from capa_analyze.export.files import prepare, project_cache, write_csv, write_sidecar
from capa_analyze.methods.roi.ellipse import ellipse_outline
from capa_analyze.pipeline.ir_images import pixel_retrieval
from capa_analyze.pipeline.process import PRODUCT, SUMMARY
from capa_analyze.pipeline.recipe import Recipe
from capa_analyze.pipeline.revision import Revision
from capa_analyze.pipeline.sources import open_ir
from capa_analyze.plotting.figures import save, style, temperature_map


def default_times(summary: dict[str, object]) -> list[tuple[str, float]]:
    """``(label, exposure seconds)``: start, peak MLR, peak temperature, end (when known)."""
    out = [("start", 0.0)]
    for label, key in (
        ("peak_mlr", "peak_mlr_time_s"),
        ("peak_temperature", "peak_back_temperature_time_s"),
        ("end", "exposure_duration_s"),
    ):
        value = summary.get(key)
        if isinstance(value, (int, float)) and math.isfinite(value):
            out.append((label, float(value)))
    return out


def radial_profile(
    image: NDArray[np.floating], cx: float, cy: float, r_max: float, step: float = 1.0
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64]]:
    """Mean of the finite pixels in rings about ``(cx, cy)``: ring centres, means, counts."""
    h, w = image.shape
    y, x = np.mgrid[0:h, 0:w]
    r = np.hypot(x - cx, y - cy)
    edges = np.arange(0.0, r_max + step, step)
    which = np.digitize(r, edges) - 1
    finite = np.isfinite(image)
    n_bins = edges.size - 1
    sums = np.bincount(which[finite].ravel(), weights=image[finite].ravel(), minlength=n_bins + 1)
    counts = np.bincount(which[finite].ravel(), minlength=n_bins + 1)
    sums, counts = sums[:n_bins], counts[:n_bins]
    with np.errstate(invalid="ignore", divide="ignore"):
        means = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    return (edges[:-1] + step / 2.0), means, counts.astype(np.int64)


def export_ir(
    run: Run | None,
    revision: Revision,
    folder: Path,
    times: Sequence[tuple[str, float]] | None = None,
) -> list[Path]:
    """Write object-temperature maps and the radial profile of a run's revision.

    Args:
        run: The open run (the maps read its IR file).
        revision: The run's revision with a back-face temperature.
        folder: Where to write.
        times: ``(label, exposure seconds)`` of the maps; :func:`default_times` by default.

    Raises:
        CapaAnalyzeError: No run, or a revision without a back-face temperature or region.
    """
    if run is None:
        raise CapaAnalyzeError("The IR maps read the bundle's IR file; open the run.")
    if PRODUCT not in revision.manifest.get("files", {}):
        raise CapaAnalyzeError(f"Revision {revision.rev_id} has no IR frames; process the run.")
    summary = revision.json(SUMMARY)
    region = (summary.get("region") or {}).get("roi")
    if region is None:
        raise CapaAnalyzeError(f"Revision {revision.rev_id} has no region of interest.")
    roi = EllipseRoi(**region)
    common = prepare(run, revision, folder)
    retrieval = pixel_retrieval(run, revision)
    table = revision.table(PRODUCT).sort("time_s")
    t = table["time_s"].to_numpy()
    chosen = list(times) if times is not None else default_times(summary)
    camera = Recipe.from_toml(revision.text("recipe.resolved.toml")).ir.camera
    run_id = revision.run.run_id
    written: list[Path] = []
    radial: dict[str, NDArray[np.float64]] = {}
    r_max = 1.25 * max(roi.a, roi.b)
    rings = counts = None
    source = open_ir(run, camera, project_cache(revision))
    try:
        with style():
            for label, at in chosen:
                k = max(int(np.searchsorted(t, at, side="right")) - 1, 0)
                row = table.row(k, named=True)
                image, _ = retrieval.own_emissivity(
                    source.counts(int(row["frame"])), float(row["background_k"])
                )
                stem = f"{run_id}_ir_map_{label}_{at:.0f}s"
                csv = folder / f"{stem}.csv"
                tmp = csv.with_name(csv.name + ".partial")
                np.savetxt(tmp, image, fmt="%.2f", delimiter=",")
                os.replace(tmp, csv)
                facts = {
                    **common,
                    "format": "ir",
                    "map": label,
                    "requested_time_s": at,
                    "frame": int(row["frame"]),
                    "frame_time_s": float(row["time_s"]),
                    "emissivity": "each pixel's own, from the emissivity curve",
                    "background_k": float(row["background_k"]),
                }
                written += [csv, write_sidecar(csv, facts, image.shape[0])]
                title = f"{run_id}: {label.replace('_', ' ')}, {float(row['time_s']):.2f} s"
                fig = temperature_map(image, title, outline=ellipse_outline(roi))
                png = save(fig, folder / f"{stem}.png", {"Title": title, "Source": revision.rev_id})
                written += [png, write_sidecar(png, facts)]
                rings, means, counts = radial_profile(image, roi.cx, roi.cy, r_max)
                radial[f"T {label} {float(row['time_s']):.2f} s (K)"] = means
    finally:
        source.close()
    if rings is not None and counts is not None:
        profile = pl.DataFrame(
            {"Radius (px)": rings, "Pixels": counts, **radial},
        )
        written += write_csv(
            profile,
            folder / f"{run_id}_ir_radial.csv",
            {
                **common,
                "format": "ir",
                "centre_px": [roi.cx, roi.cy],
                "ring_px": 1.0,
                "maps": [label for label, _ in chosen],
            },
        )
    return written


__all__ = ["default_times", "export_ir", "radial_profile"]
