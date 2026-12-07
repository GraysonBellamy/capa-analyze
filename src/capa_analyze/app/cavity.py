"""A run's cavity bands as the Cavity page, ``capa-analyze ir cavity`` and
``Result.cavity()`` read them: from the revision only, never fitting.

```python
report = result.cavity()
report.geometry["r0_px"], report.geometry["bore_mm"]
report.checks                 # each gate: name, value, limit, passed, not_judged
report.series                 # polars: time_s, covered, wall_one_level_k, ...
report.medians()              # run medians of each surface, K
```
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.pipeline.inputs import read_band_table
from capa_analyze.pipeline.process import (
    CAMERA_BAND_TABLE,
    CAVITY_FIT_FILE,
    CAVITY_JSON,
    PRODUCT_CAVITY,
    PRODUCT_TSURR,
)
from capa_analyze.pipeline.revision import Revision

SURFACES = (
    ("wall_one_level", "Insulation bore wall, one level"),
    ("wall_top", "Insulation bore wall, top"),
    ("wall_bottom", "Insulation bore wall, bottom"),
    ("ring_underside_inner", "Insulation underside, inner edge"),
    ("ring_underside_outer", "Insulation underside, outer edge"),
    ("holder_bore_top", "Pedestal bore wall, top"),
    ("holder_bore_bottom", "Pedestal bore wall, bottom"),
    ("holder_underside_inner", "Pedestal underside, inner edge"),
    ("holder_underside_outer", "Pedestal underside, outer edge"),
    ("beyond", "Beyond pedestal"),
    ("anchor", "Anchor ring"),
    ("face_edge", "Painted face, at bore edge"),
)
"""Each reported surface's column stem and its label."""

CHECK_LABELS = {
    "holder_edge": "Pedestal outer edge against rig entry",
    "r0_scan": "Residual's minimum against bore top edge",
    "r0_scan_flat": "Residual's change over ±0.2 px",
    "wall_split": "One-level bore wall: top edge apart",
    "wall_residual": "One-level bore wall: residual ratio",
    "slant": "Free slant against camera's",
    "residual": "Residual against painted face signal",
}

NOT_PROCESSED = (
    "This result has no cavity bands: the run was processed before the cavity stage "
    "existed. Process it again."
)


@dataclass(frozen=True)
class CavityReport:
    """The cavity bands of one revision.

    Attributes:
        run_id: The run.
        rev_id: The revision.
        ran: Whether the stage fitted the run.
        why_not: Why not, when it did not.
        record: ``cavity.json``: geometry, fits, checks, holder edge, settings, keys.
        series: ``product_cavity.parquet``, or None.
        has_images: Whether the revision holds the fit's images.
        has_band_table: Whether it holds the camera-band table.
        tsurr: ``product_tsurr.parquet`` (the back boundary's T_surr, coupon runs), or None.
    """

    run_id: str
    rev_id: str
    ran: bool
    why_not: str | None
    record: dict[str, Any]
    series: pl.DataFrame | None
    has_images: bool
    has_band_table: bool
    _revision: Revision = field(repr=False, compare=False)
    tsurr: pl.DataFrame | None = None

    @property
    def geometry(self) -> dict[str, Any]:
        """The production geometry: ``r0_px``, ``bore_mm``, centres, slant, anchor."""
        return dict(self.record.get("geometry", {}))

    @property
    def background_provider(self) -> str:
        """The reflected background the result used (``camera_bands``, ``band_table``, ...)."""
        return str(self._revision_background().get("provider", ""))

    @property
    def background_in_use(self) -> str:
        """Which reflected background the result used, in words, and why when its
        camera bands could not be used."""
        facts = self._revision_background()
        provider = str(facts.get("provider", "")).replace("_", " ")
        refused = facts.get("camera_bands_refused")
        return f"{provider} (camera bands not used: {refused})" if refused else provider

    def _revision_background(self) -> dict[str, Any]:
        return self._revision.background

    @property
    def checks(self) -> list[dict[str, Any]]:
        """Each gate: ``name``, ``value``, ``limit``, ``passed``, ``code``, ``unit``,
        ``not_judged`` (why it could not be judged, or empty)."""
        return list(self.record.get("checks", []))

    @property
    def holder(self) -> dict[str, Any]:
        """The holder's outer edge: centre, radius, its expected radius."""
        return dict(self.record.get("holder", {}))

    @property
    def r0_scan(self) -> dict[str, Any]:
        """The residual against ``r0``: ``r0_px``, ``rms``, ``minimum_px``."""
        return dict(self.record.get("r0_scan", {}))

    @property
    def fits(self) -> dict[str, Any]:
        """Each fit's geometry and residual."""
        return dict(self.record.get("fits", {}))

    @cached_property
    def images(self) -> dict[str, NDArray[Any]]:
        """``fit``, ``cold``, ``model``, ``residual`` and ``mask`` over the fit's window."""
        if not self.has_images:
            return {}
        return self._revision.arrays(CAVITY_FIT_FILE)

    @cached_property
    def band_table(self) -> Any:
        """The run's camera-band table (:class:`~capa_analyze.methods.radiometry.background.BandTable`), or None."""
        if not self.has_band_table:
            return None
        return read_band_table(self._revision.path / CAMERA_BAND_TABLE)

    def medians(self) -> dict[str, float]:
        """Each surface's median over the covered rows, K."""
        if self.series is None:
            return {}
        rows = self.series.filter(pl.col("covered"))
        out = {}
        for stem, _ in SURFACES:
            col = f"{stem}_k"
            if col in rows.columns and rows.height:
                values = rows[col].to_numpy().astype(float)
                finite = values[np.isfinite(values)]
                if finite.size:
                    out[stem] = float(np.median(finite))
        return out

    def to_dict(self) -> dict[str, Any]:
        """Plain form for ``--json``."""
        return {
            "run_id": self.run_id,
            "rev_id": self.rev_id,
            "ran": self.ran,
            "why_not": self.why_not,
            "geometry": self.geometry,
            "holder": self.holder,
            "checks": self.checks,
            "medians_k": self.medians(),
            "rows": None if self.series is None else self.series.height,
            "keys": self.record.get("keys", {}),
        }

    def lines(self) -> list[str]:
        """The report as text, one line each."""
        if not self.ran:
            return [f"{self.run_id}: no cavity bands. {self.why_not}"]
        g = self.geometry
        out = [
            f"{self.run_id} ({self.rev_id})",
            f"  insulation bore top edge r0 {g['r0_px']:.3f} px (bore Ø {g['bore_mm']:.2f} mm); "
            f"face centre ({g['c_face_px'][0]:.2f}, {g['c_face_px'][1]:.2f}), pedestal "
            f"({g['c_holder_px'][0]:.2f}, {g['c_holder_px'][1]:.2f})",
        ]
        if g.get("slant_px_per_m") is not None:
            s = g["slant_px_per_m"]
            out.append(f"  slant ({s[0] * 1e-3:+.4f}, {s[1] * 1e-3:+.4f}) px per mm of depth")
        if g.get("r_anchor_px") is not None:
            out.append(f"  anchor inner edge {g['r_anchor_px']:.3f} px")
        if self.background_in_use:
            out.append(f"  background in use: {self.background_in_use}")
        out.append("  checks:")
        for c in self.checks:
            label = CHECK_LABELS.get(c["name"], c["name"])
            mark = "pass" if c["passed"] else "FAIL"
            if c.get("not_judged"):
                mark = f"not judged: {c['not_judged']}"
            out.append(
                f"    {label:40s} {c['value']:10.4f} (limit {c['limit']:g} {c['unit']}) {mark}"
            )
        med = self.medians()
        if med:
            out.append("  run medians (covered rows):")
            for stem, label in SURFACES:
                if stem in med:
                    out.append(f"    {label:34s} {med[stem] - 273.15:7.1f} °C")
        return out


def has_cavity(revision: Revision) -> bool:
    """Whether a revision holds the cavity stage's record."""
    return CAVITY_JSON in revision.manifest.get("files", {})


def cavity_report(revision: Revision) -> CavityReport:
    """The cavity bands of a revision.

    Raises:
        CapaAnalyzeError: The revision was made before the cavity stage existed.
    """
    files = revision.manifest.get("files", {})
    if CAVITY_JSON not in files:
        raise CapaAnalyzeError(NOT_PROCESSED)
    record = dict(revision.json(CAVITY_JSON))
    series = revision.table(PRODUCT_CAVITY) if PRODUCT_CAVITY in files else None
    return CavityReport(
        run_id=revision.run.run_id,
        rev_id=revision.rev_id,
        ran=bool(record.get("ran")),
        why_not=record.get("why_not"),
        record=record,
        series=series,
        has_images=CAVITY_FIT_FILE in files,
        has_band_table=CAMERA_BAND_TABLE in files,
        tsurr=revision.table(PRODUCT_TSURR) if PRODUCT_TSURR in files else None,
        _revision=revision,
    )


__all__ = [
    "CHECK_LABELS",
    "NOT_PROCESSED",
    "SURFACES",
    "CavityReport",
    "cavity_report",
    "has_cavity",
]
