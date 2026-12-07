"""The cavity bands stage: the cavity under the face, fitted once per run, and
each surface's in-band radiance through the run.

```
stretches ─► pass A: mean images of the fit and cold stretches ─► holder: the run's scale (gate)
          ─► fit: wall top and bottom ─► r0 scan (─► one-level and free-slant checks)  keyed: cavity_fit
          ─► pass B: every timed frame once, 1 s bins over the fit's mask, levels      keyed: cavity_series
```

- **Stretches.** The fit stretch is hot and steady: a slug run's hottest hold,
  its last ``fit_seconds``; a coupon run's last ``fit_seconds`` of exposure (an
  early image of a coupon heated unevenly through the wood cannot place the
  opening, so the geometry is fitted at the end and held for the run). The cold
  stretch is the baseline or cold window, else the minute before exposure.
- **Pass A.** The mean counts of each stretch; frames with a pixel at the
  camera's raw limits near the cavity are left out.
- **Holder.** On warm minus cold, the steepest fall in the mirror's clean
  sectors gives the holder's outer edge. The camera moves and is refocused a
  little between sessions, so the edge's radius against the rig entry's gives
  the run's own image scale, and the whole cavity is placed with it. An edge
  further off than such moves (the gate) means another setup; without an edge
  the stage does not run. The holder bore's visible corner is measured too, as
  a second circle that should follow the same scale (shown, not gated: where its
  steepest fall sits depends on the holder's temperatures by about ±0.2 px).
- **Fit.** The image model (``methods.cavity``) with the wall top and bottom:
  the opening, the face centre and the opening's 2θ and 3θ terms, fitted again
  on the pixels about the first result; then the residual against ``r0`` (its
  minimum must sit on the fit) and, with ``check_fits``, the wall one level (a
  steep wall reads inside and worse) and the slant free (it must agree with the
  camera's). The checks are judged on every processing, from the stored fits.
- **Failures.** A failure inside the stage stops processing only when the
  background is ``camera_bands`` (``pipeline.ir``); otherwise it is a warning.
- **Pass B.** Every timed frame once: each 1 s bin's mean over the fit's mask,
  multiplied by the model's pseudo-inverse with the geometry held, for the wall
  one level and top and bottom. Only the levels are kept.

The stage changes no number of the back-face temperature unless the reflected
background is ``camera_bands`` (``pipeline.ir``). Lengths in the image model are
metres; the registry's are mm.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from capa_analyze.bundle import Run
from capa_analyze.core.errors import CapaAnalyzeError, JobCancelledError
from capa_analyze.core.geometry import EllipseRoi
from capa_analyze.core.quality import QaCode, QaItem, Severity
from capa_analyze.instrument.models import RigEntry
from capa_analyze.ir.sources import FrameSource
from capa_analyze.methods.cavity.edges import Circle, holder_circle, side_azimuths
from capa_analyze.methods.cavity.fit import (
    SECTORS,
    TIES,
    FitResult,
    GeometryFit,
    Ties,
    default_mask,
)
from capa_analyze.methods.cavity.geometry import (
    CameraGeometry,
    CavityDims,
    CavitySetup,
    in_sectors,
)
from capa_analyze.methods.cavity.image_model import Geometry, Term, Window
from capa_analyze.methods.cavity.series import Projector, projector, sensitivity
from capa_analyze.methods.cavity.viewfactors import (
    BAND_COUNTS,
    cavity_bands,
    receiver_rows,
    region_weights,
)
from capa_analyze.methods.radiometry import planck
from capa_analyze.methods.radiometry.background import BandTable
from capa_analyze.pipeline.products import (
    CAVITY_FIT,
    CAVITY_SERIES,
    ProductStore,
    product_key,
)
from capa_analyze.pipeline.recipe import CavityRecipe

STAGE = "ir"
CAVITY_VERSION = 11
"""Code version in the cavity keys; raise it when a change moves any cavity number."""
MM = 1e-3
NS = 1_000_000_000
US = 1_000_000

Array = NDArray[np.float64]
Say = Callable[[int, int, str], None]

WINDOW_PX = (200, 220)
"""Width and height of the fit's window round the holder, px."""
HOLDER_RADII_PX = (84.0, 106.0)
"""Span searched for the holder's outer edge along each ray, px."""
HOLDER_FOUND_RMS_PX = 0.5
"""The edge points of a real holder edge scatter about 0.1 px about their circle;
beyond this there is no edge to measure."""
HOLDER_FOUND_SHARE = 0.5
"""...and at least this share of the rays must keep their point."""
CORNER_SEARCH_PX = 2.5
"""Span searched each side of where the run's scale puts the holder bore's corner, px."""
SATURATION_MARGIN_PX = 6
"""Frames with a pixel at the raw limits this close round the window are left out."""
CLEAN_OVERLAP_DEG = 15.0
"""A sector counts for the holder's underside and beyond when at least this much
of it lies in the mirror's clean sectors; elsewhere they are barely seen."""
UNDERSIDES = ("holderunder", "beyond")
"""Surfaces reported from the clean sectors only."""
FLAT_SCAN_COUNTS = 1.0
"""A scan that changes the residual by less than this (counts) over ±0.2 px is flat."""
SCAN_HALF_PX = 0.2
"""Default half-width of the opening scan and span of the flatness check, px."""
SCAN_STEP_PX = 0.05
"""Step of the opening scan, px."""
SCAN_WIDEN_HALVES_PX = (0.6, 1.0)
"""Wider half-widths tried in turn when either side of the scan stays within
:data:`FLAT_SCAN_COUNTS` of the lowest, so flat valleys resolve both crossings."""
CHECK_FIT_EVALUATIONS = 150
"""A check fit stops after this many model evaluations (the main fit takes 20 to 35);
one that stops there has not converged and its check is not judged."""
STILL_PX = 1e-4
"""A check fit whose opening, centre and shape all moved less than this from where
it started (the main fit's result) did not move, and its check is not judged."""
BLOCK = 256
COLD_FALLBACK_S = 60.0
FACE_EDGE_TERMS: tuple[Term, ...] = ("a", "b", "e")
FACE_TERMS: tuple[Term, ...] = ("a", "b")
FORMS: dict[str, tuple[Term, ...]] = {"one_level": ("c",), "top_bottom": ("a", "b")}
"""The two wall forms the series solves."""


def _qa(code: QaCode, severity: Severity, message: str, **kw: Any) -> QaItem:
    return QaItem(code, severity, message, stage=STAGE, **kw)


def cavity_setup(rig: RigEntry) -> CavitySetup | None:
    """The image model's cavity and camera from the rig entry, or None without
    cavity facts."""
    c, v = rig.cavity, rig.camera_view
    if c is None or v is None:
        return None
    s = rig.image_scale
    dims = CavityDims(
        cup_depth=c.cup_depth_mm * MM,
        cup_floor_thickness=c.cup_floor_thickness_mm * MM,
        cup_floor_bore=c.cup_floor_bore_mm * MM,
        holder_bore=c.holder_bore_mm * MM,
        holder_bore_depth=c.holder_bore_depth_mm * MM,
        holder_od=c.holder_od_mm * MM,
        holder_outer_chamfer=c.holder_outer_chamfer_mm * MM,
        holder_corner_visible=c.holder_corner_visible_mm * MM,
        ring_bore_nominal=c.ring_bore_nominal_mm * MM,
        tube_bore=c.tube_bore_mm * MM,
        tube_length=c.tube_length_mm * MM,
        anchor_bore=c.anchor_bore_mm * MM,
        anchor_thickness=c.anchor_thickness_mm * MM,
    )
    camera = CameraGeometry(
        distance=s.camera_to_cup_top_mm * MM,
        ifov=s.ifov_rad,
        blur_sigma_px=v.blur_sigma_px,
        slant_px_per_m=(v.slant_px_per_mm[0] / MM, v.slant_px_per_mm[1] / MM),
        side_sectors_deg=v.side_sectors_deg,
    )
    return CavitySetup(dims, camera)


TIES_AT_K = 573.15
"""The ties' kelvin are turned into counts at the camera's slope here (300 °C)."""


def counts_per_k(response: dict[str, float], mirror_rho: float) -> float:
    """The camera's counts per kelvin of a surface's radiosity (emissivity 1) at
    :data:`TIES_AT_K`, seen through the mirror (the air's few per cent left out:
    it sets only how firmly the ties hold)."""
    lo = float(planck.signal(TIES_AT_K - 0.5, response))
    hi = float(planck.signal(TIES_AT_K + 0.5, response))
    return mirror_rho * (hi - lo)


def geometry_to_dict(geo: Geometry) -> dict[str, Any]:
    """A geometry's free values (its setup aside), for JSON."""
    return {
        "r0_px": geo.r0,
        "c_face_px": list(geo.c_face),
        "c_holder_px": list(geo.c_holder),
        "z_face_m": geo.z_face,
        "sigma_px": geo.sigma,
        "shape_px": list(geo.shape),
        "slant_px_per_m": None if geo.slant is None else list(geo.slant),
        "r_anchor_px": geo.r_anchor,
        "edge_px": geo.edge_px,
        "bore_mm": 2e3 * geo.bore_radius,
    }


def geometry_from_dict(setup: CavitySetup, d: dict[str, Any]) -> Geometry:
    """The inverse of :func:`geometry_to_dict`."""
    slant = d.get("slant_px_per_m")
    return Geometry(
        setup,
        float(d["r0_px"]),
        (float(d["c_face_px"][0]), float(d["c_face_px"][1])),
        (float(d["c_holder_px"][0]), float(d["c_holder_px"][1])),
        float(d["z_face_m"]),
        float(d["sigma_px"]),
        tuple(float(v) for v in d["shape_px"]),
        None if slant is None else (float(slant[0]), float(slant[1])),
        r_anchor=None if d.get("r_anchor_px") is None else float(d["r_anchor_px"]),
        edge_px=float(d["edge_px"]),
    )


@dataclass(frozen=True)
class Stretch:
    """A stretch of the run, exposure seconds ``[start_s, end_s)``."""

    name: str
    start_s: float
    end_s: float

    def to_dict(self) -> dict[str, Any]:
        """Key and provenance form."""
        return {"name": self.name, "start_s": self.start_s, "end_s": self.end_s}


@dataclass(frozen=True)
class Check:
    """One gate: its value, its limit and whether it passed."""

    name: str
    value: float
    limit: float
    passed: bool
    code: str
    unit: str = ""
    not_judged: str = ""
    """Why the check could not be judged (it then passes): for the residual against
    the opening's radius, ``flat`` or the fit's residual within a count of the lowest;
    for a check fit, ``did not move`` or ``did not converge``; empty when judged."""

    def __post_init__(self) -> None:
        # Plain types, so the record reads back as it was written (a numpy bool
        # would be stored as the text "False", which reads as true).
        raw: object = self.passed
        object.__setattr__(self, "passed", raw == "True" if isinstance(raw, str) else bool(raw))
        object.__setattr__(self, "value", float(self.value))
        object.__setattr__(self, "limit", float(self.limit))
        object.__setattr__(self, "code", str(self.code))
        object.__setattr__(self, "not_judged", str(self.not_judged))

    def to_dict(self) -> dict[str, Any]:
        """Plain form."""
        return dataclasses.asdict(self)


@dataclass
class CavityResult:
    """What the cavity bands stage found for one run.

    Attributes:
        ran: Whether the geometry was fitted.
        why_not: Why not, in words, when it was not.
        setup: The cavity and camera.
        geometry: The production geometry (wall top and bottom).
        checks: The gates.
        fits: Each fit's geometry and residual: ``top_bottom``, ``one_level``,
            ``free_slant``.
        r0_scan: Residual rms against ``r0``: ``r0_px``, ``rms``, ``minimum_px``.
        holder: The holder's outer edge.
        window: The fit's window.
        images: ``fit``, ``cold``, ``model``, ``residual`` and ``mask`` over the window.
        names: ``(surface, sector, term)`` of each series column, by wall form.
        series: One row per 1 s bin: ``time_s``, ``frames``, ``saturated``, the
            residual rms of each form, and every term's level by form (counts).
        face: How the face was placed (depth, thickness and its source).
        settings: The fit's settings.
        keys: Product keys.
        reused: Whether each product came from the store.
        qa: Findings.
        shift_inputs: The geometry's inputs whose shifts the series holds: by name,
            ``sigma`` (one standard uncertainty), ``unit`` and ``kind`` (how a draw
            takes it, :data:`SHIFT_KINDS`).
    """

    ran: bool
    why_not: str | None = None
    setup: CavitySetup | None = None
    geometry: Geometry | None = None
    checks: list[Check] = field(default_factory=list)
    fits: dict[str, dict[str, Any]] = field(default_factory=dict)
    r0_scan: dict[str, Any] = field(default_factory=dict)
    holder: dict[str, Any] = field(default_factory=dict)
    window: Window | None = None
    images: dict[str, NDArray[Any]] = field(default_factory=dict)
    names: dict[str, list[tuple[str, int, Term]]] = field(default_factory=dict)
    series: pl.DataFrame | None = None
    face: dict[str, Any] = field(default_factory=dict)
    settings: dict[str, Any] = field(default_factory=dict)
    keys: dict[str, str] = field(default_factory=dict)
    reused: dict[str, bool] = field(default_factory=dict)
    qa: list[QaItem] = field(default_factory=list)
    shift_inputs: dict[str, dict[str, Any]] = field(default_factory=dict)

    def check(self, name: str) -> Check | None:
        """A gate by name."""
        return next((c for c in self.checks if c.name == name), None)

    @property
    def blocking(self) -> list[Check]:
        """Failed gates that stop a camera-band background: the holder edge and an
        unfinished fit."""
        return [c for c in self.checks if not c.passed and c.name in ("holder_edge", "r0_scan")]

    def facts(self) -> dict[str, Any]:
        """Provenance: what ran, the geometry, the checks and the keys."""
        out: dict[str, Any] = {"ran": self.ran}
        if not self.ran:
            out["why_not"] = self.why_not
            return out
        assert self.geometry is not None
        out.update(
            {
                "geometry": geometry_to_dict(self.geometry),
                "circles": circles(self.geometry),
                "checks": [c.to_dict() for c in self.checks],
                "holder": self.holder,
                "window": list(self.window or ()),
                "face": self.face,
                "settings": self.settings,
                "keys": self.keys,
                "reused": self.reused,
                "shift_inputs": self.shift_inputs,
            }
        )
        return out


def circles(geo: Geometry) -> list[dict[str, Any]]:
    """The fitted edges as the image shows them: label, centre and radius, px."""
    d, cam = geo.setup.dims, geo.setup.camera
    out: list[dict[str, Any]] = []

    def add(label: str, centre: tuple[Any, Any], radius: float) -> None:
        out.append(
            {"label": label, "cx": float(centre[0]), "cy": float(centre[1]), "r_px": float(radius)}
        )

    add("Insulation bore top edge", geo.c_face, geo.r0)
    z25 = d.cup_depth
    add("Insulation bore bottom edge", geo.centre_ring(z25), cam.image_radius(geo.bore_radius, z25))
    add("Cup floor cutout", geo.centre_cup(z25), cam.image_radius(0.5 * d.cup_floor_bore, z25))
    add("Pedestal inner corner", geo.centre_cup(d.holder_underside), geo.setup.corner_px)
    add("Pedestal outer edge", geo.centre_cup(d.holder_edge_depth), geo.setup.holder_edge_px)
    if geo.r_anchor is not None:
        add("Anchor inner edge", geo.c_face, geo.r_anchor)
    return out


def clean_sectors(setup: CavitySetup) -> tuple[int, ...]:
    """The fit's 45° sectors that see the holder's underside and beyond cleanly:
    those with at least :data:`CLEAN_OVERLAP_DEG` inside the mirror's clean sectors."""
    out = []
    for k, (a, b) in enumerate(itertools.pairwise(SECTORS)):
        az = np.arange(a + 0.5, b, 1.0)
        if in_sectors(az, setup.camera.side_sectors_deg).sum() >= CLEAN_OVERLAP_DEG:
            out.append(k)
    return tuple(out)


def skipped(
    why: str, code: QaCode = QaCode.CAVITY_SKIPPED, severity: Severity = Severity.INFO
) -> CavityResult:
    """A result for a run the stage did not fit, with its QA item."""
    return CavityResult(ran=False, why_not=why, qa=[_qa(code, severity, why)])


# --- stretches ------------------------------------------------------------------------------


def _exposure_s(t_ns: int, span_us: tuple[int, int], anchor_us: int) -> float:
    return ((anchor_us + t_ns // 1000) - span_us[0]) / US


def _window_stretch(
    run: Run,
    name: str,
    instance: int,
    seconds: float | None,
    span_us: tuple[int, int],
    anchor_us: int,
) -> Stretch | None:
    for w in run.windows:
        if (
            w.name == name
            and w.instance == instance
            and w.start_ns is not None
            and w.end_ns is not None
        ):
            a = _exposure_s(int(w.start_ns), span_us, anchor_us)
            b = _exposure_s(int(w.end_ns), span_us, anchor_us)
            if seconds is not None:
                a = max(a, b - seconds)
            return Stretch(f"{name}#{instance + 1}", a, b)
    return None


def _parse_window(text: str) -> tuple[str, int]:
    name, _, k = text.partition("#")
    try:
        return name, int(k) - 1 if k else 0
    except ValueError as exc:
        raise CapaAnalyzeError(
            f"ir.cavity window {text!r} is not a method window such as 'hold#5'."
        ) from exc


def fit_stretch(
    run: Run,
    kind: str,
    setting: str | tuple[float, float],
    seconds: float,
    span_us: tuple[int, int],
    anchor_us: int,
    hottest: Callable[[list[Stretch]], Stretch],
) -> Stretch | None:
    """The stretch the geometry is fitted on (exposure seconds), or None.

    ``hottest`` picks the hottest of a slug run's holds.
    """
    if isinstance(setting, tuple):
        return Stretch("set", float(setting[0]), float(setting[1]))
    if setting != "auto":
        name, k = _parse_window(setting)
        return _window_stretch(run, name, k, seconds, span_us, anchor_us)
    if kind == "emissivity_slug":
        holds = [
            s
            for w in run.windows
            if w.name == "hold"
            and (s := _window_stretch(run, "hold", w.instance, seconds, span_us, anchor_us))
            is not None
        ]
        return hottest(holds) if holds else None
    end = (span_us[1] - span_us[0]) / US
    return Stretch("exposure end", max(0.0, end - seconds), end)


def cold_stretch(
    run: Run, setting: str | tuple[float, float], span_us: tuple[int, int], anchor_us: int
) -> Stretch:
    """The cold stretch: the baseline or cold window, else the minute before exposure."""
    if isinstance(setting, tuple):
        return Stretch("set", float(setting[0]), float(setting[1]))
    if setting != "auto":
        name, k = _parse_window(setting)
        found = _window_stretch(run, name, k, None, span_us, anchor_us)
        if found is None:
            raise CapaAnalyzeError(f"The run has no {setting} window for ir.cavity.cold_window.")
        return found
    for name in ("baseline", "cold"):
        found = _window_stretch(run, name, 0, None, span_us, anchor_us)
        if found is not None:
            return found
    return Stretch("before exposure", -COLD_FALLBACK_S, 0.0)


# --- pass A ---------------------------------------------------------------------------------


def _blocks(source: FrameSource, frames: NDArray[np.int64]) -> Iterator[NDArray[np.uint16]]:
    yield from source.blocks(frames, BLOCK)


def mean_images(
    source: FrameSource,
    frames: NDArray[np.int64],
    box: tuple[slice, slice],
    raw_limits: tuple[int, int] | None,
    cancelled: Callable[[], bool] | None,
) -> tuple[Array, int, int]:
    """The mean counts of ``frames`` (full frame), with frames that touch the raw
    limits inside ``box`` left out; also how many frames went in and out."""
    total = np.zeros(source.shape)
    used = 0
    dropped = 0
    for stack in _blocks(source, frames):
        if cancelled is not None and cancelled():
            raise JobCancelledError("cavity bands cancelled")
        ok = np.ones(len(stack), dtype=bool)
        if raw_limits is not None:
            sub = stack[:, box[0], box[1]]
            ok = ~((sub <= raw_limits[0]) | (sub >= raw_limits[1])).any(axis=(1, 2))
        total += stack[ok].sum(axis=0, dtype=np.float64)
        used += int(ok.sum())
        dropped += int((~ok).sum())
    return (total / used if used else np.full(source.shape, np.nan)), used, dropped


# --- the stage ------------------------------------------------------------------------------


@dataclass(frozen=True)
class FaceFacts:
    """How the face is placed: its depth below the cup's top, m (None when the
    run has no thickness), and the facts behind it."""

    depth_m: float | None
    facts: dict[str, Any]


@dataclass(frozen=True)
class HolderEdge:
    """Pass A, the holder's outer edge and its bore's corner.

    Attributes:
        hot: Mean counts of the fit stretch, full frame.
        cold: Mean counts of the cold stretch.
        circle: The outer edge's circle on hot minus cold.
        found: Whether it is an edge (its points sit tight about their circle).
        frames: Frames in the fit and cold means, and frames left out as saturated.
        scale: The run's image scale against the rig entry's: the edge's radius
            over the radius the entry predicts.
        corner: The holder bore's visible corner, searched where the run's scale
            puts it; None when there is no outer edge.
        corner_found: Whether the corner is an edge.
    """

    hot: Array
    cold: Array
    circle: Circle
    found: bool
    frames: dict[str, int]
    scale: float = 1.0
    corner: Circle | None = None
    corner_found: bool = False


def _found(circle: Circle) -> bool:
    return circle.rms <= HOLDER_FOUND_RMS_PX and circle.n >= HOLDER_FOUND_SHARE * len(circle.points)


def measure_holder(
    source: FrameSource,
    fit_frames: NDArray[np.int64],
    cold_frames: NDArray[np.int64],
    centre: tuple[float, float],
    setup: CavitySetup,
    cancelled: Callable[[], bool] | None = None,
) -> HolderEdge | None:
    """The mean images of the two stretches, and on their difference the holder's
    outer edge, searched about ``centre`` along rays in the mirror's clean sectors,
    the run's image scale from it, and the holder bore's corner where that scale
    puts it; None when every frame of a stretch touches the raw limits."""
    h, w = source.shape
    raw = source.header
    limits = (raw.raw_min, raw.raw_max) if raw is not None else None
    ww, wh = WINDOW_PX
    cx, cy = round(centre[0]), round(centre[1])
    m = SATURATION_MARGIN_PX
    box = (
        slice(max(cy - wh // 2 - m, 0), min(cy + wh // 2 + m, h)),
        slice(max(cx - ww // 2 - m, 0), min(cx + ww // 2 + m, w)),
    )
    hot, n_hot, sat_hot = mean_images(source, fit_frames, box, limits, cancelled)
    cold, n_cold, sat_cold = mean_images(source, cold_frames, box, limits, cancelled)
    if n_hot == 0 or n_cold == 0:
        return None
    rays = side_azimuths(setup.camera.side_sectors_deg)
    diff = hot - cold
    circle = holder_circle(diff, centre, HOLDER_RADII_PX, rays)
    found = _found(circle)
    frames = {"fit": n_hot, "cold": n_cold, "saturated_fit": sat_hot, "saturated_cold": sat_cold}
    if not found:
        return HolderEdge(hot, cold, circle, False, frames)
    scale = circle.radius / setup.holder_edge_px
    at = setup.corner_px * scale
    corner = holder_circle(
        diff, (circle.cx, circle.cy), (at - CORNER_SEARCH_PX, at + CORNER_SEARCH_PX), rays
    )
    return HolderEdge(hot, cold, circle, True, frames, scale, corner, _found(corner))


@dataclass(frozen=True)
class Plan:
    """What the stage fits for a run: its stretches and settings."""

    setup: CavitySetup
    kind: str
    coupon: bool
    anchor: str
    fit_stretch: Stretch
    cold_stretch: Stretch
    fit_frames: NDArray[np.int64]
    cold_frames: NDArray[np.int64]
    tolerance_px: float

    def settings(self, cav: CavityRecipe) -> dict[str, Any]:
        """Key and provenance form."""
        return {
            "fit_stretch": self.fit_stretch.to_dict(),
            "cold_stretch": self.cold_stretch.to_dict(),
            "kind": self.kind,
            "anchor": self.anchor,
            "subpixels": cav.subpixels,
            "check_fits": cav.check_fits,
            "fit_seconds": cav.fit_seconds,
        }


def plan_cavity(
    run: Run,
    cav: CavityRecipe,
    rig: RigEntry,
    source: FrameSource,
    frames: NDArray[np.int64],
    ts: Array,
    span_us: tuple[int, int],
    anchor_us: int,
    centre: tuple[float, float],
    face: FaceFacts,
) -> Plan | CavityResult:
    """The stage's plan for a run, or a skipped result saying why it does not apply."""
    if not cav.run:
        return skipped("The cavity bands stage is turned off (ir.cavity.run).")
    kind = run.kind
    if kind not in ("pyrolysis_test", "emissivity_slug") and not cav.force:
        words = "IR scale target" if kind == "ir_scale_target" else kind.replace("_", " ")
        return skipped(
            f"The cavity bands stage does not run on {words} runs (ir.cavity.force runs it anyway)."
        )
    setup = cavity_setup(rig)
    if setup is None or rig.camera_view is None:
        return skipped(
            "The rig entry for this run's date has no cavity facts ([cavity] and "
            "[camera_view]); the cavity bands stage did not run."
        )
    if face.depth_m is None:
        return skipped(
            "The run has no sample thickness (specimen profile, manifest or nominal), so the "
            "face cannot be placed. Set the thickness in the specimen database or the bundle's "
            "manifest, then process the run again; for a run without a coupon, turn the stage "
            "off instead (ir.cavity.run = false).",
            QaCode.CAVITY_THICKNESS_MISSING,
            Severity.WARNING,
        )
    coupon = kind != "emissivity_slug"
    anchor = cav.anchor if cav.anchor != "auto" else ("held" if coupon else "none")

    def frames_in(stretch: Stretch) -> NDArray[np.int64]:
        return frames[(ts >= stretch.start_s) & (ts < stretch.end_s)]

    def hottest(holds: list[Stretch]) -> Stretch:
        # The hold whose face reads brightest at its end, from a few frames each.
        best, level = holds[-1], -math.inf
        y, x = round(centre[1]), round(centre[0])
        for h in holds:
            sel = frames_in(Stretch(h.name, h.end_s - 10.0, h.end_s))[:8]
            if sel.size == 0:
                continue
            v = float(
                np.mean([source.counts(int(f))[y - 5 : y + 6, x - 5 : x + 6].mean() for f in sel])
            )
            if v > level:
                best, level = h, v
        return best

    fit_s = fit_stretch(run, kind, cav.fit_window, cav.fit_seconds, span_us, anchor_us, hottest)
    if fit_s is None:
        return skipped(f"The run has no {cav.fit_window} stretch to fit the cavity on.")
    cold_s = cold_stretch(run, cav.cold_window, span_us, anchor_us)
    fit_frames, cold_frames = frames_in(fit_s), frames_in(cold_s)
    if fit_frames.size == 0 or cold_frames.size == 0:
        empty = fit_s.name if fit_frames.size == 0 else cold_s.name
        return skipped(f"No IR frames in the {empty} stretch; the cavity bands stage did not run.")
    return Plan(
        setup,
        kind,
        coupon,
        anchor,
        fit_s,
        cold_s,
        fit_frames,
        cold_frames,
        rig.camera_view.holder_edge_tolerance_px,
    )


def fit_cavity(
    run: Run,
    cav: CavityRecipe,
    rig: RigEntry,
    rig_digest: str,
    source: FrameSource,
    frames: NDArray[np.int64],
    ts: Array,
    span_us: tuple[int, int],
    anchor_us: int,
    roi: EllipseRoi,
    face: FaceFacts,
    base_inputs: dict[str, Any],
    products: ProductStore | None,
    *,
    threads: int,
    say: Say,
    cancelled: Callable[[], bool] | None,
    ties: Ties = TIES,
) -> CavityResult:
    """The stage up to the fit and its checks (see :func:`run_cavity`), keyed."""
    plan = plan_cavity(
        run, cav, rig, source, frames, ts, span_us, anchor_us, (roi.cx, roi.cy), face
    )
    if isinstance(plan, CavityResult):
        return plan
    settings = plan.settings(cav)
    fit_inputs = {
        **base_inputs,
        "cavity": settings,
        "face": face.facts,
        "rig_sha256": rig_digest,
        "roi": roi.model_dump(),
        "ties": dataclasses.asdict(ties),
        "version": CAVITY_VERSION,
    }
    fit_key = product_key(CAVITY_FIT, fit_inputs)
    cached = products.get_arrays(CAVITY_FIT, fit_key) if products is not None else None
    if cached is not None:
        assert products is not None
        result = _from_product(plan.setup, cached, products.facts(CAVITY_FIT, fit_key)["result"])
        result.reused["cavity_fit"] = True
    else:
        result = _fit(
            plan, cav, source, roi, face, threads=threads, say=say, cancelled=cancelled, ties=ties
        )
        result.reused["cavity_fit"] = False
    if result.ran:
        # Judged on every processing, so changed limits take effect on a stored fit.
        result.checks = _checks(result, cav)
    if cached is None and products is not None and result.ran:
        products.put_arrays(
            CAVITY_FIT,
            fit_key,
            {k: np.asarray(v) for k, v in result.images.items()},
            {"inputs": fit_inputs, "result": _result_record(result)},
        )
    result.settings = settings
    result.face = face.facts
    if result.ran:
        result.keys["cavity_fit"] = fit_key
        result.qa.extend(_check_qa(result))
    return result


def run_cavity(
    run: Run,
    cav: CavityRecipe,
    rig: RigEntry,
    rig_digest: str,
    source: FrameSource,
    frames: NDArray[np.int64],
    ts: Array,
    span_us: tuple[int, int],
    anchor_us: int,
    roi: EllipseRoi,
    face: FaceFacts,
    base_inputs: dict[str, Any],
    products: ProductStore | None,
    *,
    threads: int,
    say: Say,
    cancelled: Callable[[], bool] | None,
    ties: Ties = TIES,
) -> CavityResult:
    """The cavity bands stage for one run (see the module's description).

    Args:
        run: The run.
        cav: The stage's settings (``ir.cavity``).
        rig: The rig entry (cavity, camera view, image scale).
        rig_digest: Its digest, for the keys.
        source: The IR frames.
        frames: Every timed frame, in order.
        ts: Their exposure times, s.
        span_us: The exposure window, epoch microseconds.
        anchor_us: The run clock's epoch anchor, microseconds.
        roi: The run's region (its centre starts the fit).
        face: The face's depth.
        base_inputs: The IR stage's key inputs (run, camera, frames).
        products: The run's keyed products, or None.
        threads: Threads for the fit's model evaluations.
        say: Progress.
        cancelled: Polled between steps; True stops the job.
        ties: How the fit holds weakly seen terms, with the camera's counts per
            kelvin (:func:`counts_per_k`).

    Returns:
        The result; ``ran`` is False, with a QA item saying why, when the stage did
        not fit the run.

    Raises:
        JobCancelledError: ``cancelled`` returned True.
    """
    result = fit_cavity(
        run,
        cav,
        rig,
        rig_digest,
        source,
        frames,
        ts,
        span_us,
        anchor_us,
        roi,
        face,
        base_inputs,
        products,
        threads=threads,
        say=say,
        cancelled=cancelled,
        ties=ties,
    )
    if not result.ran:
        return result
    assert result.geometry is not None and result.window is not None
    is_coupon_run = result.settings.get("kind") == "pyrolysis_test"
    coupon = result.geometry.r_anchor is not None or is_coupon_run
    sigmas = dict(rig.camera_view.sigmas) if rig.camera_view is not None else {}
    result.shift_inputs = geometry_inputs(result, sigmas, is_coupon_run)
    series_inputs = {
        "cavity_fit": result.keys["cavity_fit"],
        "frames_sha256": base_inputs["frames_sha256"],
        "step_s": cav.step_s,
        "shift_inputs": {k: v["sigma"] for k, v in result.shift_inputs.items()},
        "version": CAVITY_VERSION,
    }
    series_key = product_key(CAVITY_SERIES, series_inputs)
    table = products.get_table(CAVITY_SERIES, series_key) if products is not None else None
    projectors = series_projectors(result, coupon, cav.subpixels, ties)
    result.names = {form: list(p.names) for form, p in projectors.items()}
    result.reused["cavity_series"] = table is not None
    if table is None:
        say(0, 1, "Cavity bands: the geometry's shifts")
        shifts = shift_projectors(result, coupon, cav.subpixels, ties, projectors, threads)
        say(0, 1, "Cavity bands: reading the run")
        raw = source.header
        limits = (raw.raw_min, raw.raw_max) if raw is not None else None
        assert result.setup is not None
        table = series_pass(
            source,
            frames,
            ts,
            result.window,
            projectors,
            cav.step_s,
            limits,
            say=say,
            cancelled=cancelled,
            shifts=shifts,
            clean=clean_sectors(result.setup),
        )
        if products is not None:
            products.put_table(CAVITY_SERIES, series_key, table, {"inputs": series_inputs})
    result.series = table
    result.keys["cavity_series"] = series_key
    return result


def _start_geometry(
    setup: CavitySetup,
    centre: tuple[float, float],
    holder: Circle,
    z_face: float,
    anchor: str,
    coupon: bool,
) -> Geometry:
    cam = setup.camera
    r_anchor = setup.anchor_px(z_face) if coupon and anchor in ("held", "free") else None
    geo = Geometry(
        setup,
        1.0,
        centre,
        (holder.cx, holder.cy),
        z_face,
        cam.blur_sigma_px,
        slant=cam.slant_px_per_m,
        r_anchor=r_anchor,
    )
    # Start from the punched bore (the median of the fitted wood bores is 65.0 mm).
    bore = setup.dims.ring_bore_nominal
    return dataclasses.replace(geo, r0=cam.image_radius(0.5 * bore, geo.z_bore_top))


def _terms(coupon: bool, wall: tuple[Term, ...]) -> dict[str, tuple[Term, ...]]:
    terms: dict[str, tuple[Term, ...]] = {
        "bore": wall,
        "face": FACE_EDGE_TERMS if coupon else FACE_TERMS,
    }
    if coupon:
        terms["anchor"] = ("c",)
    return terms


def _fit(
    plan: Plan,
    cav: CavityRecipe,
    source: FrameSource,
    roi: EllipseRoi,
    face: FaceFacts,
    *,
    threads: int,
    say: Say,
    cancelled: Callable[[], bool] | None,
    ties: Ties,
) -> CavityResult:
    assert face.depth_m is not None
    coupon = plan.coupon
    h, w = source.shape
    ww, wh = WINDOW_PX
    say(0, 4, "Cavity bands: mean images")
    edge = measure_holder(
        source, plan.fit_frames, plan.cold_frames, (roi.cx, roi.cy), plan.setup, cancelled
    )
    if edge is None:
        return skipped(
            "Every frame of the fit or cold stretch touches the camera's raw limits; the "
            "cavity bands stage did not run."
        )
    holder = edge.circle
    say(1, 4, "Cavity bands: holder edge")
    if not edge.found:
        return skipped(
            f"No holder edge in the image (its points scatter {holder.rms:.2f} px about their "
            "circle; a real edge scatters about 0.1 px): the cavity cannot be placed, and the "
            "cavity bands stage did not run."
        )
    corner = edge.corner
    assert corner is not None
    # The camera moves and is refocused a little between sessions: the whole cavity
    # is placed with the run's own scale.
    setup = plan.setup.scaled(edge.scale)
    x0, y0 = round(holder.cx) - ww // 2, max(round(holder.cy) - wh // 2, 0)
    hh = min(wh, h - y0)
    if x0 < 0 or x0 + ww > w:
        return skipped(
            "The holder sits too near the frame's edge for the fit's window; the cavity bands "
            "stage did not run."
        )
    window: Window = (x0, y0, ww, hh)
    img = edge.hot[y0 : y0 + hh, x0 : x0 + ww]
    start = _start_geometry(setup, (roi.cx, roi.cy), holder, face.depth_m, plan.anchor, coupon)
    two = _terms(coupon, FORMS["top_bottom"])
    one = _terms(coupon, FORMS["one_level"])
    ss = cav.subpixels
    fit_anchor = plan.anchor == "free"
    with ThreadPoolExecutor(max(1, threads)) as ex:
        say(2, 4, "Cavity bands: fit 1 of 3")
        first = GeometryFit(img, window, start, two, ss=ss, fit_anchor=fit_anchor, ties=ties).run(
            executor=ex, cancelled=cancelled
        )
        # Fitted again on the pixels about the first fit, as the series' pixels
        # are drawn about the result, so the start does not choose the pixels.
        mask = default_mask(window, first.geometry.c_face, first.geometry.r0, setup)
        main = GeometryFit(
            img, window, first.geometry, two, mask, ss=ss, fit_anchor=fit_anchor, ties=ties
        )
        res = main.run(executor=ex, cancelled=cancelled)
        scan_r, scan_rms, scan_min = _scan_opening(
            main, res.geometry, executor=ex, cancelled=cancelled
        )
        clean = clean_sectors(setup)
        fits: dict[str, dict[str, Any]] = {"top_bottom": _fit_record(res, clean)}
        if cav.check_fits:
            say(3, 4, "Cavity bands: fit 2 of 3")
            r1 = GeometryFit(
                img, window, res.geometry, one, mask, ss=ss, fit_anchor=fit_anchor, ties=ties
            ).run(executor=ex, cancelled=cancelled, max_evaluations=CHECK_FIT_EVALUATIONS)
            fits["one_level"] = _fit_record(r1, clean)
            say(3, 4, "Cavity bands: fit 3 of 3")
            # As the slant was checked when it was measured: the wall one level.
            r2 = GeometryFit(
                img,
                window,
                res.geometry,
                one,
                mask,
                ss=ss,
                fit_anchor=fit_anchor,
                free_slant=True,
                ties=ties,
            ).run(executor=ex, cancelled=cancelled, max_evaluations=CHECK_FIT_EVALUATIONS)
            fits["free_slant"] = _fit_record(r2, clean)
    say(4, 4, "Cavity bands: checks")
    model = res.model()
    result = CavityResult(
        ran=True,
        setup=setup,
        geometry=res.geometry,
        fits=fits,
        r0_scan={"r0_px": scan_r.tolist(), "rms": scan_rms.tolist(), "minimum_px": scan_min},
        holder={
            "cx_px": holder.cx,
            "cy_px": holder.cy,
            "radius_px": holder.radius,
            "rms_px": holder.rms,
            "points": holder.n,
            "expected_px": plan.setup.holder_edge_px,
            "scale": edge.scale,
            "corner_px": corner.radius if edge.corner_found else None,
            "corner_expected_px": setup.corner_px,
            "corner_rms_px": corner.rms,
            "tolerance_px": plan.tolerance_px,
            **{f"frames_{k}": v for k, v in edge.frames.items()},
        },
        window=window,
        images={
            "fit": img,
            "cold": edge.cold[y0 : y0 + hh, x0 : x0 + ww],
            "model": model,
            "residual": np.where(main.mask, img - model, np.nan),
            "mask": main.mask,
        },
    )
    return result


def _fit_record(res: FitResult, clean: tuple[int, ...]) -> dict[str, Any]:
    vals: dict[str, list[float]] = {}
    for (surface, sector, term), c, k in zip(res.names, res.coef, res.keep, strict=True):
        if k and (surface not in UNDERSIDES or sector in clean):
            vals.setdefault(f"{surface}:{term}", []).append(float(c))
    return {
        "geometry": geometry_to_dict(res.geometry),
        "rms": res.rms,
        "penalty_rms": float(np.sqrt((res.penalty**2).sum() / max(res.residual.size, 1))),
        "nfev": res.nfev,
        "converged": res.converged,
        "err": res.err.tolist(),
        "levels": {key: float(np.median(v)) for key, v in vals.items()},
    }


def _not_judged(fit: dict[str, Any], main: dict[str, Any], slant_depth: float = 0.0) -> str:
    """Why a check fit cannot judge its check, or empty: it stopped at its
    evaluation limit, or it never moved from the main fit's result."""
    if not fit.get("converged", True):
        return "did not converge"
    a, b = fit["geometry"], main["geometry"]
    moved = [abs(a["r0_px"] - b["r0_px"])]
    moved += [abs(x - y) for x, y in zip(a["c_face_px"], b["c_face_px"], strict=True)]
    moved += [abs(x - y) for x, y in zip(a["shape_px"], b["shape_px"], strict=True)]
    if slant_depth and a["slant_px_per_m"] is not None and b["slant_px_per_m"] is not None:
        sa, sb = a["slant_px_per_m"], b["slant_px_per_m"]
        moved.append(math.hypot(sa[0] - sb[0], sa[1] - sb[1]) * slant_depth)
    if max(moved) < STILL_PX:
        return "did not move"
    return ""


def _scan_opening(
    fit: GeometryFit,
    geo: Geometry,
    *,
    executor: ThreadPoolExecutor | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> tuple[Array, Array, float]:
    """Scan the residual about ``geo.r0``; widen up to ±1.0 px until both sides of
    the lowest point rise more than :data:`FLAT_SCAN_COUNTS` above it."""
    rs, rms, r_min = fit.scan_r0(
        geo, half=SCAN_HALF_PX, step=SCAN_STEP_PX, executor=executor, cancelled=cancelled
    )
    for half in SCAN_WIDEN_HALVES_PX:
        i = int(np.argmin(rms))
        top = float(rms[i]) + FLAT_SCAN_COUNTS
        if bool((rms[:i] > top).any()) and bool((rms[i + 1 :] > top).any()):
            break
        rs, rms, r_min = fit.scan_r0(
            geo, half=half, step=SCAN_STEP_PX, executor=executor, cancelled=cancelled
        )
    return rs, rms, r_min


def scan_gap(r0_px: Array, rms: Array, r0: float) -> float:
    """How far the residual at the fitted opening ``r0`` sits above the scan's lowest,
    counts: the lowest of the parabola through the scan's three lowest points (or its
    lowest point), against the scan's point at the fit."""
    at = float(rms[int(np.argmin(np.abs(r0_px - r0)))])
    i = int(np.argmin(rms))
    if i == 0 or i == len(rms) - 1:
        return at - float(rms[i])
    a, b, c = (float(x) for x in rms[i - 1 : i + 2])
    den = a - 2.0 * b + c
    low = b - (a - c) ** 2 / (8.0 * den) if den > 0 else float(np.min(rms))
    return at - min(low, float(np.min(rms)))


def _checks(result: CavityResult, cav: CavityRecipe) -> list[Check]:
    assert result.setup is not None and result.geometry is not None
    lim = cav.checks
    geo = result.geometry
    main = result.fits["top_bottom"]
    out = []
    holder = result.holder
    off = abs(holder["radius_px"] - holder["expected_px"])
    tol = float(holder["tolerance_px"])
    out.append(Check("holder_edge", off, tol, off <= tol, QaCode.CAVITY_HOLDER_EDGE, "px"))
    scan = result.r0_scan
    r0_px = np.asarray(scan["r0_px"], dtype=float)
    rms = np.asarray(scan["rms"], dtype=float)
    core = np.abs(r0_px - geo.r0) <= SCAN_HALF_PX + 1e-6
    core_rms = rms[core] if core.any() else rms
    span = float(np.max(core_rms) - np.min(core_rms))
    off = abs(scan["minimum_px"] - geo.r0)
    above = scan_gap(r0_px, rms, geo.r0)
    # A flat scan cannot place its minimum (CAVITY_OPENING_LOOSE), and openings whose
    # residual differs by less than the recipe's counts the image cannot tell apart (on
    # wood the residual can hold a fit in a dip a few hundredths of a count deep on the
    # side of a shallow valley): either way the minimum's place is not held against the fit.
    why = ""
    if span < FLAT_SCAN_COUNTS:
        why = "flat"
    elif off > lim.r0_scan_px and above < lim.r0_scan_counts:
        why = f"the fit's residual is {above:.2f} counts above the lowest"
    out.append(
        Check(
            "r0_scan",
            off,
            lim.r0_scan_px,
            off <= lim.r0_scan_px or bool(why),
            QaCode.CAVITY_FIT_UNFINISHED,
            "px",
            why,
        )
    )
    out.append(
        Check(
            "r0_scan_flat",
            span,
            FLAT_SCAN_COUNTS,
            span >= FLAT_SCAN_COUNTS,
            QaCode.CAVITY_OPENING_LOOSE,
            "counts",
        )
    )
    if "one_level" in result.fits:
        r1 = result.fits["one_level"]
        why = _not_judged(r1, main)
        split = abs(r1["geometry"]["r0_px"] - geo.r0)
        ratio = r1["rms"] / main["rms"]
        out.append(
            Check(
                "wall_split",
                split,
                lim.wall_split_px,
                split <= lim.wall_split_px or bool(why),
                QaCode.CAVITY_WALL_STEEP,
                "px",
                why,
            )
        )
        out.append(
            Check(
                "wall_residual",
                ratio,
                lim.wall_residual_ratio,
                ratio <= lim.wall_residual_ratio or bool(why),
                QaCode.CAVITY_WALL_STEEP,
                "ratio",
                why,
            )
        )
    if "free_slant" in result.fits and geo.slant is not None:
        r2 = result.fits["free_slant"]
        s = r2["geometry"]["slant_px_per_m"]
        # The shift of the bore's bottom edge against the opening, over the ring's depth.
        depth = geo.setup.dims.cup_depth - geo.z_face
        why = _not_judged(r2, main, depth)
        d = math.hypot(s[0] - geo.slant[0], s[1] - geo.slant[1]) * depth
        out.append(
            Check(
                "slant",
                d,
                lim.slant_px,
                d <= lim.slant_px or bool(why),
                QaCode.CAVITY_SLANT,
                "px",
                why,
            )
        )
    levels = main["levels"]
    # The face's level at its edge: on wood runs its centre term is seen in a few sectors only.
    signal = levels.get("face:b", np.nan) - levels.get("beyond:c", np.nan)
    ratio = main["rms"] / signal if signal > 0 else math.inf
    out.append(
        Check(
            "residual",
            ratio,
            lim.residual_ratio,
            ratio <= lim.residual_ratio,
            QaCode.CAVITY_RESIDUAL,
            "ratio",
        )
    )
    return out


def _check_qa(result: CavityResult) -> list[QaItem]:
    """QA items for the gates that did not pass."""
    geo = result.geometry
    assert geo is not None
    out: list[QaItem] = []
    steep = [c for c in result.checks if c.name in ("wall_split", "wall_residual") and not c.passed]
    for c in result.checks:
        if c.passed:
            continue
        if c.name == "holder_edge":
            h = result.holder
            out.append(
                _qa(
                    QaCode.CAVITY_HOLDER_EDGE,
                    Severity.WARNING,
                    f"The holder's outer edge reads {h['radius_px']:.2f} px against the rig "
                    f"entry's {h['expected_px']:.2f} ± {c.limit:.2f} px (an image scale of "
                    f"{h['scale']:.4f}), further off than the camera's small moves between "
                    "sessions: the run was probably on another setup. Re-measure the camera "
                    "facts on a target run, or choose another background for this run.",
                    value=round(h["radius_px"], 3),
                    limit=round(c.limit, 3),
                )
            )
        elif c.name == "r0_scan":
            out.append(
                _qa(
                    QaCode.CAVITY_FIT_UNFINISHED,
                    Severity.WARNING,
                    f"The residual against the opening's radius is lowest {c.value:.3f} px from "
                    f"the fitted {geo.r0:.3f} px (limit {c.limit:.2f}): the fit stopped short of "
                    "its minimum. Look at the residual against the opening's radius on the Cavity "
                    "page; for camera bands, fit another stretch (ir.cavity.fit_window) or choose "
                    "another background for this run.",
                    value=round(c.value, 4),
                    limit=c.limit,
                )
            )
        elif c.name == "r0_scan_flat":
            out.append(
                _qa(
                    QaCode.CAVITY_OPENING_LOOSE,
                    Severity.INFO,
                    f"The residual changes by {c.value:.2f} counts over ±0.2 px of the opening's "
                    "radius, so the image places the opening only loosely (as on wood runs).",
                    value=round(c.value, 3),
                    limit=c.limit,
                )
            )
        elif c.name == "slant":
            out.append(
                _qa(
                    QaCode.CAVITY_SLANT,
                    Severity.WARNING,
                    f"The slant fitted free moves the bore's bottom edge {c.value:.2f} px from where "
                    f"the camera's slant puts it (limit {c.limit:.2f} px); the bands move a few "
                    "kelvin, the back face under 1 K. If it recurs on other runs of the same "
                    "setup, re-measure the slant ([camera_view] in the rig entry) on a target run.",
                    value=round(c.value, 3),
                    limit=c.limit,
                )
            )
        elif c.name == "residual":
            out.append(
                _qa(
                    QaCode.CAVITY_RESIDUAL,
                    Severity.WARNING,
                    f"The fit's residual is {c.value:.4f} of the face's signal above the holder's "
                    f"surroundings (limit {c.limit:.4f}): the model misses part of the image. Look "
                    "at the residual image on the Cavity page for what it misses (a reflection, "
                    "a part out of place).",
                    value=round(c.value, 5),
                    limit=c.limit,
                )
            )
    labels = {"wall_split": "one-level wall", "slant": "free slant"}
    for c in result.checks:
        if c.not_judged and c.name in labels:
            how = (
                "did not move from the main fit's result"
                if c.not_judged == "did not move"
                else f"did not converge within {CHECK_FIT_EVALUATIONS} evaluations"
            )
            out.append(
                _qa(
                    QaCode.CAVITY_CHECK_NOT_JUDGED,
                    Severity.INFO,
                    f"The {labels[c.name]} check was not judged: its fit {how}, often at a "
                    "step in the residual. It neither passes nor fails the run; look at the "
                    "residual against the opening's radius on the Cavity page.",
                )
            )
    if steep:
        split = result.check("wall_split")
        ratio = result.check("wall_residual")
        assert split is not None and ratio is not None
        out.append(
            _qa(
                QaCode.CAVITY_WALL_STEEP,
                Severity.WARNING,
                f"The wall fitted as one level puts the opening {split.value:.2f} px from the "
                f"top-and-bottom fit (limit {split.limit:.2f}) with {ratio.value:.2f} times its "
                f"residual (limit {ratio.limit:.2f}): the wall reads steep. Fitted with its own "
                "opening, a steep wall's one-level temperature reads high (0 to +17 K in wood "
                "geometry); the camera bands take it at the main fit's opening, where it reads "
                "low instead, which their uncertainty draws on coupon runs. For the wall's line "
                'between its top and bottom in the background instead, set ir.cavity.wall = "top_bottom".',
                value=round(split.value, 3),
                limit=split.limit,
            )
        )
    return out


def _result_record(result: CavityResult) -> dict[str, Any]:
    """What a stored fit keeps besides its images."""
    assert result.geometry is not None and result.window is not None
    return {
        "geometry": geometry_to_dict(result.geometry),
        "fits": result.fits,
        "r0_scan": result.r0_scan,
        "holder": result.holder,
        "window": list(result.window),
        "checks": [c.to_dict() for c in result.checks],
    }


def _from_product(
    setup: CavitySetup, arrays: dict[str, NDArray[Any]], record: dict[str, Any]
) -> CavityResult:
    w = record["window"]
    setup = setup.scaled(float(record["holder"]["scale"]))
    return CavityResult(
        ran=True,
        setup=setup,
        geometry=geometry_from_dict(setup, record["geometry"]),
        fits=record["fits"],
        r0_scan=record["r0_scan"],
        holder=record["holder"],
        window=(int(w[0]), int(w[1]), int(w[2]), int(w[3])),
        images=dict(arrays),
    )


# --- pass B ---------------------------------------------------------------------------------


def series_projectors(
    result: CavityResult, coupon: bool, ss: int, ties: Ties = TIES
) -> dict[str, Projector]:
    """The pseudo-inverses of both wall forms at the run's geometry, over the mask
    about the fitted opening."""
    geo, window = result.geometry, result.window
    assert geo is not None and window is not None
    mask = default_mask(window, geo.c_face, geo.r0, geo.setup)
    return {
        form: projector(geo, window, mask, _terms(coupon, wall), ss=ss, ties=ties)
        for form, wall in FORMS.items()
    }


# --- the geometry's uncertainty -------------------------------------------------------------

SHIFT_INPUTS: dict[str, str] = {
    "opening": "normal",
    "blur": "normal",
    "camera_distance": "normal",
    "bore_taper": "normal",
    "slant_x": "normal",
    "slant_y": "normal",
    "anchor_corner": "normal",
    "wall_reading": "uniform",
}
"""The camera bands' uncertain inputs, and how a draw takes each (a standard normal,
or uniform on 0 to 1 of a one-sided range): the opening (its residual's valley), the
camera's blur, distance and slant and the bore's taper (the rig entry's
``[camera_view.sigmas]``), the anchor ring's corner, and on coupon runs the wall's
one-level reading (:data:`WOOD_WALL_LOW_K`)."""
WOOD_WALL_LOW_K = 22.0
"""How far below its true in-band average a wood run's wall may read, K. On made-up
images of the wall the wall model gives (as drawn, averaged over its depth, and mixed
over 3 mm: the shapes nearest DF-72's image), the one-level wall solved at the
top-and-bottom fit's opening reads 1 to 22 K low, as the fit pulls the opening in on
a wall hotter at its top. The bore bands are drawn up to this much higher, uniformly."""


def opening_sigma(scan: dict[str, Any]) -> float:
    """The opening's one standard uncertainty, px: the width of the residual's valley
    within :data:`FLAT_SCAN_COUNTS` of its lowest (widened up to ±1.0 px when either
    side stays within a count of the lowest; the scan's span if still wider)."""
    r = np.asarray(scan["r0_px"], dtype=float)
    v = np.asarray(scan["rms"], dtype=float)
    top = float(v.min()) + FLAT_SCAN_COUNTS
    i = int(np.argmin(v))
    lo, hi = float(r[0]), float(r[-1])
    for j in range(i, 0, -1):
        if v[j - 1] > top:
            lo = float(r[j - 1] + (top - v[j - 1]) / (v[j] - v[j - 1]) * (r[j] - r[j - 1]))
            break
    for j in range(i, len(v) - 1):
        if v[j + 1] > top:
            hi = float(r[j] + (top - v[j]) / (v[j + 1] - v[j]) * (r[j + 1] - r[j]))
            break
    return hi - lo


def geometry_inputs(
    result: CavityResult, sigmas: dict[str, float], coupon: bool
) -> dict[str, dict[str, Any]]:
    """The run's uncertain inputs (:data:`SHIFT_INPUTS`): ``sigma``, ``unit`` and
    ``kind`` of each that applies.

    The camera distance moves with the holder edge's radius held, as each run takes
    its scale from it: what it changes is the scale between the cavity's depths. The
    anchor ring's corner is the distance in the image between its lower inner corner,
    where its edge is placed, and its upper one."""
    geo = result.geometry
    assert geo is not None
    out: dict[str, dict[str, Any]] = {
        "opening": {"sigma": opening_sigma(result.r0_scan), "unit": "px"}
    }
    named = {
        "blur": "blur_px",
        "camera_distance": "camera_distance_mm",
        "bore_taper": "bore_taper_mm",
    }
    for name, key in named.items():
        if sigmas.get(key):
            out[name] = {"sigma": float(sigmas[key]), "unit": key.rpartition("_")[2]}
    if sigmas.get("slant_px") and geo.slant is not None:
        for name in ("slant_x", "slant_y"):
            out[name] = {"sigma": float(sigmas["slant_px"]), "unit": "px over the cavity"}
    if geo.r_anchor is not None:
        d = geo.setup.dims
        upper = geo.setup.camera.image_radius(0.5 * d.anchor_bore, geo.z_face)
        out["anchor_corner"] = {"sigma": geo.setup.anchor_px(geo.z_face) - upper, "unit": "px"}
    if coupon and result.settings.get("kind", "pyrolysis_test") == "pyrolysis_test":
        out["wall_reading"] = {
            "sigma": WOOD_WALL_LOW_K,
            "unit": "K",
            "basis": (
                "synthetic wood corner cases (0 to +22 K uniform); "
                "retained provisionally for gypsum and other coupons without an "
                "independent bore-wall temperature measurement"
            ),
        }
    for name, facts in out.items():
        facts["kind"] = SHIFT_INPUTS[name]
    return out


def shifted_geometry(
    geo: Geometry, name: str, delta: float, *, held_anchor: bool = False
) -> Geometry:
    """``geo`` with one input (:func:`geometry_inputs`) moved by ``delta`` in its unit."""
    if name == "opening":
        return dataclasses.replace(geo, r0=geo.r0 + delta)
    if name == "blur":
        return dataclasses.replace(geo, sigma=geo.sigma + delta)
    if name == "camera_distance":
        cam = geo.setup.camera
        z = geo.setup.dims.holder_edge_depth
        distance = cam.distance + delta * MM
        ifov = cam.ifov * (cam.distance - z) / (distance - z)  # the holder edge held
        camera = dataclasses.replace(cam, distance=distance, ifov=ifov)
        setup = dataclasses.replace(geo.setup, camera=camera)
        anchor = setup.anchor_px(geo.z_face) if held_anchor else geo.r_anchor
        return dataclasses.replace(geo, setup=setup, r_anchor=anchor)
    if name == "bore_taper":
        return dataclasses.replace(geo, taper=geo.taper + delta * MM)
    if name in ("slant_x", "slant_y"):
        assert geo.slant is not None
        per_m = delta / (geo.setup.dims.holder_centre_depth - geo.z_face)
        sx, sy = geo.slant
        slant = (sx + per_m, sy) if name == "slant_x" else (sx, sy + per_m)
        return dataclasses.replace(geo, slant=slant)
    if name == "anchor_corner":
        assert geo.r_anchor is not None
        return dataclasses.replace(geo, r_anchor=geo.r_anchor + delta)
    raise ValueError(f"{name} is not a geometry input")


def shift_projectors(
    result: CavityResult,
    coupon: bool,
    ss: int,
    ties: Ties,
    nominal: dict[str, Projector],
    threads: int = 1,
) -> dict[str, dict[str, Projector]]:
    """For each geometry input of ``result.shift_inputs`` (the wall's reading aside),
    the levels' change per one standard uncertainty, by wall form: half the
    difference of the projectors with the input moved up and down by it, over the
    nominal's pixels and terms."""
    geo, window = result.geometry, result.window
    assert geo is not None and window is not None
    some = next(iter(nominal.values()))
    jobs = [
        (name, form, sign)
        for name in result.shift_inputs
        if name != "wall_reading"
        for form in FORMS
        for sign in (1.0, -1.0)
    ]

    def one(job: tuple[str, str, float]) -> Projector:
        name, form, sign = job
        moved = shifted_geometry(
            geo,
            name,
            sign * result.shift_inputs[name]["sigma"],
            held_anchor=geo.r_anchor is not None and result.settings.get("anchor") == "held",
        )
        return projector(moved, window, some.mask, _terms(coupon, FORMS[form]), ss=ss, ties=ties)

    with ThreadPoolExecutor(max(1, threads)) as ex:
        built = dict(zip(jobs, ex.map(one, jobs), strict=True))
    out: dict[str, dict[str, Projector]] = {}
    for name, form, sign in jobs:
        if sign > 0:
            plus, minus = built[(name, form, 1.0)], built[(name, form, -1.0)]
            out.setdefault(name, {})[form] = sensitivity(plus, minus, nominal[form].names)
    return out


def label_rows(
    names: tuple[tuple[str, int, Term], ...] | list[tuple[str, int, Term]],
    form: str,
    clean: tuple[int, ...] | None,
) -> dict[str, tuple[list[int], list[int]]]:
    """For each label (:data:`LABELS`) a form reports: the rows of its sectors, and
    the rows added to them (the face's rim on top of its edge), as
    :func:`temperature_table` takes them."""

    def rows(surface: str, term: str) -> list[int]:
        return [
            i
            for i, (s, k, t) in enumerate(names)
            if s == surface and t == term and (clean is None or s not in UNDERSIDES or k in clean)
        ]

    out: dict[str, tuple[list[int], list[int]]] = {}
    for (f, surface, term), label in LABELS.items():
        if f != form:
            continue
        idx = rows(surface, term)
        if not idx:
            continue
        add = rows("face", "b") if (surface, term) == ("face", "e") else []
        out[label] = (idx, add)
    return out


def shift_column(name: str, label: str) -> str:
    """The series column of an input's shift of one label: ``shift|input|label``."""
    return f"shift|{name}|{label}"


def level_column(form: str, name: tuple[str, int, Term]) -> str:
    """The series column of one term: ``form|surface|term|sector``."""
    return f"{form}|{name[0]}|{name[2]}|{name[1]}"


def series_pass(
    source: FrameSource,
    frames: NDArray[np.int64],
    ts: Array,
    window: Window,
    projectors: dict[str, Projector],
    step_s: float,
    raw_limits: tuple[int, int] | None,
    *,
    say: Say,
    cancelled: Callable[[], bool] | None,
    shifts: dict[str, dict[str, Projector]] | None = None,
    clean: tuple[int, ...] | None = None,
) -> pl.DataFrame:
    """Every timed frame once: each ``step_s`` bin's mean over the mask, and its levels.

    Bins count from the exposure's start. Frames with a pixel of the mask at the
    raw limits are left out of their bin's mean. With ``shifts`` (input, then wall
    form, :func:`shift_projectors`), each label's median over its sectors moved by
    each input, half the difference up and down (:func:`shift_column`, counts).
    """
    x0, y0, _, _ = window
    some = next(iter(projectors.values()))
    iy, ix = np.nonzero(some.mask)
    iy, ix = iy + y0, ix + x0
    bins = np.floor(ts / step_s).astype(np.int64)
    rows: dict[str, list[float]] = {"bin": [], "time_s": [], "frames": [], "saturated": []}
    levels: dict[str, list[Array]] = {form: [] for form in projectors}
    rms: dict[str, list[float]] = {form: [] for form in projectors}
    labels = {form: label_rows(p.names, form, clean) for form, p in projectors.items()}
    moved: dict[str, list[float]] = {
        shift_column(name, label): []
        for name, by_form in (shifts or {}).items()
        for form in by_form
        for label in labels.get(form, {})
    }
    state: dict[str, Any] = {"bin": None, "acc": None, "n": 0, "t": 0.0, "sat": 0}

    def close() -> None:
        if state["bin"] is None:
            return
        k, n = int(state["bin"]), int(state["n"])
        rows["bin"].append(k)
        rows["frames"].append(n)
        rows["saturated"].append(int(state["sat"]))
        rows["time_s"].append(state["t"] / n if n else (k + 0.5) * step_s)
        mean = state["acc"] / n if n else np.full(iy.size, np.nan)
        for form, p in projectors.items():
            assert p.design is not None
            lv = p.solve_masked(mean)
            levels[form].append(lv)
            rms[form].append(float(np.std(p.design @ lv - mean)) if n else math.nan)
            for name, by_form in (shifts or {}).items():
                if form not in by_form:
                    continue
                d = by_form[form].solve_masked(mean)
                for label, (idx, add) in labels[form].items():
                    up, down = lv[idx] + d[idx], lv[idx] - d[idx]
                    if add:
                        up, down = up + lv[add] + d[add], down + lv[add] - d[add]
                    moved[shift_column(name, label)].append(
                        0.5 * float(np.median(up) - np.median(down))
                    )

    done = 0
    total = int(frames.size)
    for stack in _blocks(source, frames):
        if cancelled is not None and cancelled():
            raise JobCancelledError("cavity bands cancelled")
        n_b = len(stack)
        pix = stack[:, iy, ix]
        b = bins[done : done + n_b]
        t = ts[done : done + n_b]
        ok = np.ones(n_b, dtype=bool)
        if raw_limits is not None:
            ok = ~((pix <= raw_limits[0]) | (pix >= raw_limits[1])).any(axis=1)
        cuts = np.flatnonzero(np.diff(b)) + 1
        for seg in np.split(np.arange(n_b), cuts):
            k = int(b[seg[0]])
            if state["bin"] != k:
                close()
                state.update(bin=k, acc=np.zeros(iy.size), n=0, t=0.0, sat=0)
            good = seg[ok[seg]]
            state["acc"] = state["acc"] + pix[good].sum(axis=0, dtype=np.float64)
            state["n"] += int(good.size)
            state["t"] += float(t[good].sum())
            state["sat"] += int(seg.size - good.size)
        done += n_b
        say(done, total, "Cavity bands: reading the run")
    close()
    cols: dict[str, Any] = {
        "bin": np.asarray(rows["bin"], dtype=np.int64),
        "time_s": np.asarray(rows["time_s"], dtype=float),
        "frames": np.asarray(rows["frames"], dtype=np.int64),
        "saturated": np.asarray(rows["saturated"], dtype=np.int64),
    }
    for form, p in projectors.items():
        cols[f"rms_{form}"] = np.asarray(rms[form], dtype=float)
        lv = np.array(levels[form]) if levels[form] else np.zeros((0, len(p.names)))
        for j, name in enumerate(p.names):
            cols[level_column(form, name)] = lv[:, j].astype(np.float32)
    for column, values in moved.items():
        cols[column] = np.asarray(values, dtype=np.float32)
    return pl.DataFrame(cols)


# --- temperatures ---------------------------------------------------------------------------

LABELS: dict[tuple[str, str, str], str] = {
    ("one_level", "bore", "c"): "wall_one_level",
    ("top_bottom", "bore", "a"): "wall_top",
    ("top_bottom", "bore", "b"): "wall_bottom",
    ("top_bottom", "ringunder", "a"): "ring_underside_inner",
    ("top_bottom", "ringunder", "b"): "ring_underside_outer",
    ("top_bottom", "holderbore", "a"): "holder_bore_top",
    ("top_bottom", "holderbore", "b"): "holder_bore_bottom",
    ("top_bottom", "holderunder", "a"): "holder_underside_inner",
    ("top_bottom", "holderunder", "b"): "holder_underside_outer",
    ("top_bottom", "beyond", "c"): "beyond",
    ("top_bottom", "face", "a"): "face_centre",
    ("top_bottom", "face", "b"): "face_edge",
    ("top_bottom", "face", "e"): "face_rim",
    ("top_bottom", "anchor", "c"): "anchor",
}
"""The surfaces and terms reported, by wall form: the wall one level from the
one-level solve, everything else from the top-and-bottom solve (the production
geometry's)."""

COVER_FRAMES_SHARE = 0.5
"""A bin with fewer than this share of its usual frames is not covered."""
COVER_RANGE_RATIO = 3.0
"""A bin whose wall or holder-bore sector range, over its own rise above the run's
coldest level, exceeds this many times the run's median of that ratio is not covered."""
COVER_RISE_FLOOR = 0.1
"""The rise a range is judged against is at least this share of the run's largest, so
bins near the coldest level are not judged against a rise of a few counts."""


def _sector_block(
    series: pl.DataFrame, form: str, surface: str, term: str, clean: tuple[int, ...] | None = None
) -> Array:
    cols = [c for c in series.columns if c.startswith(f"{form}|{surface}|{term}|")]
    if clean is not None and surface in UNDERSIDES:
        cols = [c for c in cols if int(c.rsplit("|", 1)[1]) in clean]
    if not cols:
        return np.zeros((series.height, 0))
    return np.column_stack([series[c].to_numpy().astype(float) for c in cols])


def covered_rows(series: pl.DataFrame, wall: str) -> NDArray[np.bool_]:
    """Rows with enough frames whose wall and holder-bore sector ranges are usual for
    their level.

    A surface's range round the circle grows with its rise above the cold cavity (in
    counts the camera's slope steepens with temperature, and an uneven heating grows
    with the heating), so each bin's range is judged against its own rise: on SLUG_r1
    the holder bore's range stays 0.24 to 0.25 of its rise from the second hold to the
    last, while against the run's median range its last hold reads 3.5 times usual."""
    frames = series["frames"].to_numpy()
    usual = float(np.median(frames[frames > 0])) if (frames > 0).any() else 0.0
    ok = frames >= COVER_FRAMES_SHARE * usual
    wall_terms = ("c",) if wall == "one_level" else ("a", "b")
    blocks = [_sector_block(series, wall, "bore", t) for t in wall_terms]
    blocks.append(_sector_block(series, "top_bottom", "holderbore", "a"))
    for block in blocks:
        if block.shape[1] < 2 or not ok.any():
            continue
        level = np.median(block, axis=1)
        rise = level - float(np.nanpercentile(level[ok], 1))
        floor = COVER_RISE_FLOOR * float(np.nanpercentile(rise[ok], 99))
        spread = np.ptp(block, axis=1)
        # With a steady level, compare the absolute sector ranges directly.
        ratio = spread / np.maximum(rise, floor) if floor > 0 else spread
        typical = float(np.nanmedian(ratio[ok]))
        ok &= ratio <= COVER_RANGE_RATIO * typical
    return np.asarray(ok & (frames > 0), dtype=np.bool_)


def temperature_table(
    series: pl.DataFrame,
    wall: str,
    to_k: Callable[[Array], Array],
    clean: tuple[int, ...] | None = None,
    wall_low_k: float = 0.0,
) -> pl.DataFrame:
    """Per row: each reported surface's median over sectors, and the sector
    minimum and maximum, as radiosity temperatures (K); ``covered`` and the
    residuals.

    ``to_k`` turns counts into radiosity temperature (ε = 1) through the run's
    mirror and air. The holder's underside and beyond are taken over the
    ``clean`` sectors only (:func:`clean_sectors`; every sector when None).

    Where the series holds the geometry's shifts, each surface's move under each
    input, K (``<label>_d_<input>_k``), and with ``wall_low_k`` the wall's one-sided
    reading doubt on the wall's labels (input ``wall_reading``).
    """
    cols: dict[str, Any] = {
        "time_s": series["time_s"].to_numpy(),
        "frames": series["frames"].to_numpy(),
        "covered": covered_rows(series, wall),
        "rms_counts": series["rms_top_bottom"].to_numpy(),
        "rms_one_level_counts": series["rms_one_level"].to_numpy(),
    }
    for (form, surface, term), label in LABELS.items():
        block = _sector_block(series, form, surface, term, clean)
        if block.shape[1] == 0:
            continue
        if (surface, term) == ("face", "e"):
            block = block + _sector_block(series, form, "face", "b", clean)
        with np.errstate(invalid="ignore"):
            med = np.median(block, axis=1)
            cols[f"{label}_k"] = to_k(med)
            cols[f"{label}_min_k"] = to_k(np.min(block, axis=1))
            cols[f"{label}_max_k"] = to_k(np.max(block, axis=1))
            for name in SHIFT_INPUTS:
                column = shift_column(name, label)
                if column in series.columns:
                    d = series[column].to_numpy().astype(float)
                    cols[f"{label}_d_{name}_k"] = 0.5 * (to_k(med + d) - to_k(med - d))
            if wall_low_k and label.startswith("wall_"):
                cols[f"{label}_d_wall_reading_k"] = np.full(med.size, float(wall_low_k))
    return pl.DataFrame(cols)


# --- the camera-band table ------------------------------------------------------------------


def region_view(
    result: CavityResult, region: NDArray[np.bool_], mm_per_px: float
) -> tuple[Array, tuple[str, ...], dict[str, Any]]:
    """View factors of the run's region to the cavity's bands.

    The cavity is the run's own: its face's depth and its fitted bore. Each pixel
    of the region is placed about the fitted face centre with the face's scale,
    taken with the run's own image scale (from its holder edge).

    Returns:
        The weights, the band names and what was traced.
    """
    geo = result.geometry
    assert geo is not None
    bore = 2.0 * geo.bore_radius
    bands = cavity_bands(geo.setup.dims, geo.z_face, bore, anchor=geo.r_anchor is not None)
    rows = receiver_rows(bands, 0.5 * bore)
    mm_per_px = mm_per_px / float(result.holder.get("scale", 1.0))
    yy, xx = np.nonzero(region)
    radius = np.hypot(xx - geo.c_face[0], yy - geo.c_face[1]) * mm_per_px * MM
    weights, beyond = region_weights(rows, radius)
    facts = {
        "receiver": "the run's region (detected or drawn), about the fitted face centre",
        "bore_mm": bore / MM,
        "face_depth_mm": geo.z_face / MM,
        "mm_per_px": mm_per_px,
        "pixels": int(radius.size),
        "pixels_beyond_bore": beyond,
        "escaped": rows.escaped,
    }
    return weights, rows.names, facts


def _linear(top: Array, bottom: Array, k: int, n: int) -> Array:
    return np.asarray(top + (bottom - top) * (k + 0.5) / n, dtype=float)


def _bridge(t: Array, values: Array, covered: NDArray[np.bool_]) -> Array:
    """Values of rows not covered, taken from their covered neighbours."""
    ok = covered & np.isfinite(values)
    if ok.sum() < 2:
        return values
    return np.where(ok, values, np.interp(t, t[ok], values[ok]))


def camera_band_table(
    temps: pl.DataFrame,
    names: tuple[str, ...],
    weights: Array,
    wall: str,
    t_wall_k: Array,
    t_open_k: float,
    meta: dict[str, Any],
) -> BandTable:
    """The run's camera-band table, in the band-table format.

    Args:
        temps: :func:`temperature_table`.
        names: The bands' names, in the order of ``weights``.
        weights: The region's view factors of the bands.
        wall: ``one_level`` (the wall flat at its one-level reading) or
            ``top_bottom`` (the line between its top and bottom).
        t_wall_k: The corrected inner wall at each row, K (the tube's bands).
        t_open_k: The temperature seen through the open end, K.
        meta: The table's description.
    """
    t = temps["time_s"].to_numpy().astype(float)
    covered = temps["covered"].to_numpy().astype(bool)

    def bands(col: Callable[[str], Array]) -> Array:
        if wall == "one_level":
            flat = col("wall_one_level")
            top = bottom = flat
        else:
            top, bottom = col("wall_top"), col("wall_bottom")
        hb_top, hb_bottom = col("holder_bore_top"), col("holder_bore_bottom")
        hu_in, hu_out = col("holder_underside_inner"), col("holder_underside_outer")
        # The ceiling's weight is zero; any finite reading of the face will do. A
        # coupon's face centre term is rarely seen, its edge always.
        face = col("face_edge") if "face_edge_k" in temps.columns else col("face_centre")
        n = BAND_COUNTS
        out = np.zeros((t.size, len(names)))
        for j, name in enumerate(names):
            group, _, index = name.rpartition("_")
            k = int(index) if index.isdigit() else 0
            if name.startswith("bore_"):
                out[:, j] = _linear(top, bottom, k, n["bore"])
            elif name == "ringunder_0":
                out[:, j] = col("ring_underside_inner")
            elif name == "ringunder_1":
                out[:, j] = col("ring_underside_outer")
            elif name == "cupfloor_edge":
                out[:, j] = hb_top
            elif name.startswith("holderbore_"):
                out[:, j] = _linear(hb_top, hb_bottom, k, n["holderbore"])
            elif name.startswith("holderunder_"):
                out[:, j] = _linear(hu_in, hu_out, k, n["holderunder"])
            elif name.startswith(("cooledwall_", "gap_mouth")):
                out[:, j] = t_wall_k
            elif name == "aperture":
                out[:, j] = t_open_k
            elif name.startswith("ceiling_"):
                out[:, j] = face
            else:
                raise CapaAnalyzeError(f"band {name} ({group}) has no camera source")
        return out

    def level(label: str) -> Array:
        return _bridge(t, temps[f"{label}_k"].to_numpy().astype(float), covered)

    out = bands(level)
    # Each input's move of the bands: the same bands from the labels moved by it, less
    # the nominal ones (the tube's and the open end's bands do not move).
    inputs = [n for n in SHIFT_INPUTS if any(c.endswith(f"_d_{n}_k") for c in temps.columns)]
    moves = []
    for name in inputs:

        def moved(label: str, name: str = name) -> Array:
            column = f"{label}_d_{name}_k"
            if column not in temps.columns:
                return level(label)
            d = _bridge(t, temps[column].to_numpy().astype(float), covered)
            return level(label) + d

        moves.append(bands(moved) - out)
    camera = np.array([nm.startswith(CAMERA_PREFIXES) for nm in names])
    tube = np.array([nm.startswith(TUBE_PREFIXES) for nm in names])
    return BandTable(
        t_s=t,
        t_band_k=out,
        weights=np.asarray(weights, dtype=float),
        band_names=tuple(names),
        camera=camera,
        tube=tube,
        t_wall_nominal_k=np.asarray(t_wall_k, dtype=float),
        covered=covered,
        meta=meta,
        per_row=True,
        shifts=np.array(moves) if moves else None,
        shift_names=tuple(inputs),
        shift_kinds=tuple(SHIFT_INPUTS[n] for n in inputs),
    )


CAMERA_PREFIXES = ("bore_", "ringunder_", "holderunder_", "holderbore_", "cupfloor_edge")
"""Bands the camera reads, as the research's band tables mark them."""
TUBE_PREFIXES = ("cooledwall", "gap_mouth")
"""Bands that follow the inner-wall thermocouple."""
