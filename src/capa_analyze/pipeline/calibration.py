"""Blackbody calibration: from each run's extracted point to the camera fit and the mirror.

A blackbody session is a set of recordings of the cavity, each at one
setpoint, seen directly or through the fold mirror. Each recording gives one
**point** (:class:`RunPoint`): the reference temperature from the cavity's
Type S thermocouple, the mean ROI signal at the aperture's centre and its
scatter, the walls as the air temperature, the humidity and the path length.
:func:`calibrate` turns the points into setpoints, fits the camera
(``methods.calibration.blackbody``), corrects the in-fit runs of another
geometry with the image-size factor, measures the mirror from its pairs
(``methods.calibration.mirror``), and adds production's ROI sensitivity and
uncertainty budget.

The points come from bundles (:mod:`capa_analyze.pipeline.blackbody_runs`)
or from production's own extraction (:func:`points_from_production`, its
``runs.csv`` and ``mirror_reflectance.csv``), which reproduces the October
2026 fit bit for bit.

The settings with production's values are the ``blackbody_calibration``
preset (:data:`PRESETS`). BLAS runs on one thread during the fit.

Production: capa-tools ``examples/calibrate_blackbody_bundles.py``
(``reference_temperature``, ``environment``, ``make_setpoint``,
``rho_for_pair``, ``main``).
"""

from __future__ import annotations

import csv
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.methods.calibration import blackbody as bb
from capa_analyze.methods.calibration import mirror as mr
from capa_analyze.methods.radiometry import atmosphere, planck
from capa_analyze.methods.radiometry.planck import Response
from capa_analyze.pipeline.threads import one_blas_thread

KELVIN = 273.15


class BlackbodySettings(BaseModel):
    """How a blackbody session is reduced. Defaults are production's.

    Attributes:
        epsilon: Cavity emissivity in the camera's band (central 40 % of the aperture).
        sigma_epsilon: Its 1 sigma.
        roi_fraction: ROI radius as a fraction of the aperture radius.
        sensitivity_fractions: Other ROI fractions computed for the sensitivity check.
        aperture_frames: Frames averaged to find the aperture.
        background_radius_factor: Background pixels lie beyond this × the aperture radius.
        gap_s: A frame-clock jump longer than this marks a camera recalibration (NUC), s.
        step_window: Frames either side of a gap for its step estimate.
        block_s: Length of the blocks the reference thermocouple's scatter is taken over, s.
        reference_offset_c: How much the reference thermocouple reads high at
            ``reference_room_c`` (a fixed emf on the Type S curve), °C.
        reference_offset_sigma_c: Its 1 sigma, °C.
        reference_room_c: Where the offset was measured, °C.
        reference_calibration_sigma_c: The thermocouple's own calibration, 1 sigma, °C.
        default_rh_percent: Humidity when a run records none, %.
        camera_day_to_day: Camera stability between sessions, fraction of contrast.
        hot_from_c: Mirror pairs from this nominal setpoint up make the constant, °C.
        budget_temperatures_c: Temperatures of the uncertainty budget, °C.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    epsilon: float = 0.996
    sigma_epsilon: float = 0.003
    roi_fraction: float = 0.4
    sensitivity_fractions: tuple[float, ...] = (0.2, 0.6)
    aperture_frames: int = 300
    background_radius_factor: float = 2.5
    gap_s: float = 0.1
    step_window: int = 60
    block_s: float = 20.0
    reference_offset_c: float = 0.45
    reference_offset_sigma_c: float = 0.15
    reference_room_c: float = 22.0
    reference_calibration_sigma_c: float = 0.10
    default_rh_percent: float = 30.0
    camera_day_to_day: float = mr.CAMERA_DAY_TO_DAY
    hot_from_c: float = mr.HOT_SETPOINT_C
    budget_temperatures_c: tuple[float, ...] = (100.0, 300.0, 600.0)


PRESETS: dict[str, BlackbodySettings] = {"blackbody_calibration": BlackbodySettings()}
"""Named settings; ``blackbody_calibration`` is production's October 2026 reduction."""


class SessionRun(BaseModel):
    """One recording of a session, as the session file names it.

    Attributes:
        label: Short name, such as ``D_300C`` or ``M35_640C``.
        bundle: The bundle folder (absolute, or relative to the session file),
            or the run id.
        view: ``direct`` or ``mirror``.
        setpoint_c: The controller's setpoint, °C.
        geometry: Name of the camera position (its path length is in the
            session's ``geometry`` table).
        in_fit: True for a fit point (direct runs only).
        aoi_deg: Angle of incidence on the mirror (mirror runs), degrees.
        pair: Label of the matching direct run (mirror runs).
        note: Why a run is or is not used.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str
    bundle: str = ""
    view: Literal["direct", "mirror"]
    setpoint_c: float
    geometry: str
    in_fit: bool = False
    aoi_deg: float | None = None
    pair: str | None = None
    note: str = ""


class Session(BaseModel):
    """A blackbody session: its runs, geometry and settings.

    Attributes:
        name: A name for the outputs, such as ``2026-10``.
        preset: Settings preset.
        settings: Settings changed from the preset.
        geometry: Path length of each camera position, m.
        reference_geometry: The geometry of the fit's ladder; in-fit runs of
            another geometry are corrected to it.
        image_size_pair: ``(near, far)`` labels of the direct runs that give the
            image-size factor (same setpoint, the ladder's geometry and the other).
        runs: The recordings.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    preset: str = "blackbody_calibration"
    settings: dict[str, Any] = {}
    geometry: dict[str, float]
    reference_geometry: str
    image_size_pair: tuple[str, str] | None = None
    runs: tuple[SessionRun, ...]

    def resolved_settings(self) -> BlackbodySettings:
        """The preset with this session's changes."""
        if self.preset not in PRESETS:
            raise CapaAnalyzeError(
                f"unknown calibration preset {self.preset!r}; known: {', '.join(PRESETS)}"
            )
        return PRESETS[self.preset].model_copy(update=self.settings)

    def run(self, label: str) -> SessionRun:
        """The run with this label."""
        for r in self.runs:
            if r.label == label:
                return r
        raise CapaAnalyzeError(f"the session has no run labelled {label!r}")


@dataclass(frozen=True, slots=True)
class RunPoint:
    """What one recording gives the calibration.

    Attributes:
        label: The run's label.
        reference_c: Mean reading of the reference thermocouple, °C.
        reference_block_sigma_c: Scatter of its block means, °C.
        walls_c: Mean of the wall thermocouples (the air and room), °C.
        rh_percent: Relative humidity, %.
        roi_mean: Mean ROI signal (main fraction), counts.
        roi_temporal_sigma: Standard deviation of the ROI mean over time, counts.
        roi_spatial_sigma: Mean standard deviation within the ROI, counts.
        roi_other: ``{fraction: mean ROI signal}`` of the sensitivity fractions.
        details: Further facts for the run table (aperture, gaps, drift).
    """

    label: str
    reference_c: float
    reference_block_sigma_c: float
    walls_c: float
    rh_percent: float
    roi_mean: float
    roi_temporal_sigma: float
    roi_spatial_sigma: float
    roi_other: dict[float, float] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, eq=False)
class Calibration:
    """A reduced blackbody session.

    Attributes:
        session: The session.
        settings: The settings used.
        factory: The camera's factory constants.
        fit: The 2- and 3-parameter fits and the chosen one.
        fit_labels: Labels of the fit points, in fit order.
        checks: Direct runs not in the fit, as setpoints.
        image_size_factor: Fraction of contrast the other geometry sits below
            the ladder's (None without an image-size pair).
        size_corrections: Counts added to each corrected run.
        mirror: The mirror constant and its pairs (None without pairs).
        roi_sensitivity: Per fit point, the equivalent K of each other ROI fraction.
        roi_refits: Per other fraction, the refit's rms and its reading difference.
        budget: The uncertainty budget at the budget temperatures.
        points: The points the calibration was made from.
    """

    session: Session
    settings: BlackbodySettings
    factory: dict[str, float]
    fit: bb.BlackbodyFit
    fit_labels: tuple[str, ...]
    checks: tuple[bb.Setpoint, ...]
    image_size_factor: float | None
    size_corrections: dict[str, float]
    mirror: mr.Reflectance | None
    roi_sensitivity: list[dict[str, float | str]]
    roi_refits: dict[str, dict[str, Any]]
    budget: list[dict[str, Any]]
    points: dict[str, RunPoint]

    @property
    def response(self) -> dict[str, float]:
        """The chosen fit's constants."""
        return self.fit.best.response


# Points to setpoints


def reference_temperature(
    point: RunPoint, settings: BlackbodySettings
) -> tuple[float, float, float]:
    """``(T_ref °C, σ_T K, correction °C)`` of a run's reference thermocouple."""
    corr = float(
        bb.reference_correction_c(
            point.reference_c, settings.reference_offset_c, settings.reference_room_c
        )
    )
    sigma = float(
        np.sqrt(
            point.reference_block_sigma_c**2
            + settings.reference_offset_sigma_c**2
            + settings.reference_calibration_sigma_c**2
        )
    )
    return point.reference_c - corr, sigma, corr


@dataclass(frozen=True, slots=True)
class Environment:
    """The air path of a run: temperature, humidity, path, transmission."""

    t_atm_k: float
    rh_percent: float
    distance_m: float
    tau: float
    tau_half: float
    s_atm: float


def environment(point: RunPoint, distance_m: float, factory: Response) -> Environment:
    """The run's air path under the factory constants (production's ``environment``)."""
    t_atm_k = point.walls_c + KELVIN
    h = atmosphere.absolute_humidity(point.rh_percent, t_atm_k)
    return Environment(
        t_atm_k=t_atm_k,
        rh_percent=point.rh_percent,
        distance_m=distance_m,
        tau=atmosphere.transmission(distance_m, h, factory),
        tau_half=atmosphere.transmission(distance_m / 2, h, factory),
        s_atm=float(planck.signal(t_atm_k, factory)),
    )


def setpoint(
    point: RunPoint,
    distance_m: float,
    factory: Response,
    settings: BlackbodySettings,
    *,
    signal: float | None = None,
    extra_sigma: float = 0.0,
) -> bb.Setpoint:
    """A run's point as a fit setpoint (production's ``make_setpoint``)."""
    t_c, sigma_t, _ = reference_temperature(point, settings)
    env = environment(point, distance_m, factory)
    combined = float(
        np.sqrt(point.roi_spatial_sigma**2 + point.roi_temporal_sigma**2 + extra_sigma**2)
    )
    return bb.Setpoint(
        label=point.label,
        temperature_k=t_c + KELVIN,
        temperature_sigma_k=sigma_t,
        signal=point.roi_mean if signal is None else signal,
        signal_sigma=combined,
        tau=env.tau,
        s_atm=env.s_atm,
    )


def _t_diff_at_same_counts(
    t_c: float, cal_a: Response, cal_b: Response, cal_ref: Response
) -> float:
    s = planck.signal(t_c + KELVIN, cal_ref)
    return float(planck.temperature(s, cal_a)) - float(planck.temperature(s, cal_b))


@one_blas_thread
def calibrate(session: Session, points: Mapping[str, RunPoint], factory: Response) -> Calibration:
    """Reduce a session: the fit, the image-size correction, the mirror, the checks.

    Args:
        session: The session.
        points: The point of each run, by label.
        factory: The camera's factory constants.

    Raises:
        CapaAnalyzeError: A run has no point, a geometry is unknown, or there
            are too few fit points.
    """
    settings = session.resolved_settings()
    eps, seps = settings.epsilon, settings.sigma_epsilon
    fac = dict(factory)

    def dist(run: SessionRun) -> float:
        if run.geometry not in session.geometry:
            raise CapaAnalyzeError(f"{run.label}: geometry {run.geometry!r} has no path length")
        return session.geometry[run.geometry]

    def point(label: str) -> RunPoint:
        if label not in points:
            raise CapaAnalyzeError(f"no extracted point for {label}")
        return points[label]

    def sp(run: SessionRun, **kw: Any) -> bb.Setpoint:
        return setpoint(point(run.label), dist(run), fac, settings, **kw)

    fit_runs = [r for r in session.runs if r.view == "direct" and r.in_fit]
    if len(fit_runs) < 4:
        raise CapaAnalyzeError(f"{len(fit_runs)} fit points; the 3-parameter fit needs at least 4")

    # A preliminary fit on the ladder gives the image-size factor; the in-fit
    # runs of another geometry are moved to the ladder's.
    k_size: float | None = None
    corrections: dict[str, float] = {}
    others = [r for r in fit_runs if r.geometry != session.reference_geometry]
    if others:
        if session.image_size_pair is None:
            raise CapaAnalyzeError(
                f"{', '.join(r.label for r in others)} are fit points away from "
                f"{session.reference_geometry}; name the image-size pair"
            )
        ladder = [sp(r) for r in fit_runs if r.geometry == session.reference_geometry]
        pre = bb.fit(ladder, fac, epsilon=eps, sigma_epsilon=seps)
        near, far = (session.run(label) for label in session.image_size_pair)
        k_size = bb.image_size_factor(sp(near), sp(far), pre.models["3p"].response, eps)

    setpoints: list[bb.Setpoint] = []
    checks: list[bb.Setpoint] = []
    for run in session.runs:
        if run.view != "direct":
            continue
        s = sp(run)
        if run.in_fit and k_size is not None and run.geometry != session.reference_geometry:
            corr = k_size * (s.signal - s.s_atm)
            corrections[run.label] = corr
            s = sp(run, signal=s.signal + corr, extra_sigma=abs(corr) / 2)
        (setpoints if run.in_fit else checks).append(s)
    result = bb.fit(setpoints, fac, epsilon=eps, sigma_epsilon=seps)
    cal = result.best.response

    # ROI sensitivity: equivalent K per fit point, and refits per fraction.
    roi_sens: list[dict[str, float | str]] = []
    refits: dict[str, dict[str, Any]] = {}
    for s in setpoints:
        pt = points[s.label]
        slope = float(planck.dsignal_dtemperature(s.temperature_k, cal)) * s.tau * eps
        row: dict[str, float | str] = {"label": s.label, "t_c": s.temperature_k - KELVIN}
        for frac, value in pt.roi_other.items():
            row[str(frac)] = (value - pt.roi_mean) / slope
        roi_sens.append(row)
    for frac in settings.sensitivity_fractions:
        if not all(frac in points[s.label].roi_other for s in setpoints):
            continue
        shifted = []
        for s in setpoints:
            pt = points[s.label]
            delta = pt.roi_other[frac] - pt.roi_mean
            shifted.append(sp(session.run(s.label), signal=s.signal + delta))
        one = bb.fit(shifted, fac, epsilon=eps, sigma_epsilon=seps).models["3p"]
        refits[str(frac)] = {
            "rms_kelvin": one.rms_kelvin,
            "delta_t_at": {
                str(int(t)): _t_diff_at_same_counts(t, one.response, cal, cal)
                for t in settings.budget_temperatures_c
            },
        }

    budget = []
    for t_c in settings.budget_temperatures_c:
        t_k = t_c + KELVIN
        closest = min(setpoints, key=lambda x: abs((x.temperature_k - KELVIN) - t_c))
        slope = float(planck.dsignal_dtemperature(t_k, cal)) * closest.tau * eps
        contrast = closest.tau * (float(planck.signal(t_k, cal)) - closest.s_atm)
        terms = {
            f"cavity ε ±{seps:g}": seps / eps * contrast / slope,
            "reference T": float(
                np.hypot(settings.reference_offset_sigma_c, settings.reference_calibration_sigma_c)
            ),
            "signal (spatial+temporal)": closest.signal_sigma / slope,
            f"camera stability {100 * settings.camera_day_to_day:g} %": (
                settings.camera_day_to_day * contrast / slope
            ),
            "fit rms": result.best.rms_kelvin,
        }
        budget.append(
            {
                "t_c": t_c,
                "terms": terms,
                "total": float(np.sqrt(sum(v**2 for v in terms.values()))),
            }
        )

    reflect = None
    pairs = []
    for run in session.runs:
        if run.view != "mirror" or not run.pair:
            continue
        direct = session.run(run.pair)
        m_env = environment(point(run.label), dist(run), fac)
        d_env = environment(point(direct.label), dist(direct), fac)
        pairs.append(
            mr.pair_reflectance(
                mr.PairRun(
                    sp(run),
                    point(run.label).roi_temporal_sigma,
                    point(run.label).reference_block_sigma_c,
                    m_env.tau_half,
                ),
                mr.PairRun(
                    sp(direct),
                    point(direct.label).roi_temporal_sigma,
                    point(direct.label).reference_block_sigma_c,
                    d_env.tau_half,
                ),
                cal,
                eps,
                setpoint_c=run.setpoint_c,
                aoi_deg=run.aoi_deg,
                stability=settings.camera_day_to_day,
            )
        )
    if pairs:
        reflect = mr.reflectance(
            pairs, hot_from_c=settings.hot_from_c, stability=settings.camera_day_to_day
        )
    return Calibration(
        session=session,
        settings=settings,
        factory=fac,
        fit=result,
        fit_labels=tuple(s.label for s in setpoints),
        checks=tuple(checks),
        image_size_factor=k_size,
        size_corrections=corrections,
        mirror=reflect,
        roi_sensitivity=roi_sens,
        roi_refits=refits,
        budget=budget,
        points=dict(points),
    )


# Production's extraction


def _float(value: str) -> float | None:
    return float(value) if value not in ("", "None", "nan") else None


def points_from_production(
    folder: Path, settings: BlackbodySettings | None = None
) -> tuple[Session, dict[str, RunPoint]]:
    """The session and points of production's extraction (``runs.csv``, ``mirror_reflectance.csv``).

    The reference thermocouple's block scatter is recovered from σ_T
    (``σ_T² − offset σ² − calibration σ²``). Pairs come from
    ``mirror_reflectance.csv``; the image-size pair is the in-fit run of the
    other geometry's setpoint seen from both geometries.

    Raises:
        CapaAnalyzeError: The folder lacks ``runs.csv``.
    """
    settings = settings or BlackbodySettings()
    runs_csv = folder / "runs.csv"
    if not runs_csv.is_file():
        raise CapaAnalyzeError(f"{folder} has no runs.csv")
    rows = list(csv.DictReader(runs_csv.open(newline="", encoding="utf-8")))
    pairs: dict[str, str] = {}
    pair_file = folder / "mirror_reflectance.csv"
    if pair_file.is_file():
        for p in csv.DictReader(pair_file.open(newline="", encoding="utf-8")):
            pairs[p["mirror"]] = p["direct"]
    geometry: dict[str, float] = {}
    runs: list[SessionRun] = []
    points: dict[str, RunPoint] = {}
    floor = settings.reference_offset_sigma_c**2 + settings.reference_calibration_sigma_c**2
    for r in rows:
        geometry[r["geometry"]] = float(r["path_m"])
        runs.append(
            SessionRun(
                label=r["label"],
                bundle=r["bundle"],
                view="mirror" if r["view"] == "mirror" else "direct",
                setpoint_c=float(r["setpoint_c"]),
                geometry=r["geometry"],
                in_fit=r["in_fit"] == "True",
                aoi_deg=_float(r["aoi_deg"]),
                pair=pairs.get(r["label"]),
            )
        )
        roi = float(r["roi_mean"])
        points[r["label"]] = RunPoint(
            label=r["label"],
            reference_c=float(r["ai15_c"]),
            reference_block_sigma_c=math.sqrt(max(float(r["sigma_t_k"]) ** 2 - floor, 0.0)),
            walls_c=float(r["walls_c"]),
            rh_percent=float(r["rh_percent"]),
            roi_mean=roi,
            roi_temporal_sigma=float(r["roi_temporal_std"]),
            roi_spatial_sigma=float(r["roi_spatial_std"]),
            roi_other={
                0.2: roi + float(r["roi_02_minus_04"]),
                0.6: roi + float(r["roi_06_minus_04"]),
            },
            details={"source": str(runs_csv), "t_ref_c": float(r["t_ref_c"])},
        )
    counts: dict[str, int] = {}
    for x in runs:
        if x.in_fit:
            counts[x.geometry] = counts.get(x.geometry, 0) + 1
    reference = max(counts, key=lambda g: counts[g])
    pair = None
    others = sorted(g for g in counts if g != reference)
    if others:
        direct = [x for x in runs if x.view == "direct"]
        matches = [
            (n.label, f.label)
            for n in direct
            if n.in_fit and n.geometry == reference
            for f in direct
            if not f.in_fit and f.geometry == others[0] and f.setpoint_c == n.setpoint_c
        ]
        pair = matches[0] if matches else None
    session = Session(
        name=folder.name,
        geometry=geometry,
        reference_geometry=reference,
        image_size_pair=pair,
        runs=tuple(runs),
    )
    return session, points


__all__ = [
    "PRESETS",
    "BlackbodySettings",
    "Calibration",
    "Environment",
    "RunPoint",
    "Session",
    "SessionRun",
    "calibrate",
    "environment",
    "points_from_production",
    "reference_temperature",
    "setpoint",
]
