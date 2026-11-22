"""One blackbody recording's point, and a session file's runs.

:func:`extract_point` reduces a blackbody bundle (``run.kind ==
"blackbody_calibration"``) as production did:

1. The aperture from the mean of the first 300 frames
   (``methods.roi.aperture.threshold_aperture``).
2. ROI circles of 0.4 (and 0.2, 0.6) × the aperture radius at its centre; the
   background beyond 2.5 radii.
3. Every physical frame: each ROI's mean, the main ROI's spatial standard
   deviation, the background median, the running mean frame.
4. The frame clock (rows in order; frames past its end at 30 Hz): the drift,
   the gaps longer than 0.1 s with the signal step across each, and jumps
   larger than 8 MADs of the frame-to-frame change.
5. The reference thermocouple (role ``blackbody_temperature``) and the walls
   (``outer_wall``, ``inner_wall``) over the whole recording, relative to the
   first frame; the reference's scatter in 20 s blocks.
6. The humidity entered by hand (``sample.extra.lab_rh_percent``).

:func:`load_session` reads a session file (TOML) and :func:`points_from_bundles`
extracts every run's point and the camera's factory constants, which must be
the same in every run.

Production: capa-tools ``examples/calibrate_blackbody_bundles.py``
(``process_run``, ``_tc_stats``, ``RUNS``, ``GEOMETRY``). It read the
thermocouples from ``device_records/nidaq_polled.parquet``; capa-analyze reads
the channels their roles name (the same NI 9214 fields).
"""

from __future__ import annotations

import contextlib
import tomllib
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import ValidationError

from capa_analyze.bundle import Run
from capa_analyze.core.errors import CapaAnalyzeError, JobCancelledError
from capa_analyze.core.time import NS_PER_S
from capa_analyze.instrument.models import PLANCK_KEYS
from capa_analyze.ir.fff import CameraHeader
from capa_analyze.methods.roi.aperture import radial_profile, threshold_aperture
from capa_analyze.methods.stats.blocks import block_stats
from capa_analyze.pipeline.calibration import BlackbodySettings, RunPoint, Session
from capa_analyze.pipeline.sources import open_ir

FALLBACK_RATE_HZ = 30.0
"""Frames past the clock's end are placed at this rate (production)."""
JUMP_MADS = 8.0

Progress = Callable[[int, int, str], None]
"""``progress(done, total, message)``."""


def factory_constants(header: CameraHeader) -> dict[str, float]:
    """The Planck and atmosphere constants stored in a frame header."""
    out = {
        "R1": header.r1,
        "R2": header.r2,
        "B": header.b,
        "F": header.f,
        "O": float(header.o),
        "alpha1": header.alpha1,
        "alpha2": header.alpha2,
        "beta1": header.beta1,
        "beta2": header.beta2,
        "X": header.x,
    }
    assert set(out) == set(PLANCK_KEYS)
    return out


def _frame_times(
    index_t_ns: NDArray[np.int64], timed: NDArray[np.int64], n: int
) -> NDArray[np.float64]:
    clock = index_t_ns[timed]
    nf = min(n, clock.size)
    t_rel = np.full(n, np.nan)
    if nf:
        t_rel[:nf] = (clock[:nf] - clock[0]) / NS_PER_S
        if nf < n:
            t_rel[nf:] = t_rel[nf - 1] + np.arange(1, n - nf + 1) / FALLBACK_RATE_HZ
    return t_rel


def extract_point(
    run: Run,
    label: str,
    settings: BlackbodySettings | None = None,
    *,
    camera: str = "ir_cam0",
    cache_dir: Path | None = None,
    progress: Progress | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> tuple[RunPoint, dict[str, float]]:
    """A blackbody recording's point and its camera's factory constants.

    Raises:
        CapaAnalyzeError: The run has no IR frames, no constants, or lacks the
            reference or wall thermocouples.
        JobCancelledError: ``cancelled`` returned True.
    """
    settings = settings or BlackbodySettings()
    with open_ir(run, camera, cache_dir) as source:
        if source.header is None:
            raise CapaAnalyzeError(f"{run.run_id}: the IR file has no camera constants")
        factory = factory_constants(source.header)
        n = source.index.n_physical
        h, w = source.shape
        acc = np.zeros((h, w), dtype=np.float64)
        first = min(settings.aperture_frames, n)
        for block in source.blocks(range(first), 64):
            for f in block:
                acc += f
        aperture = threshold_aperture(acc / first)
        r = aperture.radii((h, w))
        fractions = (settings.roi_fraction, *settings.sensitivity_fractions)
        masks = {frac: r <= frac * aperture.r_px for frac in fractions}
        bgmask = r > settings.background_radius_factor * aperture.r_px
        roi = {frac: np.full(n, np.nan) for frac in fractions}
        spatial = np.full(n, np.nan)
        bg = np.full(n, np.nan)
        acc[:] = 0.0
        frame_max = 0.0
        main_mask = masks[settings.roi_fraction]
        done = 0
        for block in source.blocks(range(n), 64):
            for f in block:
                acc += f
                frame_max = max(frame_max, float(f.max()))
                for frac, m in masks.items():
                    roi[frac][done] = float(f[m].mean())
                spatial[done] = float(f[main_mask].std())
                bg[done] = float(np.median(f[bgmask]))
                done += 1
            if progress is not None:
                progress(done, n, f"{label}: frames")
            if cancelled is not None and cancelled():
                raise JobCancelledError("extracting the blackbody point was cancelled")
        timed = source.index.timed
        t_rel = _frame_times(source.index.t_ns, timed, n)
        first_frame_ns = int(source.index.t_ns[timed[0]]) if timed.size else 0
    mean_frame = acc / n
    profile = radial_profile(mean_frame, aperture)
    main = roi[settings.roi_fraction]
    nf = min(n, timed.size)
    dt = np.diff(t_rel[:nf])
    gaps = []
    for g in np.where(dt > settings.gap_s)[0]:
        before = main[max(0, g - settings.step_window) : g + 1]
        after = main[g + 1 : g + 1 + settings.step_window]
        step = (
            float(np.nanmean(after) - np.nanmean(before))
            if after.size and before.size
            else float("nan")
        )
        gaps.append({"frame": int(g), "t_s": float(t_rel[g]), "gap_s": float(dt[g]), "step": step})
    dm = np.diff(main)
    mad = float(np.median(np.abs(dm - np.median(dm))) * 1.4826)
    jumps = int(np.count_nonzero(np.abs(dm) > JUMP_MADS * mad))

    def stats(role: str) -> Any:
        try:
            series = run.role(role)
        except KeyError as exc:
            raise CapaAnalyzeError(f"{run.run_id}: {exc}") from exc
        t = (series.t_ns - first_frame_ns) / NS_PER_S
        return block_stats(t, series.values, settings.block_s)

    reference = stats("blackbody_temperature")
    walls = [stats("outer_wall").mean, stats("inner_wall").mean]
    spare = None
    with contextlib.suppress(CapaAnalyzeError):  # the spare probe is optional
        spare = stats("spare_temperature").mean
    extra = run.manifest.sample.extra if run.manifest.sample else {}
    rh = extra.get("lab_rh_percent")
    point = RunPoint(
        label=label,
        reference_c=reference.mean,
        reference_block_sigma_c=reference.block_std,
        walls_c=float(np.mean(walls)),
        rh_percent=float(rh) if rh is not None else settings.default_rh_percent,
        roi_mean=float(np.nanmean(main)),
        roi_temporal_sigma=float(np.nanstd(main)),
        roi_spatial_sigma=float(np.nanmean(spatial)),
        roi_other={f: float(np.nanmean(roi[f])) for f in settings.sensitivity_fractions},
        details={
            "bundle": run.run_id,
            "frames": n,
            "aperture_px": aperture.d_eq_px,
            "cx": aperture.cx,
            "cy": aperture.cy,
            "axis_ratio": aperture.axis_ratio,
            "bg_median": float(np.median(mean_frame)),
            "edge_px": profile.edge_px,
            "falloff_06r_pct": 100 * profile.falloff_06r,
            "drift_counts_per_min": float(np.polyfit(t_rel, main, 1)[0] * 60.0),
            "gaps": gaps,
            "n_jumps": jumps,
            "frame_max": frame_max,
            "reference_std_c": reference.std,
            "reference_drift_c_per_min": reference.slope_per_min,
            "spare_c": spare,
            "rh_entered": rh is not None,
        },
    )
    return point, factory


def load_session(path: Path) -> Session:
    """Read a session file (TOML).

    Raises:
        CapaAnalyzeError: It cannot be read or is not a valid session.
    """
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise CapaAnalyzeError(f"cannot read the session file {path}: {exc}") from exc
    try:
        return Session.model_validate(data)
    except ValidationError as exc:
        raise CapaAnalyzeError(f"{path} is not a valid blackbody session: {exc}") from exc


def resolve_bundle(session_file: Path, bundle: str) -> Path:
    """A session run's bundle folder: absolute, or relative to the session file."""
    p = Path(bundle).expanduser()
    return p if p.is_absolute() else (session_file.parent / p).resolve()


def points_from_bundles(
    session: Session,
    session_file: Path,
    *,
    cache_dir: Path | None = None,
    progress: Progress | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> tuple[dict[str, RunPoint], dict[str, float], date]:
    """Every run's point, the factory constants and the last recording date.

    Raises:
        CapaAnalyzeError: A bundle is not a blackbody recording, or the runs'
            factory constants differ (a recording on another range block).
    """
    settings = session.resolved_settings()
    points: dict[str, RunPoint] = {}
    factory: dict[str, float] | None = None
    last: date | None = None
    for i, entry in enumerate(session.runs):
        if progress is not None:
            progress(i, len(session.runs), f"{entry.label}: opening")
        run = Run.open(resolve_bundle(session_file, entry.bundle))
        if run.kind != "blackbody_calibration":
            raise CapaAnalyzeError(
                f"{entry.label}: {run.run_id} is a {run.kind.replace('_', ' ')} run, not a "
                "blackbody calibration (its tags lack 'blackbody')"
            )
        point, constants = extract_point(
            run, entry.label, settings, cache_dir=cache_dir, progress=progress, cancelled=cancelled
        )
        if factory is None:
            factory = constants
        elif constants != factory:
            raise CapaAnalyzeError(
                f"{entry.label}: its factory constants differ from the first run's; every run "
                "of a session must be on the same range block"
            )
        points[entry.label] = point
        day = run.manifest.started_utc.date()
        last = day if last is None or day > last else last
    if factory is None or last is None:
        raise CapaAnalyzeError("the session names no runs")
    return points, factory, last


__all__ = [
    "extract_point",
    "factory_constants",
    "load_session",
    "points_from_bundles",
    "resolve_bundle",
]
