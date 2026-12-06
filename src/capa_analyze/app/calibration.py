"""Calibration workflows for the command line, the GUI and the API.

``blackbody`` reduces a blackbody session (from its bundles, or from
production's extracted points) and writes production's outputs:

- ``runs.csv``: one row per recording, production's columns (it reads back
  with :func:`capa_analyze.pipeline.calibration.points_from_production`);
- ``mirror_reflectance.csv``: one row per mirror and direct pair;
- ``summary.md``: the fit, the points, the checks, the ROI sensitivity, the
  uncertainty budget and the mirror, in production's tables;
- ``blackbody_calibration_<name>.json``: production's layout (``factory``,
  ``recommended_cal``, ``fit_summary`` with the covariance), which the research
  repo's ``capa_camera_cal.py`` reads.

With a registry folder it also writes a camera entry and a mirror entry.
They take ``applies_from`` in the future by default, so no run already
recorded resolves to them and no existing result moves. The
emissivity curve names the calibration it was extracted with, so runs from
``applies_from`` on need a curve re-extracted with the new entries
(``calibrate emissivity``) before they get temperatures.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl

from capa_analyze import __version__
from capa_analyze.bundle import Run
from capa_analyze.core.errors import CapaAnalyzeError, MissingCapabilityError
from capa_analyze.instrument import (
    BUILTIN,
    CameraEntry,
    EmissivityEntry,
    LoadedEntry,
    MirrorEntry,
    Registry,
)
from capa_analyze.instrument.models import PLANCK_KEYS
from capa_analyze.instrument.write import write_entry
from capa_analyze.methods.radiometry import emissivity as em_lookup
from capa_analyze.methods.roi.ellipse import ellipse_mask
from capa_analyze.pipeline import calibration as cal
from capa_analyze.pipeline import slug as slug_mod
from capa_analyze.pipeline import slug_bundle
from capa_analyze.pipeline.blackbody_runs import load_session, points_from_bundles, resolve_bundle
from capa_analyze.pipeline.sources import open_ir
from capa_analyze.plotting import slug as plot_slug
from capa_analyze.plotting.figures import save as plot_save
from capa_analyze.plotting.figures import style as plot_style

Progress = Callable[[int, int, str], None]


@dataclass(frozen=True, slots=True)
class CameraIdentity:
    """The camera a calibration is for."""

    model: str
    serial: str
    lens: str
    range_k: tuple[float, float]


@dataclass(frozen=True, eq=False)
class BlackbodyOutcome:
    """What a blackbody calibration wrote.

    Attributes:
        calibration: The reduced session.
        files: Output files written.
        entries: Registry entries written.
        measured_on: Date of the last recording.
        notes: Things the person should know (the consistency rule).
    """

    calibration: cal.Calibration
    files: list[Path]
    entries: list[LoadedEntry] = field(default_factory=list)
    measured_on: date | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Plain data for ``--json``."""
        c = self.calibration
        best = c.fit.best
        return {
            "recommended": c.fit.recommended,
            "response": {k: best.response[k] for k in ("R1", "B", "O")},
            "sigma": dict(zip(best.params, best.sigma.tolist(), strict=True)),
            "rms_kelvin": best.rms_kelvin,
            "rms_counts": best.rms_counts,
            "f_p_value": c.fit.f_test["f_p_value"],
            "fit_points": len(c.fit_labels),
            "mirror": None
            if c.mirror is None
            else {"rho": c.mirror.rho, "sigma_rho": c.mirror.sigma_rho},
            "files": [str(f) for f in self.files],
            "entries": [
                {"id": e.id, "path": str(e.path), "sha256": e.digest} for e in self.entries
            ],
            "measured_on": None if self.measured_on is None else self.measured_on.isoformat(),
            "notes": self.notes,
        }


# Outputs


def _num(v: Any) -> Any:
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    return v


def run_rows(c: cal.Calibration) -> list[dict[str, Any]]:
    """One row per recording, production's ``runs.csv`` columns."""
    fit_by_label = {s.label: s for s in c.fit.setpoints}
    check_by_label = {s.label: s for s in c.checks}
    rows = []
    for run in c.session.runs:
        p = c.points[run.label]
        d = p.details
        t_ref, sig_t, corr = cal.reference_temperature(p, c.settings)
        dist = c.session.geometry[run.geometry]
        env = cal.environment(p, dist, c.factory)
        s = fit_by_label.get(run.label) or check_by_label.get(run.label)
        gaps = d.get("gaps", [])
        rows.append(
            {
                "label": run.label,
                "bundle": d.get("bundle", run.bundle),
                "view": run.view,
                "setpoint_c": run.setpoint_c,
                "geometry": run.geometry,
                "path_m": dist,
                "aoi_deg": run.aoi_deg,
                "in_fit": run.in_fit,
                "ai15_c": p.reference_c,
                "ai15_std": d.get("reference_std_c"),
                "ai15_drift_c_per_min": d.get("reference_drift_c_per_min"),
                "ref_correction_c": corr,
                "t_ref_c": t_ref,
                "sigma_t_k": sig_t,
                "walls_c": p.walls_c,
                "spare_c": d.get("spare_c"),
                "rh_percent": p.rh_percent,
                "tau": env.tau,
                "roi_mean": p.roi_mean,
                "roi_temporal_std": p.roi_temporal_sigma,
                "roi_spatial_std": p.roi_spatial_sigma,
                "roi_02_minus_04": p.roi_other[0.2] - p.roi_mean if 0.2 in p.roi_other else None,
                "roi_06_minus_04": p.roi_other[0.6] - p.roi_mean if 0.6 in p.roi_other else None,
                "drift_counts_per_min": d.get("drift_counts_per_min"),
                "bg_median": d.get("bg_median"),
                "aperture_px": d.get("aperture_px"),
                "cx": d.get("cx"),
                "cy": d.get("cy"),
                "axis_ratio": d.get("axis_ratio"),
                "edge_px": d.get("edge_px"),
                "falloff_06r_pct": d.get("falloff_06r_pct"),
                "n_gaps": len(gaps),
                "gap_steps": ";".join(f"{g['step']:+.1f}" for g in gaps),
                "n_jumps": d.get("n_jumps"),
                "frame_max": d.get("frame_max"),
                "size_correction_counts": c.size_corrections.get(run.label, 0.0),
                "resid_counts": None if s is None else c.fit.residual_counts(s),
                "resid_k": None if s is None else c.fit.residual_kelvin(s),
            }
        )
    return rows


def _csv(rows: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    if rows:
        w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows([{k: _num(v) for k, v in r.items()} for r in rows])
    return buf.getvalue()


def summary(c: cal.Calibration) -> str:
    """``summary.md`` in production's tables."""
    fit, best = c.fit, c.fit.best
    m2, m3 = fit.models["2p"], fit.models["3p"]
    lines = [
        f"# Blackbody calibration {c.session.name} — summary",
        "",
        f"Recommended model: **{fit.recommended}** (F-test p = {fit.f_test['f_p_value']:.3g}); "
        f"rms {best.rms_counts:.1f} counts / {best.rms_kelvin:.3f} K over {len(c.fit_labels)} "
        f"points (2p: {m2.rms_kelvin:.3f} K, 3p: {m3.rms_kelvin:.3f} K).",
        "",
        "| param | factory | new | σ |",
        "|---|---|---|---|",
    ]
    for k in ("R1", "B", "O"):
        sig = best.sigma[best.params.index(k)] if k in best.params else float("nan")
        lines.append(f"| {k} | {c.factory[k]:.4f} | {best.response[k]:.4f} | {sig:.4f} |")
    if c.image_size_factor is not None:
        corr = ", ".join(f"{k}: {v:+.1f} counts" for k, v in c.size_corrections.items())
        lines += [
            "",
            f"Image-size factor {c.session.image_size_pair[1] if c.session.image_size_pair else ''} → "
            f"{c.session.reference_geometry}: {100 * c.image_size_factor:+.3f} % of contrast "
            f"(applied to {corr}).",
        ]
    lines += [
        "",
        "## Fit points",
        "",
        "| run | T_ref °C | σ_T | ai15 | corr | walls | S | σ_S | τ | resid counts | resid K |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in fit.setpoints:
        p = c.points[s.label]
        _, _, corr_c = cal.reference_temperature(p, c.settings)
        lines.append(
            f"| {s.label} | {s.temperature_k - cal.KELVIN:.3f} | {s.temperature_sigma_k:.3f} | "
            f"{p.reference_c:.3f} | {corr_c:.2f} | {p.walls_c:.2f} | {s.signal:.1f} | "
            f"{s.signal_sigma:.1f} | {s.tau:.4f} | {fit.residual_counts(s):+.1f} | "
            f"{fit.residual_kelvin(s):+.3f} |"
        )
    lines += [
        "",
        "## Check runs (not in the fit)",
        "",
        "| run | T_ref °C | S | resid counts | resid K | note |",
        "|---|---|---|---|---|---|",
    ]
    for s in c.checks:
        note = c.session.run(s.label).note
        lines.append(
            f"| {s.label} | {s.temperature_k - cal.KELVIN:.3f} | {s.signal:.1f} | "
            f"{fit.residual_counts(s):+.1f} | {fit.residual_kelvin(s):+.3f} | {note} |"
        )
    if c.roi_refits:
        temps = [str(int(t)) for t in c.settings.budget_temperatures_c]
        lines += [
            "",
            "## ROI sensitivity",
            "",
            "| ROI | refit rms K | " + " | ".join(f"ΔT@{t}" for t in temps) + " |",
            "|---|---|" + "---|" * len(temps),
        ]
        for frac, f in c.roi_refits.items():
            lines.append(
                f"| {frac} r | {f['rms_kelvin']:.3f} | "
                + " | ".join(f"{f['delta_t_at'][t]:+.3f}" for t in temps)
                + " |"
            )
    lines += [
        "",
        "## Uncertainty budget (1σ, K)",
        "",
        "| T °C | " + " | ".join(c.budget[0]["terms"]) + " | total |",
        "|---|" + "---|" * (len(c.budget[0]["terms"]) + 1),
    ]
    for b in c.budget:
        lines.append(
            f"| {b['t_c']:.0f} | "
            + " | ".join(f"{v:.2f}" for v in b["terms"].values())
            + f" | {b['total']:.2f} |"
        )
    if c.mirror is not None:
        m = c.mirror
        lines += [
            "",
            "## Mirror reflectance",
            "",
            f"**ρ = {m.rho:.4f} ± {m.sigma_rho:.4f}** "
            f"({c.settings.hot_from_c:.0f}–640 °C pairs, weighted; all-point weighted "
            f"{m.rho_all_points_weighted:.4f}; hot-pair scatter {m.hot_scatter:.4f}).",
            "",
            "| mirror | direct | AOI | T_m °C | ρ_pair | σ | ρ_model | ρ_simple | shift counts |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for pair in m.pairs:
            t_m = cal.reference_temperature(c.points[pair.mirror], c.settings)[0]
            aoi = "" if pair.aoi_deg is None else f"{pair.aoi_deg:g}"
            lines.append(
                f"| {pair.mirror} | {pair.direct} | {aoi} | {t_m:.2f} | {pair.rho_pair:.4f} | "
                f"{pair.sigma_rho:.4f} | {pair.rho_model:.4f} | {pair.rho_simple:.4f} | "
                f"{pair.shift_counts:+.1f} |"
            )
    return "\n".join(lines) + "\n"


def calibration_json(c: cal.Calibration) -> dict[str, Any]:
    """Production's calibration JSON layout (what ``capa_camera_cal.py`` reads)."""
    fit = c.fit
    out: dict[str, Any] = {
        "factory": c.factory,
        "corrected_2p": fit.models["2p"].response,
        "corrected_3p": fit.models["3p"].response,
        "recommended": fit.recommended,
        "recommended_cal": fit.best.response,
        "fit_summary": {
            name: {
                "params": list(m.params),
                "rms_counts": m.rms_counts,
                "rms_kelvin": m.rms_kelvin,
                "param_sigma": m.sigma.tolist(),
                "param_covariance": m.covariance.tolist(),
                "statistics": m.statistics,
            }
            for name, m in fit.models.items()
        }
        | {"f_test_2p_vs_3p": fit.f_test},
        "setpoints": [
            {
                "label": s.label,
                "temperature_c": s.temperature_k - cal.KELVIN,
                "temperature_uncertainty_k": s.temperature_sigma_k,
                "mean_signal": s.signal,
                "combined_signal_uncertainty": s.signal_sigma,
                "tau": s.tau,
                "s_atm": s.s_atm,
                "size_correction_counts": c.size_corrections.get(s.label, 0.0),
                "resid_counts": fit.residual_counts(s),
                "resid_k": fit.residual_kelvin(s),
            }
            for s in fit.setpoints
        ],
        "check_runs": [
            {
                "label": s.label,
                "temperature_c": s.temperature_k - cal.KELVIN,
                "mean_signal": s.signal,
                "resid_counts": fit.residual_counts(s),
                "resid_k": fit.residual_kelvin(s),
            }
            for s in c.checks
        ],
        "environment": {
            "epsilon_bb": fit.epsilon,
            "sigma_epsilon_bb": fit.sigma_epsilon,
            "ambient": "wall thermocouples per run",
            "distance_m": c.session.geometry,
            "roi_fraction": c.settings.roi_fraction,
        },
        "provenance": {
            "tool": f"capa-analyze {__version__}",
            "session": c.session.name,
            "settings": c.settings.model_dump(mode="json"),
            "image_size_factor": c.image_size_factor,
            "reference_temperature": (
                f"reference − {c.settings.reference_offset_c}·S({c.settings.reference_room_c} °C)"
                "/S(T) °C (fixed emf on the Type S curve)"
            ),
        },
        "roi_sensitivity": {"per_point_equivalent_k": c.roi_sensitivity, "refits": c.roi_refits},
        "uncertainty_budget_k": c.budget,
    }
    if c.mirror is not None:
        out["mirror"] = {
            "rho": c.mirror.rho,
            "sigma_rho": c.mirror.sigma_rho,
            "rho_all_points_weighted": c.mirror.rho_all_points_weighted,
            "hot_scatter": c.mirror.hot_scatter,
            "pairs": [vars_of(p) for p in c.mirror.pairs],
        }
    return out


def vars_of(obj: Any) -> dict[str, Any]:
    """A slotted dataclass's fields as a dict."""
    return {k: getattr(obj, k) for k in obj.__slots__}


def write_outputs(c: cal.Calibration, folder: Path) -> list[Path]:
    """Write ``runs.csv``, ``mirror_reflectance.csv``, ``summary.md`` and the JSON."""
    folder.mkdir(parents=True, exist_ok=True)
    files = [folder / "runs.csv", folder / "summary.md"]
    files[0].write_text(_csv(run_rows(c)), encoding="utf-8")
    files[1].write_text(summary(c), encoding="utf-8")
    if c.mirror is not None:
        path = folder / "mirror_reflectance.csv"
        path.write_text(_csv([vars_of(p) for p in c.mirror.pairs]), encoding="utf-8")
        files.append(path)
    path = folder / f"blackbody_calibration_{c.session.name}.json"
    path.write_text(
        json.dumps(calibration_json(c), indent=2, default=_num) + "\n", encoding="utf-8"
    )
    files.append(path)
    return files


# Registry entries


def camera_entry_data(
    c: cal.Calibration,
    camera: CameraIdentity,
    *,
    entry_id: str,
    measured_on: date,
    applies_from: date,
    source: dict[str, str],
) -> dict[str, Any]:
    """The fields of a camera entry for the chosen fit."""
    best = c.fit.best
    return {
        "id": entry_id,
        "kind": "camera",
        "measured_on": measured_on.isoformat(),
        "applies_from": applies_from.isoformat(),
        "description": (
            f"Blackbody fit of the {camera.model.split()[-1]}, {len(best.params)} parameters "
            f"({', '.join(best.params)}) on the {camera.range_k[0] - 273.15:.0f} to "
            f"{camera.range_k[1] - 273.15:.0f} C range block; session {c.session.name}, "
            f"{len(c.fit_labels)} fit points, rms {best.rms_kelvin:.3f} K. Written by "
            f"capa-analyze {__version__}."
        ),
        "source": source,
        "camera": {"model": camera.model, "serial": camera.serial, "lens": camera.lens},
        "range_k": list(camera.range_k),
        "factory": {k: float(c.factory[k]) for k in PLANCK_KEYS},
        "response": {k: float(best.response[k]) for k in PLANCK_KEYS},
        "fitted": list(best.params),
        "covariance": best.covariance.tolist(),
        "rms_kelvin": best.rms_kelvin,
    }


def mirror_entry_data(
    c: cal.Calibration,
    *,
    entry_id: str,
    measured_on: date,
    applies_from: date,
    source: dict[str, str],
) -> dict[str, Any]:
    """The fields of a mirror entry for the measured reflectance."""
    if c.mirror is None:
        raise CapaAnalyzeError("the session has no mirror pairs")
    return {
        "id": entry_id,
        "kind": "mirror",
        "measured_on": measured_on.isoformat(),
        "applies_from": applies_from.isoformat(),
        "description": (
            f"Fold-mirror reflectance in the camera's band from {len(c.mirror.pairs)} mirror and "
            f"direct blackbody pairs (session {c.session.name}); weighted mean of the pairs from "
            f"{c.settings.hot_from_c:.0f} C. Written by capa-analyze {__version__}."
        ),
        "source": source,
        "rho": c.mirror.rho,
        "sigma_rho": c.mirror.sigma_rho,
    }


def check_writable_registry(root: Path) -> None:
    """Refuse the package's own snapshot and a folder that is not a registry.

    Raises:
        CapaAnalyzeError: ``root`` is the shipped snapshot, or holds no entries.
    """
    if root.resolve() == BUILTIN.resolve():
        raise CapaAnalyzeError(
            "the package's own registry is not written; make a copy with "
            "capa-analyze instrument init and write into that"
        )
    if not root.is_dir() or not any(root.rglob("*.toml")):
        raise CapaAnalyzeError(
            f"{root} is not a registry; make one with capa-analyze instrument init <folder>"
        )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def blackbody(
    *,
    session_file: Path | None = None,
    production: Path | None = None,
    out_dir: Path,
    registry: Path | None = None,
    applies_from: date | None = None,
    camera_id: str | None = None,
    mirror_id: str | None = None,
    cache_dir: Path | None = None,
    progress: Progress | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> BlackbodyOutcome:
    """Reduce a blackbody session and write its outputs (and entries).

    Args:
        session_file: The session (TOML) naming the bundles.
        production: Instead, a folder of production's extraction (``runs.csv``,
            ``mirror_reflectance.csv``); the factory constants and the camera
            come from the package's camera entry.
        out_dir: Where the outputs go.
        registry: A registry folder to write the camera and mirror entries into.
        applies_from: First run date the entries apply to; default tomorrow,
            so no run already recorded moves.
        camera_id: Id of the camera entry (default
            ``<model>_<serial>/<YYYY-MM-DD>_blackbody``, the last recording's date).
        mirror_id: Id of the mirror entry (default ``mirror/<measured_on>``).
        cache_dir: Frame index cache.
        progress: Called with done, total and a message.
        cancelled: Polled while frames are read.

    Raises:
        CapaAnalyzeError: Neither or both inputs, or the reduction failed.
        InstrumentError: An entry id already exists.
    """
    if (session_file is None) == (production is None):
        raise CapaAnalyzeError(
            "give a session file or --from-extraction with a folder of extracted points"
        )
    sources: dict[str, str] = {}
    if session_file is not None:
        session = load_session(session_file)
        points, factory, measured_on = points_from_bundles(
            session, session_file, cache_dir=cache_dir, progress=progress, cancelled=cancelled
        )
        camera = _camera_from_bundles(session, session_file)
        sources = {"session": str(session_file), "sha256": _sha256(session_file)}
    else:
        assert production is not None
        session, points = cal.points_from_production(production)
        known = Registry.builtin().entries("camera")[-1].entry
        assert isinstance(known, CameraEntry)
        factory = dict(known.factory)
        camera = CameraIdentity(
            known.camera.model, known.camera.serial, known.camera.lens, known.range_k
        )
        days = sorted(r.bundle[:10] for r in session.runs if r.bundle[:4].isdigit())
        measured_on = date.fromisoformat(days[-1]) if days else date.today()
        runs_csv = production / "runs.csv"
        sources = {"points": str(runs_csv), "sha256": _sha256(runs_csv)}
    result = cal.calibrate(session, points, factory)
    files = write_outputs(result, out_dir)
    outcome = BlackbodyOutcome(result, files, measured_on=measured_on)
    if registry is None:
        return outcome
    check_writable_registry(registry)
    applies = applies_from or (date.today() + timedelta(days=1))
    model_short = camera.model.split()[-1]
    cam_id = camera_id or f"{model_short}_{camera.serial}/{measured_on.isoformat()}_blackbody"
    entries = [
        write_entry(
            registry,
            camera_entry_data(
                result,
                camera,
                entry_id=cam_id,
                measured_on=measured_on,
                applies_from=applies,
                source=sources,
            ),
            header="Camera response: a blackbody fit. Written by capa-analyze calibrate blackbody.",
        )
    ]
    if result.mirror is not None:
        entries.append(
            write_entry(
                registry,
                mirror_entry_data(
                    result,
                    entry_id=mirror_id or f"mirror/{measured_on.isoformat()}",
                    measured_on=measured_on,
                    applies_from=applies,
                    source=sources,
                ),
                header="Mirror reflectance. Written by capa-analyze calibrate blackbody.",
            )
        )
    outcome.entries.extend(entries)
    outcome.notes.append(
        f"Runs from {applies.isoformat()} resolve to {cam_id}"
        + (f" and {entries[1].id}" if len(entries) > 1 else "")
        + ". The emissivity curve names the calibration it was extracted with, so those runs "
        "get temperatures only once a curve is re-extracted with these entries (capa-analyze "
        "calibrate emissivity)."
    )
    return outcome


def _camera_from_bundles(session: cal.Session, session_file: Path) -> CameraIdentity:
    first = session.runs[0]
    run = Run.open(resolve_bundle(session_file, first.bundle))
    with open_ir(run) as src:
        h = src.header
        if h is None:
            raise CapaAnalyzeError(f"{first.label}: the IR file has no camera constants")
        return CameraIdentity(
            h.model, h.serial, h.lens, (round(h.range_min_k, 2), round(h.range_max_k, 2))
        )


# Emissivity


@dataclass(frozen=True, eq=False)
class EmissivityOutcome:
    """What an emissivity extraction made.

    Attributes:
        extraction: The rows' emissivity and 1 sigma.
        files: Output files written.
        entry: The registry entry written, if any.
        notes: Things the person should know.
        facts: How a bundle's rows were made (empty for other sources).
    """

    extraction: slug_mod.SlugExtraction
    files: list[Path]
    entry: LoadedEntry | None = None
    notes: list[str] = field(default_factory=list)
    facts: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Plain data for ``--json``."""
        x = self.extraction
        v = x.valid
        return {
            "rows": len(x.rows),
            "valid": int(v.sum()),
            "camera": x.camera.id,
            "mirror": x.mirror.id,
            "rho": x.mirror.rho,
            "rh_percent": x.rh_percent,
            "distance_m": x.distance_m,
            "eps_median_valid": float(np.median(x.eps[v])) if v.any() else None,
            "sigma_median_valid": float(np.median(x.sigma[v])) if v.any() else None,
            "table_windows": list(x.windows),
            "windows": slug_mod.window_summary(x),
            "bundle": self.facts or None,
            "files": [str(f) for f in self.files],
            "entry": None
            if self.entry is None
            else {"id": self.entry.id, "path": str(self.entry.path), "sha256": self.entry.digest},
            "notes": self.notes,
        }


def _latest(reg: Registry, kind: str) -> LoadedEntry:
    items = reg.entries(kind)
    if not items:
        raise CapaAnalyzeError(f"the registry at {reg.root} has no {kind} entry")
    return items[-1]


def _mirror_with_rho(reg: Registry, rho: float) -> MirrorEntry:
    for item in reg.entries("mirror"):
        if isinstance(item.entry, MirrorEntry) and abs(item.entry.rho - rho) <= 1e-12:
            return item.entry
    raise CapaAnalyzeError(f"no mirror entry in {reg.root} has rho {rho}")


def _camera_and_mirror(
    reg: Registry, camera_id: str | None, mirror_id: str | None
) -> tuple[CameraEntry, MirrorEntry]:
    camera = (reg.get(camera_id) if camera_id else _latest(reg, "camera")).entry
    mirror = (reg.get(mirror_id) if mirror_id else _latest(reg, "mirror")).entry
    if not isinstance(camera, CameraEntry) or not isinstance(mirror, MirrorEntry):
        raise CapaAnalyzeError("--camera must name a camera entry and --mirror a mirror entry")
    return camera, mirror


def emissivity(
    *,
    production: Path | None = None,
    entry: str | None = None,
    bundle: Path | None = None,
    registry: Path | None = None,
    camera_id: str | None = None,
    mirror_id: str | None = None,
    rh_percent: float | None = None,
    distance_m: float | None = None,
    measured_on: date | None = None,
    applies_from: date | None = None,
    entry_id: str | None = None,
    out_dir: Path | None = None,
    write: bool = False,
    windows: tuple[str, ...] | None = None,
    tip_px: tuple[float, float] | None = None,
    radius_mm: float | None = None,
    tc_lag_s: float | None = None,
    exclude_s: tuple[tuple[float, float], ...] | None = None,
    background: Literal["fraction_table", "camera_bands"] = "fraction_table",
    cache_dir: Path | None = None,
    threads: int = 1,
    progress: Progress | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> EmissivityOutcome:
    """Extract the paint emissivity with a camera and mirror entry.

    Args:
        production: Production's ``extract_emissivity.csv`` (every row; its
            sibling ``extract_emissivity.json`` gives humidity and distance), or
            the one a bundle extraction wrote.
        entry: Instead, an emissivity entry whose rows are re-extracted.
        bundle: Instead, a slug run's bundle (``pipeline.slug_bundle``); its
            camera and mirror are those resolved for its date unless given.
        registry: Where the camera and mirror entries are looked up and, with
            ``write``, the new entry goes (default the package's snapshot,
            read only).
        camera_id: The camera entry (default the registry's latest, or the
            run's for a bundle).
        mirror_id: The mirror entry (default likewise).
        rh_percent: Humidity of the slug run, % (a bundle's room sensor by default).
        distance_m: Total path of the slug run, m (the rig's, for a bundle).
        measured_on: Date of the slug run (from ``entry`` or the bundle by default).
        applies_from: First run date the new entry is for; default the later
            of tomorrow and the camera's and mirror's own ``applies_from``.
        entry_id: Id of the new entry.
        out_dir: Write every row's emissivity, 1 sigma and validity here (and,
            for a bundle, its rows, frames, windows and figures).
        write: Add the entry to ``registry``.
        windows: The windows whose rows go in the table (rows with window
            labels only); default the steady holds.
        tip_px: A bundle's thermocouple tip ``(x, y)``, pixels; default the face's centre.
        radius_mm: Radius of a bundle's region around the tip, mm.
        tc_lag_s: A bundle's slug thermocouple lag to take off, s.
        exclude_s: Spans of a bundle's run clock, s, whose rows stay out of the table.
        background: A bundle's reflected background: ``fraction_table``, or
            ``camera_bands`` (the run's own cavity bands, seen from the region;
            the rows then carry the cavity surfaces' term).
        cache_dir: Folder for a bundle's frame index cache.
        threads: Threads of a bundle's frame pass.
        progress: Called as a bundle's frames are read.
        cancelled: Polled between blocks of frames.

    Raises:
        CapaAnalyzeError: Not exactly one input, a missing date or setting.
        InstrumentError: The entry id exists.
    """
    if sum(x is not None for x in (production, entry, bundle)) != 1:
        raise CapaAnalyzeError("give one of --from-bundle, --from-extraction or --from-entry")
    if bundle is None and (tc_lag_s or exclude_s):
        raise CapaAnalyzeError("--tc-lag and --exclude work on a bundle (--from-bundle)")
    for start, end in exclude_s or ():
        if not end > start:
            raise CapaAnalyzeError(f"an excluded span must end after it starts, not {start}-{end}")
    reg = Registry(registry) if registry is not None else Registry.builtin()
    settings = slug_mod.SlugSettings(windows=windows) if windows else slug_mod.SlugSettings()
    notes: list[str] = []
    found: slug_bundle.BundleRows | None = None
    if bundle is not None:
        run = Run.open(bundle)
        pins = {k: v for k, v in (("camera", camera_id), ("mirror", mirror_id)) if v}
        defaults = slug_bundle.BundleSettings()
        found = slug_bundle.rows_from_bundle(
            run,
            reg,
            windows=settings.windows,
            settings=slug_bundle.BundleSettings(
                tip_px=tip_px,
                radius_mm=radius_mm if radius_mm is not None else defaults.radius_mm,
                tc_lag_s=float(tc_lag_s or 0.0),
                exclude_s=tuple(exclude_s or ()),
                background=background,
            ),
            pins=pins or None,
            cache_dir=cache_dir,
            threads=threads,
            progress=progress,
            cancelled=cancelled,
        )
        rows = found.rows
        camera, mirror = found.instruments.camera, found.instruments.mirror
        rh: float | None = rh_percent if rh_percent is not None else found.rh_percent
        dist: float | None = distance_m if distance_m is not None else found.distance_m
        sample = run.manifest.sample
        name = sample.id if sample is not None and sample.id else run.run_id
        region = found.region.facts()
        source = {
            "bundle": run.run_id,
            "seal_digest": run.identity.seal_digest or "",
            "windows": ",".join(settings.windows),
            "region": (
                f"{region['radius_mm']} mm around the thermocouple tip at "
                f"({region['tip_px'][0]}, {region['tip_px'][1]}) px, {region['pixels']} px"
            ),
        }
        if tc_lag_s:
            source["thermocouple_lag_s"] = f"{tc_lag_s:g}"
        if exclude_s:
            source["excluded_s"] = ",".join(f"{a:g}-{b:g}" for a, b in exclude_s)
        bg_facts = found.facts.get("background", {})
        if bg_facts.get("provider") == "camera_bands":
            cav = bg_facts["cavity"]
            source["background"] = (
                "the run's own camera bands (the cavity bands stage on its IR frames, opening "
                f"{cav['geometry']['r0_px']:.3f} px, image scale {cav['holder']['scale']:.5f}), "
                f"seen from the region, on {bg_facts['rows_covered']} rows; the fraction table "
                "on the rest"
            )
            source["band_table_sha256"] = bg_facts["band_table_sha256"]
            source["surfaces_sigma"] = bg_facts["surfaces_sigma"]
        day = measured_on or run.clock.started_utc.date()
        notes.extend(found.notes)
    elif production is not None:
        camera, mirror = _camera_and_mirror(reg, camera_id, mirror_id)
        rows = slug_mod.rows_from_production(production)
        meta_path = production.with_suffix(".json")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        rh = rh_percent if rh_percent is not None else meta.get("rh_percent")
        dist = distance_m if distance_m is not None else meta.get("distance_m")
        name = production.parent.name
        source = {"file": str(production), "sha256": _sha256(production)}
        if measured_on is None:
            raise CapaAnalyzeError("give the slug run's date (--measured-on)")
        day = measured_on
    else:
        assert entry is not None
        camera, mirror = _camera_and_mirror(reg, camera_id, mirror_id)
        loaded = reg.get(entry)
        em_entry = loaded.entry
        if not isinstance(em_entry, EmissivityEntry):
            raise CapaAnalyzeError(f"{entry} is not an emissivity entry")
        rows, stored = slug_mod.rows_from_entry(loaded)
        if rows.sigma_surfaces is None:
            # Recover the cavity surfaces' term from the stored 1 sigma and its
            # radiometric part under the entry's own calibration and mirror.
            old_cam = reg.get(em_entry.calibration).entry
            assert isinstance(old_cam, CameraEntry)
            old = slug_mod.extract(
                rows,
                old_cam,
                _mirror_with_rho(reg, em_entry.rho),
                rh_percent=em_entry.rh_percent,
                distance_m=em_entry.distance_m,
            )
            rows = slug_mod.SlugRows(
                **{
                    **vars_of_rows(rows),
                    "sigma_surfaces": slug_mod.surfaces_from(stored, old.sigma_radiometric),
                }
            )
            notes.append(
                f"{entry}'s table has no surfaces column; that term was recovered from its "
                "stored 1 sigma (blocks over its valid rows only)."
            )
        rh = rh_percent if rh_percent is not None else em_entry.rh_percent
        dist = distance_m if distance_m is not None else em_entry.distance_m
        name = entry.split("/")[-1]
        source = {"entry": entry, "sha256": loaded.digest}
        day = measured_on or em_entry.measured_on
    if rh is None or dist is None:
        raise CapaAnalyzeError("give the slug run's humidity (--rh) and path (--distance)")
    x = slug_mod.extract(
        rows, camera, mirror, rh_percent=float(rh), distance_m=float(dist), settings=settings
    )
    if rows.window is not None and not x.valid.any():
        notes.append(
            f"No row of the {', '.join(settings.windows)} windows is usable; the table is empty."
        )
    files: list[Path] = []
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "emissivity_rows.csv"
        columns: dict[str, Any] = {
            "t_s": rows.t_s,
            "T_tc_K": rows.t_tc_k,
            "eps": x.eps,
            "eps_1sigma": x.sigma,
            "eps_1sigma_radiometric": x.sigma_radiometric,
            "tau_half_path": x.tau_half,
            "valid": x.valid,
        }
        if rows.window is not None:
            columns.update({"usable": x.usable, "window": rows.window, "window_n": rows.window_n})
        if rows.excluded is not None:
            columns["excluded"] = rows.excluded
        pl.DataFrame(columns).write_csv(path)
        files.append(path)
        if rows.window is not None:
            path = out_dir / "windows.csv"
            pl.DataFrame(slug_mod.window_summary(x)).write_csv(path)
            files.append(path)
        if found is not None:
            files.extend(_bundle_outputs(out_dir, found, x, notes))
    facts = found.facts if found is not None else {}
    outcome = EmissivityOutcome(x, files, notes=notes, facts=facts)
    if not write:
        return outcome
    if registry is None:
        raise CapaAnalyzeError("give the registry folder to write the entry into (--registry)")
    check_writable_registry(registry)
    applies = applies_from or max(
        date.today() + timedelta(days=1), camera.applies_from, mirror.applies_from
    )
    base = name if name.startswith("paint") else f"paint_{name}"
    new_id = entry_id or f"emissivity/{base}_{camera.measured_on.isoformat()}"
    taken = f", the {', '.join(x.windows)} windows" if x.windows else ""
    if source.get("thermocouple_lag_s"):
        taken += f", the slug thermocouple's {source['thermocouple_lag_s']} s lag taken off"
    if source.get("excluded_s"):
        taken += f", rows in {source['excluded_s']} s left out"
    if source.get("band_table_sha256"):
        taken += ", the reflected background from the run's own camera bands"
    data = slug_mod.entry_data(
        x,
        entry_id=new_id,
        table=new_id.split("/")[-1] + ".csv",
        measured_on=day.isoformat(),
        applies_from=applies.isoformat(),
        description=(
            f"Paint emissivity extracted with {camera.id} and {mirror.id} (rho {mirror.rho:.6g}) "
            f"from {rows.source}{taken}; {int(x.valid.sum())} valid rows. Written by "
            f"capa-analyze {__version__}."
        ),
        source=source,
    )
    written = write_entry(
        registry,
        data,
        header="Paint emissivity extraction. Written by capa-analyze calibrate emissivity.",
        table=slug_mod.table_csv(x),
    )
    problems = Registry(registry).resolve(applies).problems()
    notes.append(
        f"Runs from {applies.isoformat()} resolve to {written.id}"
        + (": consistent." if not problems else f"; still inconsistent: {' '.join(problems)}")
    )
    return EmissivityOutcome(x, files, written, notes, facts)


def _bundle_outputs(
    out_dir: Path,
    found: slug_bundle.BundleRows,
    x: slug_mod.SlugExtraction,
    notes: list[str],
) -> list[Path]:
    """A bundle's rows (readable by ``--from-extraction``), frames and figures."""
    rows = found.rows
    files: list[Path] = []
    path = out_dir / "extract_emissivity.csv"
    table: dict[str, Any] = {
        "t_s": rows.t_s,
        "T_tc_K": rows.t_tc_k,
        "s_tot": rows.s_tot,
        "s_tot_sem": rows.s_tot_sem,
        "T_amb_eff_K": rows.t_amb_eff_k,
        "T_atm_K": rows.t_atm_k,
        "T_mirror_K": rows.t_mirror_k,
        "window": rows.window,
        "window_n": rows.window_n,
        "frames": found.row_frames,
        "T_wall_K": found.t_wall_k,
    }
    if rows.excluded is not None:
        table["excluded"] = rows.excluded
    pl.DataFrame(table).write_csv(path)
    files.append(path)
    path = out_dir / "extract_emissivity.json"
    meta = {
        "rh_percent": found.rh_percent,
        "distance_m": found.distance_m,
        "written_by": f"capa-analyze {__version__} calibrate emissivity --from-bundle",
        **found.facts,
    }
    path.write_text(json.dumps(meta, indent=2, default=str) + "\n", encoding="utf-8")
    files.append(path)
    path = out_dir / "roi_frames.parquet"
    found.frames.write_parquet(path)
    files.append(path)
    try:
        files.extend(_bundle_figures(out_dir, found, x))
    except MissingCapabilityError as exc:
        notes.append(f"No figures: {exc}")
    return files


def _bundle_figures(
    out_dir: Path, found: slug_bundle.BundleRows, x: slug_mod.SlugExtraction
) -> list[Path]:
    reg = found.region
    rows = found.rows
    run_id = rows.source
    facts = reg.facts()
    face = ellipse_mask(reg.mask.shape, reg.face)
    paint = found.instruments.paint_rows
    floor = found.instruments.rig.optical_path.t_amb_k_default + 55.0
    curve, _ = em_lookup.build_curve(paint.t_tc_k, paint.eps, floor)
    in_use = found.instruments.loaded("emissivity").id
    meta = {"Title": run_id, "Subject": "Paint emissivity extraction"}
    files: list[Path] = []
    with plot_style():
        fig = plot_slug.region_figure(
            reg.hot,
            reg.cold,
            face,
            reg.mask,
            reg.excluded,
            reg.tip,
            reg.radius_px,
            title=(
                f"{run_id}: region {facts['radius_mm']:.1f} mm ({reg.radius_px:.1f} px) around "
                f"the thermocouple tip at ({reg.tip[0]:.1f}, {reg.tip[1]:.1f}) px, "
                f"{facts['pixels']} px; hatched: left out (rise more than "
                f"{100 * found.facts['uniform_tolerance']:.0f} % off the face's median, "
                f"{found.facts['exclude_margin_px']} px margin)"
            ),
            hot_label=f"{reg.hot_window} (vs {reg.cold_window})",
        )
        files.append(plot_save(fig, out_dir / "region.png", meta))
        assert rows.window is not None and rows.window_n is not None
        fig = plot_slug.emissivity_figure(
            rows.t_tc_k,
            x.eps,
            rows.window,
            rows.window_n,
            x.usable,
            x.valid,
            title=(
                f"{run_id} with {x.camera.id} and {x.mirror.id}; table: "
                f"{', '.join(x.windows)} ({int(x.valid.sum())} rows)"
            ),
            reference=(curve.t_k, curve.eps, f"{in_use} (in use)"),
        )
        files.append(plot_save(fig, out_dir / "emissivity.png", meta))
    return files


def vars_of_rows(rows: slug_mod.SlugRows) -> dict[str, Any]:
    """A rows object's fields."""
    return {k: getattr(rows, k) for k in rows.__dataclass_fields__}


__all__ = [
    "BlackbodyOutcome",
    "CameraIdentity",
    "EmissivityOutcome",
    "blackbody",
    "calibration_json",
    "camera_entry_data",
    "emissivity",
    "mirror_entry_data",
    "run_rows",
    "summary",
    "write_outputs",
]
