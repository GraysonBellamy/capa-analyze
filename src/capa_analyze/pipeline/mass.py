"""The exposure and mass stages: plain functions in the fixed sequence.

``exposure_stage`` finds when the heater was over the specimen and checks it
against the other sources. ``mass_stage`` despikes the balance, takes the
tare, measures the heater steps, shifts the record to the dry mass, fits the
spline (a keyed product: reused when its inputs are unchanged), evaluates mass
and mass loss rate with their bands at every sample and on the 1 s grid, and
checks closure and the record's end.

Times inside these stages are integer microseconds since the Unix epoch, as
production stamped them, so the samples and the spline basis are production's
to the last bit. Products are on exposure time: seconds from the first balance
sample inside the window.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from capa_analyze.bundle import Run
from capa_analyze.core.errors import CapaAnalyzeError, JobCancelledError
from capa_analyze.core.quality import QaCode, QaItem, Severity
from capa_analyze.core.time import NS_PER_S, RunClock
from capa_analyze.methods.mass import exposure as ex
from capa_analyze.methods.mass import mlr as ml
from capa_analyze.methods.mass import record as rc
from capa_analyze.methods.mass import tare as tr
from capa_analyze.methods.mass.despike import spike_mask
from capa_analyze.methods.mass.smooth import (
    SMOOTHERS,
    FittedSpline,
    PsplineSettings,
    epoch_axis,
    exposure_axis,
    posterior_sd,
)
from capa_analyze.pipeline.products import (
    MASS_FIT,
    MASS_FIT_LIBRARIES,
    ProductStore,
    array_digest,
    library_versions,
    product_key,
)
from capa_analyze.pipeline.recipe import Recipe
from capa_analyze.pipeline.specimen import SpecimenFacts

STAGE_EXPOSURE = "exposure"
STAGE_MASS = "mass"
US = 1_000_000

Say = Callable[[int, int, str], None]


def _s(us: int | None, anchor_us: int) -> float | None:
    return None if us is None else round((us - anchor_us) / US, 6)


@dataclass(frozen=True)
class ExposureResult:
    """The exposure window and what the checks found.

    Attributes:
        window: The window, epoch microseconds.
        anchor_us: Run start, epoch microseconds.
        on_ns: Heater-on time, run nanoseconds (the source's own sample time).
        off_ns: Heater-off time used for the heater steps, run nanoseconds.
        facts: Plain facts for the summary and the GUI, run seconds.
        qa: Findings.
    """

    window: ex.ExposureWindow
    anchor_us: int
    on_ns: int
    off_ns: int
    facts: dict[str, Any]
    qa: tuple[QaItem, ...]


def _settings(recipe: Recipe) -> ex.ExposureSettings:
    e = recipe.exposure
    return ex.ExposureSettings(
        contact_threshold_v=e.contact_threshold_v,
        start_buffer_s=e.start_buffer_s,
        end_buffer_s=e.end_buffer_s,
        removal_rate_k_per_s=e.removal_rate_k_per_s,
        rise_rate_k_per_s=e.rise_rate_k_per_s,
        sustain_s=e.sustain_s,
        smooth_samples=e.smooth_samples,
    )


def _role(run: Run, role: str) -> Any:
    try:
        return run.role(role)
    except KeyError:
        return None


def exposure_stage(run: Run, recipe: Recipe, manual_note: str | None = None) -> ExposureResult:
    """Find the exposure window.

    Args:
        run: The run.
        recipe: The resolved recipe.
        manual_note: Who set a manual window and why, for its QA item.

    Raises:
        CapaAnalyzeError: No source gave a window.
    """
    anchor = run.clock.started_utc_ns // 1000
    settings = _settings(recipe)
    qa: list[QaItem] = []
    contact = _role(run, "contact")
    wall = _role(run, "outer_wall")
    wall_us = None if wall is None else anchor + rc.microseconds(wall.t_ns)
    window: ex.ExposureWindow | None = None
    on_ns = off_ns = 0
    closure = None
    if contact is not None:
        closure = ex.longest_closure(contact.values, settings.contact_threshold_v)

    if recipe.exposure.manual is not None:
        m = recipe.exposure.manual
        window = ex.manual(anchor + round(m.start_s * US), anchor + round(m.end_s * US))
        on_ns, off_ns = round(m.start_s * NS_PER_S), round(m.end_s * NS_PER_S)
        qa.append(
            QaItem(
                QaCode.EXPOSURE_MANUAL,
                Severity.INFO,
                f"The exposure window was set by hand: {m.start_s:.2f} to {m.end_s:.2f} s"
                + (f" ({manual_note})." if manual_note else "."),
                value=f"{m.start_s:.3f}-{m.end_s:.3f}",
                stage=STAGE_EXPOSURE,
            )
        )
    else:
        for source in recipe.exposure.sources:
            if source == "contact_switch":
                if contact is None:
                    continue
                window = ex.from_contact(
                    anchor + rc.microseconds(contact.t_ns),
                    contact.values,
                    settings,
                    wall_t_us=wall_us,
                    wall_temperature=None if wall is None else wall.values,
                )
                if window is None:
                    qa.append(
                        QaItem(
                            QaCode.CONTACT_SWITCH_DEAD,
                            Severity.WARNING,
                            "The contact switch never closed. The exposure window comes from "
                            "the next source; check it on the Mass & MLR plot.",
                            stage=STAGE_EXPOSURE,
                        )
                    )
                    continue
                assert closure is not None
                on_ns = int(contact.t_ns[closure[0]])
                off_ns = int(contact.t_ns[closure[1]])
                break
            if source == "wall_temperature":
                if wall is None or wall_us is None:
                    continue
                window = ex.from_wall(wall_us, wall.values, settings)
                if window is None:
                    continue
                on_ns = int(wall.t_ns[int(np.searchsorted(wall_us, window.on_us))])
                off_ns = int(wall.t_ns[int(np.searchsorted(wall_us, window.off_us))])
                break
    if window is None:
        raise CapaAnalyzeError(
            "No exposure window could be found: the contact switch never closed and the wall "
            "temperature shows no heater. Set the window by hand on the Mass & MLR tab of the "
            "desktop app, with a reason (the command line cannot set it)."
        )

    facts: dict[str, Any] = {
        "source": window.source,
        "start_s": _s(window.start_us, anchor),
        "end_s": _s(window.end_us, anchor),
        "heater_on_s": round(on_ns / NS_PER_S, 6),
        "heater_off_s": round(off_ns / NS_PER_S, 6),
        "switch_off_s": _s(window.switch_off_us, anchor),
        "wall_removal_s": _s(window.removal_us, anchor),
        "trimmed_to_wall_removal": window.trimmed_to_removal,
        "wall_arrival_s": _s(window.arrival_us, anchor),
    }
    if closure is not None and contact is not None:
        facts["contact_on_s"] = round(int(contact.t_ns[closure[0]]) / NS_PER_S, 6)
        facts["contact_off_s"] = round(int(contact.t_ns[closure[1]]) / NS_PER_S, 6)
    qa += _cross_checks(run, recipe, window, anchor, wall is not None, facts)
    return ExposureResult(window, anchor, on_ns, off_ns, facts, tuple(qa))


def _cross_checks(
    run: Run,
    recipe: Recipe,
    window: ex.ExposureWindow,
    anchor: int,
    has_wall: bool,
    facts: dict[str, Any],
) -> list[QaItem]:
    e = recipe.exposure
    qa: list[QaItem] = []
    if window.source == "contact_switch" and has_wall:
        assert window.switch_off_us is not None
        if window.removal_us is None:
            qa.append(
                QaItem(
                    QaCode.EXPOSURE_SOURCES_DISAGREE,
                    Severity.WARNING,
                    "The outer-wall temperature shows no heater removal, so the switch "
                    "cannot be cross-checked. Check the window on the Mass & MLR plot.",
                    stage=STAGE_EXPOSURE,
                )
            )
        else:
            gap = (window.removal_us - window.switch_off_us) / US
            if abs(gap) > e.cross_check_tolerance_s:
                trimmed = (
                    " The window ends at the wall removal (a switch stuck closed)."
                    if window.trimmed_to_removal
                    else ""
                )
                qa.append(
                    QaItem(
                        QaCode.EXPOSURE_SOURCES_DISAGREE,
                        Severity.WARNING,
                        f"The wall temperature shows the heater removed {abs(gap):.1f} s "
                        f"{'before' if gap < 0 else 'after'} the contact switch opened.{trimmed} "
                        "Check the window on the Mass & MLR plot.",
                        value=round(gap, 3),
                        limit=e.cross_check_tolerance_s,
                        stage=STAGE_EXPOSURE,
                    )
                )
        # No sharp rise (a low heater setting warms the wall slowly) leaves the start
        # unchecked: unlike a missing removal, it is no sign of a fault.
        if window.arrival_us is not None:
            lag = (window.arrival_us - window.on_us) / US
            facts["wall_arrival_lag_s"] = round(lag, 3)
            if abs(lag) > e.cross_check_tolerance_s:
                start_s = (window.arrival_us - anchor) / US + e.start_buffer_s
                early = lag > 0
                qa.append(
                    QaItem(
                        QaCode.EXPOSURE_SOURCES_DISAGREE,
                        Severity.WARNING,
                        f"The wall temperature shows the heater arrived {abs(lag):.1f} s "
                        f"{'after' if early else 'before'} the contact switch closed, so the "
                        f"window starts {'before the heater was in place' if early else 'late'}"
                        f". If the wall is right, set the start to about {start_s:.1f} s on "
                        "the Mass & MLR plot.",
                        value=round(lag, 3),
                        limit=e.cross_check_tolerance_s,
                        stage=STAGE_EXPOSURE,
                    )
                )
    windows = run.windows
    move_on, active, move_off = (windows.get(n) for n in ("move_on", "active", "move_off"))
    on_s = (window.on_us - anchor) / US
    off_s = (window.off_us - anchor) / US
    slack = e.method_window_slack_s
    if active is not None and active.start_ns is not None and window.source != "manual":
        delay = active.start_ns / NS_PER_S - on_s
        facts["operator_ack_delay_s"] = round(delay, 3)
        if delay > e.ack_delay_limit_s:
            qa.append(
                QaItem(
                    QaCode.OPERATOR_ACK_DELAY,
                    Severity.INFO,
                    f"The operator acknowledged the heater-on prompt {delay:.1f} s after "
                    "contact. The window comes from the switch, not the prompt.",
                    value=round(delay, 3),
                    limit=e.ack_delay_limit_s,
                    stage=STAGE_EXPOSURE,
                )
            )
    if window.source != "manual" and move_on is not None and active is not None:
        bad = []
        if move_on.start_ns is not None and active.start_ns is not None:
            lo, hi = move_on.start_ns / NS_PER_S - slack, active.start_ns / NS_PER_S + slack
            if not lo <= on_s <= hi:
                bad.append(f"heater on at {on_s:.1f} s is outside the move_on step")
        if move_off is not None and active.end_ns is not None and move_off.end_ns is not None:
            lo, hi = active.end_ns / NS_PER_S - slack, move_off.end_ns / NS_PER_S + slack
            if not lo <= off_s <= hi:
                bad.append(f"heater off at {off_s:.1f} s is outside the move_off step")
        if bad:
            qa.append(
                QaItem(
                    QaCode.EXPOSURE_SOURCES_DISAGREE,
                    Severity.WARNING,
                    "The method steps disagree with the window: "
                    + "; ".join(bad)
                    + ". Check the window on the Mass & MLR plot.",
                    stage=STAGE_EXPOSURE,
                )
            )
    return qa


@dataclass
class MassResult:
    """What the mass stage produced.

    Attributes:
        clock: The run clock with the exposure origin set.
        samples: One row per balance sample inside the window.
        grid: The 1 s mass columns.
        summary: Metrics for ``summary.json``.
        provenance: Inputs, keys and sources.
        spline: The mass spline.
        key: The mass-fit product key.
        reused: True when the fit came from the store.
        qa: Findings.
        span_us: First and last balance sample in the window, epoch
            microseconds (production's ``test_start_dt`` and ``test_end_dt``).
        anchor_us: Run start, epoch microseconds.
    """

    clock: RunClock
    samples: pl.DataFrame
    grid: pl.DataFrame
    summary: dict[str, Any]
    provenance: dict[str, Any]
    spline: FittedSpline
    key: str
    reused: bool
    qa: list[QaItem] = field(default_factory=list)
    span_us: tuple[int, int] = (0, 0)
    anchor_us: int = 0


def _tare(
    run: Run, recipe: Recipe, t_s: NDArray[np.float64], grams: NDArray[np.float64], on_s: float
) -> tuple[tr.Tare, list[QaItem]]:
    t = recipe.mass.tare
    qa: list[QaItem] = []
    settings = tr.TareSettings(t.min_samples, t.fallback_window_s, t.fallback_gap_s)
    if t.source == "manual":
        if t.manual_g is None:
            raise CapaAnalyzeError("The recipe asks for a manual tare but gives no value.")
        return tr.Tare(t.manual_g, "manual", 0, None), qa
    window = None
    if t.source == "method_window":
        w = run.windows.get(t.window)
        if w is not None and w.start_ns is not None and w.end_ns is not None:
            window = (w.start_ns / NS_PER_S, w.end_ns / NS_PER_S)
    found = tr.tare(t_s, grams, on_s, window, settings, t.window)
    if found is None:
        raise CapaAnalyzeError(
            "No tare could be taken: the balance has no samples in the baseline window or in "
            "the seconds before contact. Set a manual tare in the recipe."
        )
    if t.source == "method_window" and found.source == "pre_contact":
        qa.append(
            QaItem(
                QaCode.TARE_FALLBACK_USED,
                Severity.WARNING,
                f"The method's {t.window!r} window is missing or holds too few balance samples, "
                f"so the tare is the mean of the {t.fallback_window_s:g} s ending "
                f"{t.fallback_gap_s:g} s before contact ({found.value_g:.4f} g). In bundle runs "
                "that reads 15 to 47 mg high because the heater is sliding over the chamber.",
                value=round(found.value_g, 4),
                stage=STAGE_MASS,
            )
        )
    return found, qa


def mass_stage(
    run: Run,
    recipe: Recipe,
    exposure: ExposureResult,
    specimen: SpecimenFacts,
    products: ProductStore | None,
    say: Say | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> MassResult:
    """Despike, tare, reference, fit, evaluate and check the mass record.

    Raises:
        CapaAnalyzeError: The balance channel is missing or unusable, or too
            few samples lie inside the window.
        MissingCapabilityError: The Bayesian fit was asked for without the extra.
        JobCancelledError: ``cancelled`` returned True.
    """

    def report(done: int, total: int, message: str) -> None:
        if say is not None:
            say(done, total, message)
        if cancelled is not None and cancelled():
            raise JobCancelledError("mass processing cancelled")

    m = recipe.mass
    qa: list[QaItem] = []
    try:
        mass = run.role("mass")
    except KeyError as exc:
        raise CapaAnalyzeError(f"This run has no balance record: {exc}") from exc
    if mass.unit != "g":
        raise CapaAnalyzeError(f"The balance is recorded in {mass.unit!r}; grams are expected.")
    report(0, 4, "Despiking and taring the balance record")
    spikes = spike_mask(mass.values, m.despike.window_samples, m.despike.threshold_g)
    n_spikes = int(spikes.sum())
    if n_spikes:
        qa.append(
            QaItem(
                QaCode.MASS_GLITCHES_DROPPED,
                Severity.INFO,
                f"{n_spikes} balance spike(s) dropped: isolated samples more than "
                f"{m.despike.threshold_g:g} g from the running median of "
                f"{m.despike.window_samples} samples (the balance glitch, about +344 g).",
                value=n_spikes,
                stage=STAGE_MASS,
            )
        )
    t_ns = mass.t_ns[~spikes]
    grams = mass.values[~spikes]
    t_s = t_ns / NS_PER_S
    on_s = exposure.on_ns / NS_PER_S
    off_s = exposure.off_ns / NS_PER_S
    tare, tare_qa = _tare(run, recipe, t_s, grams, on_s)
    qa += tare_qa
    steps = tr.heater_steps(t_s, grams, on_s, off_s, tare.value_g, m.heater_step_on)
    for name, value in (("on", steps.on_g), ("off", steps.off_g)):
        if value is not None and abs(value) > m.heater_step_limit_g:
            qa.append(
                QaItem(
                    QaCode.HEATER_STEP_FORCE,
                    Severity.INFO,
                    f"The balance stepped {value:+.4f} g when the heater slid {name}. That is "
                    "force on the balance, not mass; it is reported and not removed.",
                    value=round(value, 4),
                    limit=m.heater_step_limit_g,
                    stage=STAGE_MASS,
                )
            )

    anchor = exposure.anchor_us
    window = exposure.window
    t_us, g = rc.exposure_samples(
        anchor + rc.microseconds(t_ns), grams, window.start_us, window.end_us
    )
    minimum = 4 * (m.smooth.segments + m.smooth.degree)
    if t_us.size < minimum:
        raise CapaAnalyzeError(
            f"Only {t_us.size} balance samples lie inside the exposure window; the fit needs "
            f"at least {minimum}. Check the window."
        )
    referenced = (
        g
        if specimen.dry_mass_g is None
        else tr.reference_shift(g, tare.value_g, specimen.dry_mass_g)
    )
    first_us = int(t_us[0])
    clock = run.clock.with_exposure_origin((first_us - anchor) * 1000)
    axis = epoch_axis() if m.smooth.axis == "epoch_microseconds" else exposure_axis(first_us)

    s = m.smooth
    if s.uncertainty == "bayes":
        raise CapaAnalyzeError(
            "The Bayesian mass fit is not available; its stored fits and revisions still "
            'read. Set mass.smooth.uncertainty = "analytic": the analytic band is widened '
            "for the balance's correlated noise (mass.smooth.noise)."
        )
    spline_settings = PsplineSettings(
        segments=s.segments,
        degree=s.degree,
        penalty_order=s.penalty_order,
        lambda_bounds=s.lambda_bounds,
        lambda_points=s.lambda_points,
        noise=s.noise,
        noise_band_hz=s.noise_band_hz,
        noise_batch_s=s.noise_batch_s,
        lambda_method=s.lambda_method,
        lambda_value=s.lambda_value,
        cv_block_s=s.cv_block_s,
        cv_folds=s.cv_folds,
        cv_rule=s.cv_rule,
    )
    smoother = SMOOTHERS[s.smoother]
    libraries = MASS_FIT_LIBRARIES
    inputs: dict[str, Any] = {
        "run": run.identity.to_dict(),
        "samples_sha256": array_digest(t_us, referenced),
        "samples": int(t_us.size),
        "window": {
            "source": window.source,
            "start_us_from_run_start": window.start_us - anchor,
            "end_us_from_run_start": window.end_us - anchor,
        },
        "smoother": s.smoother,
        "spline": {
            "segments": s.segments,
            "degree": s.degree,
            "penalty_order": s.penalty_order,
            "lambda_bounds": list(s.lambda_bounds),
            "lambda_points": s.lambda_points,
        },
        "noise": {
            "method": s.noise,
            "band_hz": list(s.noise_band_hz),
            "batch_s": s.noise_batch_s,
        },
        "axis": {"name": axis.name, "origin_us_from_first_sample": axis.origin_us - first_us}
        if axis.name == "exposure_seconds"
        else {"name": axis.name},
        "libraries": library_versions(libraries),
    }
    # Only a way of choosing λ other than the default enters the key, so V-curve
    # fits keep the keys they are stored under.
    if s.lambda_method == "blocked_cv":
        inputs["spline"]["lambda_method"] = {
            "name": "blocked_cv",
            "block_s": s.cv_block_s,
            "folds": s.cv_folds,
            "rule": s.cv_rule,
        }
    elif s.lambda_method == "fixed":
        inputs["spline"]["lambda_method"] = {"name": "fixed", "lambda": s.lambda_value}
    key = product_key(MASS_FIT, inputs)
    spline = products.get_mass_fit(key) if products is not None else None
    reused = spline is not None
    if spline is None:
        report(1, 4, "Fitting the mass spline")
        spline = smoother.fit(
            t_us, referenced, axis, spline_settings, lambda text: report(1, 4, text)
        )
        if products is not None:
            products.put_mass_fit(key, spline, inputs)
    else:
        report(1, 4, "Reusing the stored mass fit")
    if spline.bayesian:
        d = spline.diagnostics
        problems = []
        if d.get("rhat_max") is not None and d["rhat_max"] > 1.01:
            problems.append(f"R-hat {d['rhat_max']:.3f} (limit 1.01)")
        if d.get("ess_bulk_min") is not None and d["ess_bulk_min"] < 400:
            problems.append(f"effective sample size {d['ess_bulk_min']:.0f} (limit 400)")
        if d.get("divergences"):
            problems.append(f"{d['divergences']} divergent transitions")
        if problems:
            qa.append(
                QaItem(
                    QaCode.MASS_FIT_DIAGNOSTICS,
                    Severity.WARNING,
                    "The Bayesian mass fit may not have converged: "
                    + "; ".join(problems)
                    + ". Compare with the analytic fit before using its band.",
                    stage=STAGE_MASS,
                )
            )

    report(2, 4, "Evaluating mass and mass loss rate")
    area = ml.specimen_area_m2(specimen.diameter_mm)
    rate = ml.mass_and_rate(spline, t_us, area)
    rate_sd = posterior_sd(spline, t_us, deriv=1) * (ml.G_TO_KG * spline.axis.per_second / area)
    t_rel = ml.elapsed_s(t_us)
    if recipe.output.grid_s <= 0:
        raise CapaAnalyzeError("The output grid step must be positive.")
    grid = ml.whole_seconds(float(t_rel[-1]), recipe.output.grid_s)
    if s.grid == "interpolate_samples":
        on_grid = {
            "mass_g": ml.to_grid(grid, t_rel, rate.mass_g),
            "mass_lower_g": ml.to_grid(grid, t_rel, rate.mass_lower_g),
            "mass_upper_g": ml.to_grid(grid, t_rel, rate.mass_upper_g),
            "mlr": ml.to_grid(grid, t_rel, rate.mlr),
            "mlr_p2_5": ml.to_grid(grid, t_rel, rate.mlr_lower),
            "mlr_p97_5": ml.to_grid(grid, t_rel, rate.mlr_upper),
            "mlr_se": ml.to_grid(grid, t_rel, rate.mlr_se),
            "mlr_sd": ml.to_grid(grid, t_rel, rate_sd),
        }
    else:
        grid_us = first_us + np.rint(grid * US).astype(np.int64)
        direct = ml.mass_and_rate(spline, grid_us, area)
        direct_sd = posterior_sd(spline, grid_us, deriv=1) * (
            ml.G_TO_KG * spline.axis.per_second / area
        )
        on_grid = {
            "mass_g": direct.mass_g,
            "mass_lower_g": direct.mass_lower_g,
            "mass_upper_g": direct.mass_upper_g,
            "mlr": direct.mlr,
            "mlr_p2_5": direct.mlr_lower,
            "mlr_p97_5": direct.mlr_upper,
            "mlr_se": direct.mlr_se,
            "mlr_sd": direct_sd,
        }
    report(3, 4, "Checking closure")
    balance = ml.closure(grid, on_grid["mass_g"], on_grid["mlr"], area)
    if abs(balance.error_g) > m.closure_limit_g:
        qa.append(
            QaItem(
                QaCode.MASS_CLOSURE,
                Severity.WARNING,
                f"The integrated mass loss rate ({balance.integral_g:.4f} g) differs from the "
                f"mass drop ({balance.drop_g:.4f} g) by {balance.error_g:+.4f} g.",
                value=round(balance.error_g, 6),
                limit=m.closure_limit_g,
                stage=STAGE_MASS,
            )
        )
    edge = ml.negative_at_edge(grid, on_grid["mlr"], m.edge_s)
    if edge is not None:
        qa.append(
            QaItem(
                QaCode.MLR_NEGATIVE_AT_EDGE,
                Severity.INFO,
                f"The mass loss rate is negative near the end of the record (down to "
                f"{edge[1]:.2e} kg/m²/s at {edge[0]:.0f} s), where the spline has the least "
                "data. It is flagged, not altered.",
                value=edge[1],
                limit=m.edge_s,
                stage=STAGE_MASS,
            )
        )

    run_s = (t_us - anchor) / US
    samples = pl.DataFrame(
        {
            "time_s": t_rel,
            "run_time_s": run_s,
            "mass_g": referenced,
            "smoothed_mass_g": rate.mass_g,
            "smoothed_mass_lower_g": rate.mass_lower_g,
            "smoothed_mass_upper_g": rate.mass_upper_g,
            "residual_g": referenced - rate.mass_g,
            "mlr": rate.mlr,
            "mlr_p2_5": rate.mlr_lower,
            "mlr_p97_5": rate.mlr_upper,
            "mlr_se": rate.mlr_se,
        }
    )
    grid_table = pl.DataFrame({"time_s": grid, **on_grid})
    peak = int(np.nanargmax(on_grid["mlr"]))
    final = float(on_grid["mass_g"][-1])
    summary = {
        "peak_mlr_kg_m2_s": float(on_grid["mlr"][peak]),
        "peak_mlr_time_s": float(grid[peak]),
        "total_mass_loss_g": balance.drop_g,
        "mlr_integral_g": balance.integral_g,
        "closure_error_g": balance.error_g,
        "residue_fraction": (final / specimen.dry_mass_g if specimen.dry_mass_g else None),
        "exposure_duration_s": float(t_rel[-1]),
        "exposure_samples": int(t_us.size),
        "exposure_origin_run_s": (first_us - anchor) / US,
        "exposure": exposure.facts,
        "spikes_dropped": n_spikes,
        "tare_g": tare.value_g,
        "tare_source": tare.source,
        "tare_samples": tare.samples,
        "pre_contact_g": tare.pre_contact_g,
        "heater_step_on_g": steps.on_g,
        "heater_step_on_rule": m.heater_step_on,
        "heater_step_off_g": steps.off_g,
        "assembly_after_heater_g": steps.after_heater_g,
        "dry_mass_g": specimen.dry_mass_g,
        "dry_mass_source": specimen.dry_mass_source,
        "diameter_mm": specimen.diameter_mm,
        "diameter_source": specimen.diameter_source,
        "area_m2": area,
        "specimen_id": specimen.specimen_id,
        "fit": {
            "smoother": spline.smoother,
            "axis": spline.axis.name,
            "lambda": spline.lambda_,
            "reused": reused,
            "key": key,
            **{k: v for k, v in spline.diagnostics.items() if k != "settings"},
        },
    }
    provenance = {
        "mass_fit_key": key,
        "mass_fit_reused": reused,
        "mass_fit_inputs": inputs,
        "specimen": specimen.provenance,
        "balance_channel": mass.name,
    }
    report(4, 4, "Mass done")
    return MassResult(
        clock,
        samples,
        grid_table,
        summary,
        provenance,
        spline,
        key,
        reused,
        qa,
        span_us=(first_us, int(t_us[-1])),
        anchor_us=anchor,
    )
