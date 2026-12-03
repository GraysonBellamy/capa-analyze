"""What the Mass & MLR workspace draws, taken from an accepted revision.

Plain data and arithmetic only, so it is tested without a window: curves on
run time (the plots share the Review workspace's x axis), the exposure window,
the readout lines, and the finite-difference comparison.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from capa_analyze.app.results import Result
from capa_analyze.gui.names import when_processed
from capa_analyze.methods.mass.mlr import finite_difference_rate

COMPARISON_INTERVAL_S = 8.0
"""Interval of the finite-difference comparison (capa-tools' ``compute_mlr_stas``)."""

SOURCES = {
    "contact_switch": "contact switch",
    "wall_temperature": "wall temperature (switch dead)",
    "specimen_database": "specimen database",
    "addendum": "addition after the run",
    "bundle": "run folder (typed at the rig)",
    "bundle_profile": "bundle profile",
    "manifest_nominal": "nominal (manifest)",
    "recipe_nominal": "nominal (recipe)",
    "manual": "set by hand",
    "none": "none",
}


SMOOTHERS = {"pspline_analytic": "P-spline", "pspline_bayes": "P-spline (Bayesian)"}
"""The mass fit's name on screen."""
LAMBDA_METHODS = {
    "v_curve": "V-curve",
    "blocked_cv": "cross-validation",
    "fixed": "set by hand",
}
"""How the fit's λ was chosen, on screen."""


def _fit_line(fit: dict[str, Any]) -> str:
    """``P-spline, λ 708 by cross-validation, ED 25.0``. A P-spline fit that does not
    name its ``lambda_method`` chose λ by the V-curve."""
    smoother = str(fit.get("smoother"))
    text = str(SMOOTHERS.get(smoother, smoother))
    lam = fit.get("lambda")
    text += f", λ {'—' if lam is None else format(lam, '.3g')}"
    if smoother == "pspline_analytic":
        method = str(fit.get("lambda_method", "v_curve"))
        text += f" by {LAMBDA_METHODS.get(method, method)}"
        if fit.get("lambda_at_bound"):
            text += " (at the end of its search range)"
    if fit.get("effective_dimension") is not None:
        text += f", ED {fit['effective_dimension']:.1f}"
    return text + (", reused" if fit.get("reused") else "")


def _source(value: Any) -> str:
    return SOURCES.get(str(value), str(value))


def _tare(value: Any) -> str:
    """Where the tare came from, in words: ``from the baseline step``."""
    text = str(value)
    if text.startswith("window:"):
        return f"from the {text.removeprefix('window:').replace('_', ' ')} step"
    return {"pre_contact": "before contact", "manual": "set by hand"}.get(text, text)


@dataclass(frozen=True)
class MassView:
    """Curves and facts of one mass result, on run time (s).

    Attributes:
        rev_id: Revision id.
        origin_s: Run time of exposure time zero.
        sample_s: Run time of each balance sample in the window.
        mass_g: Despiked, referenced balance samples.
        smoothed_g: Smoothed mass at each sample.
        lower_g: Lower band edge of the smoothed mass.
        upper_g: Upper band edge.
        residual_g: Sample minus smoothed mass.
        grid_s: Run time of the 1 s product.
        mlr: Mass loss rate on the 1 s grid, kg/m²/s.
        mlr_lower: Lower band edge.
        mlr_upper: Upper band edge.
        window: Exposure window ``(start_s, end_s)``, run seconds.
        window_source: Where the window came from.
        offset_g: Shift applied to the balance (tare − dry mass), g, or None.
        summary: The revision's summary.
        qa: The revision's findings.
    """

    rev_id: str
    origin_s: float
    sample_s: NDArray[np.float64]
    mass_g: NDArray[np.float64]
    smoothed_g: NDArray[np.float64]
    lower_g: NDArray[np.float64]
    upper_g: NDArray[np.float64]
    residual_g: NDArray[np.float64]
    grid_s: NDArray[np.float64]
    mlr: NDArray[np.float64]
    mlr_lower: NDArray[np.float64]
    mlr_upper: NDArray[np.float64]
    window: tuple[float, float]
    window_source: str
    offset_g: float | None
    summary: dict[str, Any] = field(default_factory=dict)
    qa: tuple[dict[str, Any], ...] = ()

    @classmethod
    def from_result(cls, result: Result) -> MassView:
        """Build the view of an accepted revision with a mass result."""
        s = result.summary
        samples = result.samples
        product = result.product
        origin = float(s["exposure_origin_run_s"])
        exposure = s["exposure"]
        dry = s.get("dry_mass_g")
        return cls(
            rev_id=result.rev_id,
            origin_s=origin,
            sample_s=samples["run_time_s"].to_numpy(),
            mass_g=samples["mass_g"].to_numpy(),
            smoothed_g=samples["smoothed_mass_g"].to_numpy(),
            lower_g=samples["smoothed_mass_lower_g"].to_numpy(),
            upper_g=samples["smoothed_mass_upper_g"].to_numpy(),
            residual_g=samples["residual_g"].to_numpy(),
            grid_s=product["time_s"].to_numpy() + origin,
            mlr=product["mlr"].to_numpy(),
            mlr_lower=product["mlr_p2_5"].to_numpy(),
            mlr_upper=product["mlr_p97_5"].to_numpy(),
            window=(float(exposure["start_s"]), float(exposure["end_s"])),
            window_source=str(exposure["source"]),
            offset_g=None if dry is None else float(s["tare_g"]) - float(dry),
            summary=dict(s),
            qa=tuple(result.qa.items),
        )

    def comparison(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Finite-difference mass loss rate over 8 s on run time, kg/m²/s, for comparison."""
        t, rate = finite_difference_rate(self.sample_s, self.mass_g, COMPARISON_INTERVAL_S)
        area = float(self.summary.get("area_m2") or np.nan)
        return t, rate * 1e-3 / area

    def readout(self) -> list[tuple[str, str]]:
        """Label and value lines for the readout panel."""
        s = self.summary
        fit = s.get("fit", {})
        e = s.get("exposure", {})

        def num(value: Any, fmt: str, unit: str = "") -> str:
            return "—" if value is None else f"{value:{fmt}}{unit}"

        lines = [
            ("Processed", when_processed(self.rev_id)),
            ("Fit", _fit_line(fit)),
            (
                "Peak MLR",
                f"{num(s.get('peak_mlr_kg_m2_s'), '.5f', ' kg/m²/s')} at "
                f"{num(s.get('peak_mlr_time_s'), '.0f', ' s')} of exposure",
            ),
            ("Total loss", num(s.get("total_mass_loss_g"), ".4f", " g")),
            ("∫MLR·A", num(s.get("mlr_integral_g"), ".4f", " g")),
            ("Closure error", num(s.get("closure_error_g"), "+.2e", " g")),
            ("Residue", num(s.get("residue_fraction"), ".1%")),
            (
                "Exposure",
                f"{_source(e.get('source'))}: "
                f"{num(e.get('start_s'), '.2f')} to {num(e.get('end_s'), '.2f')} s",
            ),
            ("Tare", f"{num(s.get('tare_g'), '.4f', ' g')} ({_tare(s.get('tare_source'))})"),
            (
                "Heater steps",
                f"on {num(s.get('heater_step_on_g'), '+.4f')} g"
                + (
                    " (line back to contact)"
                    if s.get("heater_step_on_rule") == "extrapolated"
                    else ""
                )
                + ", "
                f"off {num(s.get('heater_step_off_g'), '+.4f')} g (force, not removed)",
            ),
            (
                "Dry mass",
                f"{num(s.get('dry_mass_g'), '.5f', ' g')} ({_source(s.get('dry_mass_source'))})",
            ),
            (
                "Diameter",
                f"{num(s.get('diameter_mm'), '.4f', ' mm')} ({_source(s.get('diameter_source'))})",
            ),
        ]
        if fit.get("rhat_max") is not None:
            lines.append(
                (
                    "Convergence",
                    f"R-hat {fit['rhat_max']:.3f}, ESS {fit['ess_bulk_min']:.0f}, "
                    f"{fit.get('divergences')} divergences",
                )
            )
        return lines
