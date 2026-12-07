"""What the IR workspace shows, computed from the session and the accepted result.

The frame in view can be shown as raw counts, as the segmentation image (the
apparent temperature the region is detected on) or as object temperature
(each pixel inverted through the mirror path with the frame's emissivity,
background and the run's atmosphere from the accepted result). The statistic
images (mean, variance, maximum, range, time of maximum) come from the IR
overview of the accepted result. The layers are the region and its saturated
pixels in the frame in view. The instrument entries are resolved as
processing resolves them: by run date, camera serial and the recipe's pins.

Object temperature and the statistic images need a processed run, and the
statistic images are made only when processing detects the region;
:meth:`IrModel.unavailable` says which modes the open run cannot show and why.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QObject, Signal

from capa_analyze.app.results import Result
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.core.geometry import EllipseRoi
from capa_analyze.gui.viewmodels.run import RunModel
from capa_analyze.instrument import Instruments, Registry
from capa_analyze.methods.masks.saturation import saturated
from capa_analyze.methods.radiometry import atmosphere, planck
from capa_analyze.methods.radiometry.emissivity import EmissivityCurve, build_curve
from capa_analyze.methods.radiometry.path import (
    DirectImager,
    segmentation_image,
)
from capa_analyze.methods.roi import detect
from capa_analyze.methods.roi.ellipse import ellipse_mask
from capa_analyze.pipeline.ir import recipe_pins
from capa_analyze.pipeline.ir_images import PixelRetrieval
from capa_analyze.pipeline.products import OVERVIEW

MODES = (
    ("counts", "Counts (raw)"),
    ("apparent", "Apparent temperature (segmentation)"),
    ("object", "Object temperature"),
    ("mean", "Mean image (overview)"),
    ("variance", "Variance image (overview)"),
    ("maximum", "Maximum image (overview)"),
    ("range", "Range image (overview)"),
    ("argmax_frame", "Frame of maximum (overview)"),
    ("filter", "Filter step map"),
    ("cavity_fit", "Cavity: fit image"),
    ("cavity_model", "Cavity: image model"),
    ("cavity_residual", "Cavity: residual"),
)
"""Display modes: key and label."""
MODE_HELP = {
    "counts": "What the camera recorded, before any conversion.",
    "apparent": "Temperature as if the surface were a black body: the view the region is found on.",
    "object": "Temperature of the painted foil, with its emissivity and the reflected "
    "background taken out.",
    "mean": "The average of every frame: a quick look at the whole run.",
    "variance": "How much each pixel changes over the run; the region is found on it.",
    "maximum": "The highest value each pixel reached.",
    "range": "Highest minus lowest value of each pixel.",
    "argmax_frame": "The frame in which each pixel was hottest.",
    "filter": "One filter step's map, chosen on the Filter side tab.",
    "cavity_fit": "Mean counts of the stretch the cavity was fitted on, over the fit's window.",
    "cavity_model": "The fitted cavity image model over its window.",
    "cavity_residual": "Fit image minus image model, over the pixels the fit used.",
}
"""What each display mode shows, for its hover text."""

OVERVIEW_MODES = ("mean", "variance", "maximum", "range", "argmax_frame")
"""The modes shown from the overview's statistic images."""

CAVITY_MODES = ("cavity_fit", "cavity_model", "cavity_residual")
"""The modes shown from the cavity bands fit."""

NO_INSTRUMENTS = "The instrument registry has no entries for this run's date."


@dataclass(frozen=True)
class Shown:
    """An image ready to show."""

    values: NDArray[Any]
    unit: str
    title: str


class IrModel(QObject):
    """View-model of the IR workspace.

    Signals:
        changed: The accepted result or the run changed; redraw everything.
    """

    changed = Signal()

    def __init__(self, review: RunModel, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.review = review
        self.registry = Registry.builtin()
        review.runOpened.connect(self._reset)
        review.irReady.connect(self._reset)
        review.resultChanged.connect(self._reset)

    def _reset(self) -> None:
        for name in ("instruments", "_conversion", "_curve", "_overview", "_result"):
            self.__dict__.pop(name, None)
        self.changed.emit()

    # Context

    @cached_property
    def instruments(self) -> Instruments | None:
        """The registry entries for the open run, as processing resolves them, or None."""
        session = self.review.session
        run = session.run
        if run is None:
            return None
        project = session.project
        header = session.ir.header if session.ir is not None else None
        try:
            registry = project.registry() if project is not None else self.registry
            return registry.resolve(
                run.clock.started_utc.date(),
                camera_serial=(header.serial or None) if header is not None else None,
                pins=recipe_pins(session.resolved_recipe()),
            )
        except CapaAnalyzeError:
            return None

    @cached_property
    def _conversion(self) -> tuple[float, float, dict[str, float]] | None:
        ins = self.instruments
        if ins is None:
            return None
        si = ins.rig.segmentation_imager
        imager = DirectImager(
            si.emissivity,
            si.atmosphere_k,
            si.distance_m,
            si.relative_humidity,
            si.reflected_k,
            si.external_optics_k,
            si.external_optics_transmission,
        )
        response = dict(ins.camera.response)
        offset, scale = imager.coefficients(response)
        return offset, scale, response

    @cached_property
    def _curve(self) -> EmissivityCurve | None:
        ins = self.instruments
        if ins is None:
            return None
        rows = ins.paint_rows
        floor = ins.rig.optical_path.t_amb_k_default + 55.0
        return build_curve(rows.t_tc_k, rows.eps, floor)[0]

    @cached_property
    def _result(self) -> Result | None:
        result = self.review.mass_result()
        if result is None or result.frames is None or "t_back_k" not in result.frames.columns:
            return None
        return result

    @property
    def result(self) -> Result | None:
        """The accepted result when it holds a temperature, else None."""
        return self._result

    @cached_property
    def _overview(self) -> dict[str, NDArray[Any]] | None:
        result = self._result
        project = self.review.session.project
        if result is None or project is None:
            return None
        key = result.revision.manifest.get("products", {}).get(OVERVIEW)
        if key is None:
            return None
        return project.products(result.revision.run.run_id).get_arrays(OVERVIEW, key)

    @property
    def has_overview(self) -> bool:
        """True when the accepted result has statistic images."""
        return self._overview is not None

    # Images

    def unavailable(self, mode: str) -> str | None:
        """Why the open run cannot show a display mode, or None when it can.

        Counts are always offered. A mode that is offered can still have
        nothing for one frame (object temperature where the result has no
        emissivity for that frame).
        """
        if mode == "counts":
            return None
        if mode == "filter":
            return "Choose Show map on a step of the filter (the Filter tab)."
        if self.review.session.run is None:
            return "No run is open."
        if mode == "apparent":
            return None if self._conversion is not None else NO_INSTRUMENTS
        result = self._result
        if result is None:
            if self.review.mass_result() is not None:
                return "The accepted result has no temperature (see its QA notes)."
            return "Available once the run is processed."
        if mode == "object":
            if self.instruments is None:
                return NO_INSTRUMENTS
            if self._atmosphere() is None:
                return "The accepted result does not record the atmosphere."
            return None
        if result.revision.manifest.get("products", {}).get(OVERVIEW) is None:
            return (
                "Made only when processing detects the region; "
                "this result's region was drawn by hand."
            )
        images = self._overview
        if images is None or mode not in images:
            return "This result's statistic images are missing from the project."
        return None

    def image(self, mode: str) -> Shown | None:
        """The image of a display mode for the frame in view, or None when unavailable."""
        if mode in OVERVIEW_MODES:
            images = self._overview
            if images is None or mode not in images:
                return None
            unit = {"variance": "K²", "argmax_frame": "frame"}.get(mode, "K (apparent)")
            label = dict(MODES)[mode]
            return Shown(np.asarray(images[mode]), unit, f"IR: {label.lower()}")
        counts = self.review.counts()
        if counts is None:
            return None
        if mode == "counts":
            return Shown(
                counts, "counts (raw, uncalibrated)", "IR frame: raw counts (uncalibrated)"
            )
        conv = self._conversion
        if conv is None:
            return None
        if mode == "apparent":
            offset, scale, response = conv
            temp = segmentation_image(counts, offset, scale, response)
            return Shown(temp, "K (apparent)", "IR frame: apparent temperature (segmentation)")
        if mode == "object":
            obj = self.object_temperature(counts)
            if obj is None:
                return None
            return Shown(
                obj, "K", "IR frame: object temperature (accepted result's ε and background)"
            )
        return None

    def _frame_row(self) -> dict[str, Any] | None:
        result = self._result
        frame = self.review.frame
        if result is None or result.frames is None:
            return None
        rows = result.frames.filter(result.frames["frame"] == frame)
        return rows.row(0, named=True) if rows.height else None

    def _atmosphere(self) -> dict[str, Any] | None:
        result = self._result
        if result is None:
            return None
        prov = result.revision.json("provenance.json")
        atmo = prov.get("inputs", {}).get("ir", {}).get("atmosphere")
        return dict(atmo) if isinstance(atmo, dict) else None

    def _pixel_retrieval(self) -> PixelRetrieval | None:
        atmo = self._atmosphere()
        ins = self.instruments
        result = self._result
        if atmo is None or ins is None or result is None:
            return None
        floor = result.recipe.ir.radiometry.lookup_floor_delta_k
        return PixelRetrieval.build(ins, atmo, floor)

    def _pixel_solution(
        self, counts: NDArray[Any]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], float] | None:
        row = self._frame_row()
        retrieval = self._pixel_retrieval()
        if row is None or retrieval is None:
            return None
        background = row.get("background_k")
        if background is None or not np.isfinite(background):
            return None
        t, eps = retrieval.own_emissivity(counts, float(background))
        return t, eps, float(background)

    def object_temperature(self, counts: NDArray[Any]) -> NDArray[np.float64] | None:
        """Each pixel inverted with its own ε(T) and the frame's background, K.

        None without a result, or for a frame the result has no background for.
        """
        solved = self._pixel_solution(counts)
        return None if solved is None else solved[0]

    def signal_shares(self, col: int, row: int) -> dict[str, float] | None:
        """Shares of the signal at a pixel from object, background, mirror and air.

        The radiometry inspector: the four terms of the mirror path at the pixel's
        own ε and the frame's background, as fractions of the signal at the camera.
        """
        counts = self.review.counts()
        atmo = self._atmosphere()
        ins = self.instruments
        if counts is None or atmo is None or ins is None:
            return None
        solved = self._pixel_solution(counts)
        if solved is None or not np.isfinite(solved[0][row, col]):
            return None
        obj, eps_map, background = solved
        cal = dict(ins.camera.response)
        rho, eps = ins.mirror.rho, float(eps_map[row, col])
        tau = atmosphere.mirror_segment_transmission(
            ins.rig.optical_path.distance_m, atmo["rh_percent"], atmo["t_atm_k"], cal
        )
        terms = {
            "object": tau**2 * rho * eps * float(planck.signal(obj[row, col], cal)),
            "background": tau**2 * rho * (1 - eps) * float(planck.signal(background, cal)),
            "mirror": tau * (1 - rho) * float(planck.signal(atmo["t_mirr_k"], cal)),
            "air": (1 - tau + tau * (1 - tau) * rho) * float(planck.signal(atmo["t_atm_k"], cal)),
        }
        total = sum(terms.values())
        return {k: v / total for k, v in terms.items()} if total else None

    # Layers

    def masks(self, roi: EllipseRoi | None = None) -> dict[str, NDArray[np.bool_]]:
        """The region and its saturated pixels in the frame in view."""
        counts = self.review.counts()
        roi = roi or self.review.roi
        if counts is None or roi is None:
            return {}
        region = ellipse_mask(counts.shape, roi)
        if not region.any():
            return {}
        out = {"region": region}
        source = self.review.session.ir
        header = source.header if source is not None else None
        if header is not None:
            out["saturated"] = region & saturated(counts, header.raw_min, header.raw_max)
        return out

    def detect_region(self) -> EllipseRoi | None:
        """Production's detector on the accepted result's variance image, or None."""
        images = self._overview
        if images is None:
            return None
        try:
            return detect.detect(images["variance"]).roi
        except ValueError:
            return None

    # Curves

    def temperature_series(self) -> dict[str, NDArray[np.float64]] | None:
        """Per-frame temperature, its σ and the region's mean signal on exposure time.

        The temperature is the one the result reports: the mean pixel temperature,
        or the temperature of the region's mean signal for a result made with
        ``temperature_of_mean_signal`` or by an earlier version.
        """
        result = self._result
        if result is None or result.frames is None:
            return None
        f = result.frames
        reported = f["t_back_k"]
        pixel_quantity = result.summary.get("back_temperature_quantity") == "mean_pixel_temperature"
        if "t_mean_pixel_k" in f.columns and (
            pixel_quantity or f["t_mean_pixel_k"].is_finite().any()
        ):
            # A filter that left no pixel reports no temperature: the frames then describe
            # the whole region only for viewing, and their curve is not the result's.
            reported = f["t_mean_pixel_k"]
        return {
            "time_s": f["time_s"].to_numpy(),
            "t_back_k": reported.to_numpy(),
            "sigma": f["sigma_total"].to_numpy(),
            "mean_roi": f["mean_roi"].to_numpy(),
        }

    def budget(self) -> dict[str, NDArray[np.float64]] | None:
        """The σ components on the 1 s grid, K."""
        result = self._result
        if result is None:
            return None
        p = result.product
        return {
            "time_s": p["time_s"].to_numpy(),
            "shared": p["tc_sigma_shared_k"].to_numpy(),
            "emissivity": p["tc_sigma_emis_ind_k"].to_numpy(),
            "spatial": p["tc_sigma_spatial_k"].to_numpy(),
            "reflected": p["tc_sigma_reflected_k"].to_numpy(),
            "camera": p["tc_sigma_camera_k"].to_numpy(),
            "total": p["tc_back_1_sigma_k"].to_numpy(),
        }

    def emissivity(
        self,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], tuple[float, float] | None] | None:
        """The ε(T) lookup and the run's temperature range (when processed)."""
        curve = self._curve
        if curve is None:
            return None
        series = self.temperature_series()
        span = None
        if series is not None:
            t = series["t_back_k"][np.isfinite(series["t_back_k"]) & (series["time_s"] >= 0)]
            if t.size:
                span = (float(t.min()), float(t.max()))
        return curve.t_k, curve.eps, span


__all__ = ["CAVITY_MODES", "MODES", "OVERVIEW_MODES", "IrModel", "Shown"]
