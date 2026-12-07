"""View-model of the IR workspace's Cavity page: the run's cavity bands, read from
its accepted result (``app.cavity``), never fitted here."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QObject, Signal

from capa_analyze.app.cavity import CHECK_LABELS, NOT_PROCESSED, CavityReport
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.gui.viewmodels.run import RunModel

IMAGES = (
    ("fit", "Fit image: mean counts of the fit stretch"),
    ("model", "Model: the fitted image model"),
    ("residual", "Residual: image minus model"),
)
"""What the page's image can show."""

BANDS = (
    ("wall_one_level", "Insulation bore wall, one level", 2.0, False),
    ("wall_top", "Insulation bore wall, top", 1.0, False),
    ("wall_bottom", "Insulation bore wall, bottom", 1.0, True),
    ("ring_underside_inner", "Insulation underside, inner edge", 1.5, False),
    ("ring_underside_outer", "Insulation underside, outer edge", 1.5, True),
    ("holder_bore_top", "Pedestal bore wall, top", 1.5, False),
    ("holder_bore_bottom", "Pedestal bore wall, bottom", 1.5, True),
    ("holder_underside_inner", "Pedestal underside, inner edge", 1.0, False),
    ("holder_underside_outer", "Pedestal underside, outer edge", 1.0, True),
)
"""The surfaces plotted through the run: column stem, label, line width, and whether
dashed (the second of a pair, its bottom or outer edge)."""

CIRCLE_LABELS = {
    "Opening (the bore's top edge)": "Insulation bore top edge",
    "Bore's bottom edge": "Insulation bore bottom edge",
    "Cup floor's opening": "Cup floor cutout",
    "Holder bore's corner": "Pedestal inner corner",
    "Holder's outer edge": "Pedestal outer edge",
    "Anchor ring's edge": "Anchor inner edge",
}
"""Normalize saved legacy circle labels to the standardized instrument nomenclature."""

NO_RESULT = "No result yet: process the run to see its cavity bands."


@dataclass(frozen=True)
class CheckRow:
    """One gate as the page lists it."""

    label: str
    value: str
    limit: str
    outcome: str
    passed: bool


class CavityModel(QObject):
    """The Cavity page's data.

    Signals:
        changed: The run or its accepted result changed; redraw the page.
    """

    changed = Signal()

    def __init__(self, review: RunModel, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.review = review
        review.runOpened.connect(self._reset)
        review.irReady.connect(self._reset)
        review.resultChanged.connect(self._reset)

    def _reset(self) -> None:
        for name in ("_report", "_why"):
            self.__dict__.pop(name, None)
        self.changed.emit()

    @cached_property
    def _report(self) -> CavityReport | None:
        result = self.review.mass_result()
        if result is None:
            return None
        try:
            return result.cavity()
        except CapaAnalyzeError:
            return None

    @property
    def report(self) -> CavityReport | None:
        """The cavity bands of the accepted result, when the stage fitted the run."""
        report = self._report
        return report if report is not None and report.ran else None

    def message(self) -> str | None:
        """Why there is nothing to show, or None."""
        if self.review.mass_result() is None:
            return NO_RESULT
        report = self._report
        if report is None:
            return NOT_PROCESSED
        if not report.ran:
            return f"The cavity bands stage did not fit this run. {report.why_not or ''}".strip()
        return None

    def window(self) -> tuple[int, int, int, int] | None:
        """The fit's window on the full IR frame: ``(x0, y0, width, height)`` in px."""
        report = self.report
        if report is None:
            return None
        w = report.record.get("window")
        if not isinstance(w, list) or len(w) != 4:
            return None
        return (int(w[0]), int(w[1]), int(w[2]), int(w[3]))

    def image(self, kind: str) -> NDArray[np.float64] | None:
        """One of the fit's images over its window, or None."""
        report = self.report
        if report is None:
            return None
        value = report.images.get(kind)
        return None if value is None else np.asarray(value, dtype=float)

    def image_unavailable(self, kind: str) -> str | None:
        """Why a cavity fit image cannot be shown on the IR view, or None when it can."""
        why = self.message()
        if why is not None:
            return why
        if self.image(kind) is None or self.window() is None:
            return "The accepted result has no cavity fit image."
        return None

    def full_image(
        self, kind: str, shape: tuple[int, int] | None = None
    ) -> NDArray[np.float64] | None:
        """One of the fit's images placed on the full IR frame (NaN outside its window)."""
        crop = self.image(kind)
        win = self.window()
        if crop is None or win is None:
            return None
        x0, y0, ww, hh = win
        ch, cw = crop.shape[:2]
        hh = min(hh, ch)
        ww = min(ww, cw)
        h = max(shape[0], y0 + hh) if shape is not None else y0 + hh
        w = max(shape[1], x0 + ww) if shape is not None else x0 + ww
        out = np.full((h, w), np.nan, dtype=float)
        out[y0 : y0 + hh, x0 : x0 + ww] = crop[:hh, :ww]
        return out

    def mask(self) -> NDArray[np.bool_] | None:
        """The pixels the fit used, over its window."""
        report = self.report
        if report is None or "mask" not in report.images:
            return None
        return np.asarray(report.images["mask"], dtype=bool)

    def excluded_mask(self, shape: tuple[int, int] | None = None) -> NDArray[np.bool_] | None:
        """Pixels inside the fit's window that the fit did not use, on the full IR frame."""
        used = self.mask()
        win = self.window()
        if used is None or win is None:
            return None
        x0, y0, ww, hh = win
        mh, mw = used.shape[:2]
        hh = min(hh, mh)
        ww = min(ww, mw)
        h = max(shape[0], y0 + hh) if shape is not None else y0 + hh
        w = max(shape[1], x0 + ww) if shape is not None else x0 + ww
        out = np.zeros((h, w), dtype=bool)
        out[y0 : y0 + hh, x0 : x0 + ww] = ~used[:hh, :ww]
        return out

    def circles(self) -> list[tuple[str, float, float, float]]:
        """The fitted edges on the full IR frame: label, centre x and y, radius, px."""
        report = self.report
        if report is None:
            return []
        return [
            (
                CIRCLE_LABELS.get(str(c["label"]), str(c["label"])),
                float(c["cx"]),
                float(c["cy"]),
                float(c["r_px"]),
            )
            for c in report.record.get("circles", [])
        ]

    def bands(self) -> list[tuple[str, NDArray[np.float64], NDArray[np.float64], float, bool]]:
        """Each plotted surface through the run: label, exposure time (s), K, line width,
        dashed. Rows that are not covered are left out (NaN)."""
        report = self.report
        if report is None or report.series is None:
            return []
        series = report.series
        t = series["time_s"].to_numpy().astype(float)
        covered = series["covered"].to_numpy().astype(bool)
        out = []
        for stem, label, width, dashed in BANDS:
            col = f"{stem}_k"
            if col in series.columns:
                values = np.where(covered, series[col].to_numpy().astype(float), np.nan)
                out.append((label, t, values, width, dashed))
        return out

    def backgrounds(self) -> list[tuple[str, NDArray[np.float64], NDArray[np.float64]]]:
        """The camera bands' effective background through the run, and the background
        the result used when that was another: label, exposure time (s), K."""
        report = self.report
        if report is None or report.series is None:
            return []
        out = []
        series = report.series
        if "camera_background_k" in series.columns:
            out.append(
                (
                    "Background, camera bands",
                    series["time_s"].to_numpy().astype(float),
                    series["camera_background_k"].to_numpy().astype(float),
                )
            )
        result = self.review.mass_result()
        provider = report.background_provider
        if result is not None and result.frames is not None and provider != "camera_bands":
            frames = result.frames
            if "background_k" in frames.columns:
                out.append(
                    (
                        f"Background in use ({provider.replace('_', ' ')})",
                        frames["time_s"].to_numpy().astype(float),
                        frames["background_k"].to_numpy().astype(float),
                    )
                )
        return out

    def tsurr(self) -> dict[str, NDArray[np.float64]] | None:
        """The back boundary's T_surr through the run (coupon runs): ``time_s``, the
        nominal, its provisional ``low`` and ``high``, and the whole ``bore_disc``'s, K."""
        report = self.report
        if report is None or report.tsurr is None:
            return None
        t = report.tsurr
        return {
            "time_s": t["time_s"].to_numpy().astype(float),
            "t_surr": t["t_surr_k"].to_numpy().astype(float),
            "low": t["t_surr_low_k"].to_numpy().astype(float),
            "high": t["t_surr_high_k"].to_numpy().astype(float),
            "bore_disc": t["t_surr_bore_disc_k"].to_numpy().astype(float),
        }

    def r0_scan(self) -> tuple[NDArray[np.float64], NDArray[np.float64], float, float] | None:
        """The residual against the opening's radius: radii, rms, the fitted radius
        and the scan's minimum."""
        report = self.report
        if report is None or not report.r0_scan:
            return None
        scan = report.r0_scan
        return (
            np.asarray(scan["r0_px"], float),
            np.asarray(scan["rms"], float),
            float(report.geometry["r0_px"]),
            float(scan["minimum_px"]),
        )

    def checks(self) -> list[CheckRow]:
        """Each gate with its value, limit and outcome."""
        report = self.report
        if report is None:
            return []
        rows = []
        for c in report.checks:
            unit = {"px": " px", "counts": " counts"}.get(c["unit"], "")
            outcome = "passed" if c["passed"] else str(c["code"])
            if c.get("not_judged"):
                outcome = f"not judged: {c['not_judged']}"
            rows.append(
                CheckRow(
                    CHECK_LABELS.get(c["name"], c["name"]),
                    f"{c['value']:.4g}{unit}",
                    f"{c['limit']:.4g}{unit}",
                    outcome,
                    bool(c["passed"]),
                )
            )
        return rows

    def summary(self) -> str:
        """One line: the insulation bore top edge, bore diameter, pedestal outer edge and scale."""
        report = self.report
        if report is None:
            return ""
        g, h = report.geometry, report.holder
        text = (
            f"Insulation bore top edge {g['r0_px']:.3f} px (bore Ø {g['bore_mm']:.2f} mm); "
            f"pedestal outer edge {h['radius_px']:.2f} px (rig entry {h['expected_px']:.2f}: "
            f"image scale {h['scale']:.4f})"
        )
        if g.get("r_anchor_px") is not None:
            text += f"; anchor inner edge {g['r_anchor_px']:.2f} px"
        return text


__all__ = ["BANDS", "IMAGES", "NO_RESULT", "CavityModel", "CheckRow"]
