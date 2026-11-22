"""The curve panel of the composite video, drawn once (production's ``build_panel``).

The panel is drawn with matplotlib a single time: every curve in light grey
over the whole window, the cooldown after the exposure shaded, a legend
between each title and its axes. The video then colours each curve up to the
cursor frame by frame (``capa_analyze.export.video``), which needs the pixel
position of every point: :func:`curves_panel` returns the image and that
geometry. Colours and layout follow the research repo's
``capa_video_sync.py``.
"""

from __future__ import annotations

import io
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from capa_analyze.plotting.figures import require_matplotlib

MLR = "#2a78d6"
TEMPERATURE = "#eb6834"
TEMPERATURE_AFTER = "#f3ac8e"
COOL = "#f1f0ea"
TRACE = "#c3c2b7"
GRID = "#e1e0d9"
INK = "#0b0b0b"
INK2 = "#52514e"
SURFACE = "#fcfcfb"

Array = NDArray[np.floating]


def rgb(colour: str) -> tuple[int, int, int]:
    """``#rrggbb`` to an RGB tuple."""
    h = colour.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


@dataclass(frozen=True)
class Curve:
    """One curve: time (s), values, colour, legend label, value format, value tag."""

    time: Array | None
    values: Array | None
    colour: str
    label: str
    fmt: str = ".0f"
    tag: str = ""


@dataclass(frozen=True)
class CurveAxis:
    """One axes of the panel: its title and curves."""

    title: str
    curves: Sequence[Curve]


@dataclass
class AxisGeometry:
    """Where one axes of the panel is, in panel pixels.

    Attributes:
        box: ``(x0, x1, y_top, y_bottom)`` of the plotting area.
        y_title: Baseline of the title line (the live values are printed there).
        t0, t1: The time span of the x axis, s.
        curves: ``(time, values, points, colour, fmt, tag)`` of each drawn curve;
            ``points`` are the pixel positions ``(n, 2)``.
    """

    box: tuple[float, float, float, float]
    y_title: float
    t0: float
    t1: float
    curves: list[tuple[Array, Array, NDArray[np.float64], tuple[int, int, int], str, str]] = field(
        default_factory=list
    )

    def x(self, t: float) -> float:
        """Pixel column of time ``t``."""
        x0, x1, _, _ = self.box
        return x0 + (x1 - x0) * (t - self.t0) / (self.t1 - self.t0)


def curves_panel(
    axes: Sequence[CurveAxis],
    t0: float,
    t1: float,
    exposure_end: float | None,
    size: tuple[int, int] = (1920, 360),
) -> tuple[NDArray[np.uint8], list[AxisGeometry]]:
    """The static panel and its geometry.

    Args:
        axes: The axes, side by side.
        t0, t1: The window, s of exposure time.
        exposure_end: End of the exposure, s (the cooldown after it is shaded), or None.
        size: ``(width, height)`` in pixels.

    Returns:
        The RGB image ``(height, width, 3)`` and one geometry per axes.
    """
    require_matplotlib()
    from matplotlib.figure import Figure  # noqa: PLC0415
    from matplotlib.lines import Line2D  # noqa: PLC0415

    dpi = 100
    fig = Figure(figsize=(size[0] / dpi, size[1] / dpi), dpi=dpi)
    fig.patch.set_facecolor(SURFACE)
    subplots = fig.subplots(1, len(axes), sharex=True, squeeze=False)[0]
    fig.subplots_adjust(left=0.05, right=0.985, top=0.74, bottom=0.17, wspace=0.14)
    for ax, spec in zip(subplots, axes, strict=True):
        ax.set_facecolor(SURFACE)
        ax.set_xlim(t0, t1)
        if exposure_end is not None and exposure_end < t1:
            ax.axvspan(exposure_end, t1, color=COOL, lw=0, zorder=0)
        lo, hi, handles = np.inf, -np.inf, []
        for curve in spec.curves:
            if curve.time is None or curve.values is None or not np.isfinite(curve.values).any():
                handles.append(
                    Line2D([], [], color=TRACE, lw=0, label=curve.label + ": not available")
                )
                continue
            ax.plot(curve.time, curve.values, color=TRACE, lw=1.4)
            handles.append(Line2D([], [], color=curve.colour, lw=2, label=curve.label))
            lo = min(lo, float(np.nanmin(curve.values)))
            hi = max(hi, float(np.nanmax(curve.values)))
        if not np.isfinite(lo):
            lo, hi = 0.0, 1.0
        pad = 0.06 * (hi - lo if hi > lo else 1.0)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(spec.title, loc="left", fontsize=11, color=INK, pad=34)
        ax.grid(True, color=GRID, lw=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(TRACE)
        ax.tick_params(colors=INK2, labelsize=9)
        ax.axvline(0, color=TRACE, lw=0.8, ls="--")
        if exposure_end is not None:
            ax.axvline(exposure_end, color=TRACE, lw=0.8, ls="--")
        ax.legend(
            handles=handles,
            loc="lower left",
            bbox_to_anchor=(0.0, 1.0),
            fontsize=8,
            frameon=False,
            labelcolor=INK2,
            handlelength=1.6,
            borderaxespad=0.2,
            borderpad=0.0,
            labelspacing=0.25,
        )
        ax.set_xlabel("test time (s)   [shaded: heater moved off]", color=INK2, fontsize=10)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="rgba", dpi=dpi, facecolor=SURFACE)
    image = np.frombuffer(buffer.getvalue(), dtype=np.uint8).reshape(size[1], size[0], 4)
    image = np.ascontiguousarray(image[:, :, :3])
    height = image.shape[0]
    geometry = []
    for ax, spec in zip(subplots, axes, strict=True):
        bb = ax.get_window_extent()
        title = ax.title.get_window_extent()
        geo = AxisGeometry(
            (float(bb.x0), float(bb.x1), float(height - bb.y1), float(height - bb.y0)),
            float(height - title.y0),
            t0,
            t1,
        )
        for curve in spec.curves:
            if curve.time is None or curve.values is None:
                continue
            t = np.asarray(curve.time, dtype=float)
            v = np.asarray(curve.values, dtype=float)
            pts = ax.transData.transform(np.column_stack([t, v]))
            pts[:, 1] = height - pts[:, 1]
            geo.curves.append((t, v, pts, rgb(curve.colour), curve.fmt, curve.tag))
        geometry.append(geo)
    return image.astype(np.uint8), geometry


def colour_lut(name: str = "inferno") -> NDArray[np.uint8]:
    """A matplotlib colour map as a ``(256, 3)`` RGB table."""
    require_matplotlib()
    import matplotlib as mpl  # noqa: PLC0415

    table = mpl.colormaps[name](np.linspace(0.0, 1.0, 256))[:, :3]
    return np.asarray(np.rint(table * 255), dtype=np.uint8)


__all__ = [
    "AxisGeometry",
    "Curve",
    "CurveAxis",
    "colour_lut",
    "curves_panel",
    "rgb",
]
