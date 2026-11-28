"""Figures of a slug run's emissivity extraction: the region and ε against temperature.

:func:`region_figure` shows the region around the thermocouple tip on the
slug's face at the hottest window, close up, with the pixels left out for
heating unlike the paint (the retainer plates) hatched; :func:`emissivity_figure`
shows every usable row's emissivity against the slug temperature, one colour
per window, with each window's median and the table's rows marked.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from capa_analyze.plotting.figures import require_matplotlib

if TYPE_CHECKING:
    from matplotlib.figure import Figure

Array = NDArray[np.floating]

WINDOW_COLOURS: dict[str, str] = {
    "approach": "#9db7d5",
    "hold": "#2a78d6",
    "purge": "#d6612a",
    "hold_after_purge": "#8a4fbf",
    "cooldown": "#3a9a5b",
    "baseline": "#8a8a8a",
}
"""Colour of each slug-holds window; other windows are grey."""


def region_figure(
    hot: Array,
    cold: Array,
    face: NDArray[np.bool_],
    region: NDArray[np.bool_],
    excluded: NDArray[np.bool_],
    tip: tuple[float, float],
    radius_px: float,
    title: str,
    hot_label: str = "hottest window",
) -> Figure:
    """The region on the face: whole face and close up at the hot image, and the rise.

    Args:
        hot: Mean image of the hottest window, counts.
        cold: Mean image of the cold window, counts.
        face: Pixels of the slug's face.
        region: Pixels of the region.
        excluded: Pixels left out for heating unlike the paint.
        tip: The thermocouple tip ``(x, y)``, pixels.
        radius_px: Radius of the circle around it, pixels.
        title: The figure title.
        hot_label: What the hot image is, for the panel titles.
    """
    require_matplotlib()
    from matplotlib.figure import Figure  # noqa: PLC0415
    from matplotlib.patches import Circle  # noqa: PLC0415

    rise = hot - cold
    rel = 100.0 * (rise / float(np.median(rise[face])) - 1.0)
    shown = hot - float(np.median(hot[face]))
    fig = Figure(figsize=(14.0, 4.8))
    axes = fig.subplots(1, 3)
    ys, xs = np.nonzero(face)
    panels = (
        (shown, f"Whole face, {hot_label}: counts − face median", False, None),
        (shown, f"Close up, {hot_label}: counts − face median", True, None),
        (rel, "Close up, rise from the cold image: % off the face's median", True, 3.0),
    )
    for ax, (image, label, zoom, limit) in zip(axes, panels, strict=True):
        lim = limit if limit is not None else float(np.percentile(np.abs(image[face]), 99))
        im = ax.imshow(image, cmap="coolwarm", vmin=-lim, vmax=lim, interpolation="nearest")
        left_out = (excluded & face).astype(float)
        ax.contourf(left_out, levels=[0.5, 1.5], colors="none", hatches=["////"])
        ax.contour(left_out, levels=[0.5], colors="k", linewidths=1.0)
        ax.contour(region.astype(float), levels=[0.5], colors="lime", linewidths=2.0)
        ax.add_patch(Circle(tip, radius_px, fill=False, ls=":", color="lime", lw=1.0))
        ax.plot(*tip, "k+", ms=12, mew=1.8)
        if zoom:
            half = 3.0 * radius_px
            ax.set_xlim(tip[0] - half, tip[0] + half)
            ax.set_ylim(tip[1] + half, tip[1] - half)
        else:
            ax.set_xlim(xs.min() - 5, xs.max() + 5)
            ax.set_ylim(ys.max() + 5, ys.min() - 5)
        ax.set_title(label, fontsize=9)
        ax.set_xlabel("x (px)")
        ax.set_ylabel("y (px)")
        ax.grid(False)
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    return fig


def emissivity_figure(
    t_tc_k: Array,
    eps: Array,
    window: NDArray[np.str_],
    window_n: NDArray[np.integer],
    usable: NDArray[np.bool_],
    valid: NDArray[np.bool_],
    title: str,
    reference: tuple[Array, Array, str] | None = None,
    order: Sequence[str] = ("approach", "hold", "purge", "hold_after_purge", "cooldown"),
) -> Figure:
    """Every usable row's emissivity against the slug temperature, by window.

    Args:
        t_tc_k: Slug temperature of each row, K.
        eps: Emissivity of each row.
        window: Window of each row.
        window_n: Its number.
        usable: Rows with an emissivity.
        valid: Rows the table takes.
        title: The figure title.
        reference: Another curve to compare, ``(T K, ε, label)``.
        order: Windows in legend order (others follow).
    """
    require_matplotlib()
    from matplotlib.figure import Figure  # noqa: PLC0415

    fig = Figure(figsize=(9.0, 5.0))
    ax = fig.subplots()
    t_c = np.asarray(t_tc_k, dtype=float) - 273.15
    names = [n for n in order if (usable & (window == n)).any()]
    names += sorted({str(n) for n in window[usable]} - set(names) - {""})
    for name in names:
        sel = usable & (window == name)
        colour = WINDOW_COLOURS.get(name, "#8a8a8a")
        ax.scatter(t_c[sel], eps[sel], s=2, alpha=0.25, color=colour, lw=0, rasterized=True)
        for n in np.unique(window_n[sel]):
            one = sel & (window_n == n)
            ax.errorbar(
                np.median(t_c[one]),
                np.median(eps[one]),
                yerr=[
                    [np.median(eps[one]) - np.percentile(eps[one], 25)],
                    [np.percentile(eps[one], 75) - np.median(eps[one])],
                ],
                fmt="o",
                ms=5,
                color=colour,
                mec="k",
                mew=0.6,
                capsize=2,
            )
        ax.plot([], [], "o", color=colour, mec="k", mew=0.6, label=f"{name} (median, IQR)")
    if valid.any():
        ax.scatter([], [], s=12, facecolor="none", edgecolor="k", lw=0.6, label="in the table")
        ax.scatter(
            t_c[valid][::50], eps[valid][::50], s=10, facecolor="none", edgecolor="k", lw=0.4
        )
    if reference is not None:
        rt, re, rlabel = reference
        ax.plot(np.asarray(rt) - 273.15, re, color="#222222", lw=1.0, ls="--", label=rlabel)
    finite = eps[usable]
    if finite.size:
        lo, hi = np.percentile(finite, [0.5, 99.5])
        pad = 0.15 * (hi - lo) + 0.005
        ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlabel("Slug temperature (°C)")
    ax.set_ylabel("Emissivity")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    return fig


__all__ = ["WINDOW_COLOURS", "emissivity_figure", "region_figure"]
