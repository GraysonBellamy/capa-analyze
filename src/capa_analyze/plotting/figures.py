"""Figures of a run and of a group's average, in production's style.

The group figures are production's ``tc_avg``, ``mlr_avg`` and ``mass_avg``
(``average.py``): every run in grey (``alpha`` 0.45, 0.8 pt), the replicate
mean in blue (1.9 pt) and a band around it (``alpha`` 0.22): ±SEM for mass and
MLR, ±combined SE for temperature, both times ``k`` (1,
production's; or 2). The temperature mean and band are drawn
only where the mean is finite, and runs without a temperature are left out,
as production does.

Every function returns a :class:`matplotlib.figure.Figure`; :func:`save`
writes it as PDF or PNG with metadata.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray

from capa_analyze.core.errors import MissingCapabilityError
from capa_analyze.plotting.style import BLUE, FIGSIZE, GRAY, RC

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

Array = NDArray[np.floating]

QUANTITIES: dict[str, tuple[str, str]] = {
    "tc": ("Back-face temperature (K)", "tc_avg"),
    "mlr": ("MLR (kg m$^{-2}$ s$^{-1}$)", "mlr_avg"),
    "mass": ("Mass (g)", "mass_avg"),
}
"""Quantity: y label and production's group file name."""


def require_matplotlib() -> None:
    """Stop with a message naming the ``plots`` extra when matplotlib is missing.

    Raises:
        MissingCapabilityError: It is missing.
    """
    try:
        import matplotlib  # noqa: F401, PLC0415
    except ImportError as exc:
        raise MissingCapabilityError(
            "Figures", 'Install the "plots" extra: uv pip install "capa-analyze[plots]"'
        ) from exc


@contextmanager
def style() -> Iterator[None]:
    """Production's matplotlib settings for the duration of a block."""
    require_matplotlib()
    import matplotlib as mpl  # noqa: PLC0415

    with mpl.rc_context(cast(Any, RC)):
        yield


def group_title(group_id: str) -> str:
    """Production's title of a group figure: ``red_oak/25kW_21O2`` → ``red oak 25 kW_21O2``."""
    species, _, condition = group_id.partition("/")
    return f"{species.replace('_', ' ')} {condition}".replace("kW", " kW").strip()


@dataclass(frozen=True)
class Series:
    """One run's curve: exposure time (s) and values."""

    time: Array
    values: Array


@dataclass(frozen=True)
class GroupPanel:
    """A group's quantity: the runs, their mean and the standard error of the band.

    Attributes:
        quantity: ``tc``, ``mlr`` or ``mass``.
        runs: Each member's curve (its whole record).
        time: The average's time axis, s.
        mean: The mean.
        band: The standard error that makes the band (SEM, or the combined SE for ``tc``).
        k: Band width in standard errors.
    """

    quantity: str
    runs: Sequence[Series]
    time: Array
    mean: Array
    band: Array
    k: int = 1


@dataclass(frozen=True)
class RunPanel:
    """A run's quantity: the curve and its band between ``lower`` and ``upper``."""

    quantity: str
    time: Array
    values: Array
    lower: Array
    upper: Array
    label: str
    band_label: str


def draw(ax: Axes, panel: GroupPanel | RunPanel, title: str) -> None:
    """Draw a panel into an axes, as the stand-alone figures draw it."""
    ylabel, _ = QUANTITIES[panel.quantity]
    if isinstance(panel, GroupPanel):
        for run in panel.runs:
            if panel.quantity != "tc" or np.isfinite(run.values).any():
                ax.plot(run.time, run.values, color=GRAY, alpha=0.45, lw=0.8)
        mean, time = panel.mean, panel.time
        shown = np.isfinite(mean) if panel.quantity == "tc" else np.ones(mean.shape, dtype=bool)
        ax.plot(time[shown], mean[shown], color=BLUE, lw=1.9, label="replicate mean")
        width = panel.k * panel.band
        times = "" if panel.k == 1 else f"{panel.k} "
        if panel.quantity == "tc":
            label = rf"$\pm$ {times}combined SE ($\mathrm{{SEM}}\oplus\overline{{\sigma_T}}$)"
        else:
            label = rf"$\pm$ {times}SEM"
        ax.fill_between(
            time[shown],
            (mean - width)[shown],
            (mean + width)[shown],
            color=BLUE,
            alpha=0.22,
            lw=0,
            label=label,
        )
    else:
        shown = np.isfinite(panel.values)
        t = panel.time
        ax.plot(t[shown], panel.values[shown], color=BLUE, lw=1.4, label=panel.label)
        ax.fill_between(
            t[shown],
            panel.lower[shown],
            panel.upper[shown],
            color=BLUE,
            alpha=0.22,
            lw=0,
            label=panel.band_label,
        )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=7, loc="best")


def figure(panel: GroupPanel | RunPanel, title: str) -> Figure:
    """A stand-alone figure of one panel (production's size)."""
    require_matplotlib()
    from matplotlib.figure import Figure  # noqa: PLC0415

    fig = Figure(figsize=FIGSIZE)
    draw(fig.subplots(), panel, title)
    return fig


def group_figure(
    quantity: str,
    runs: Sequence[Series],
    time: Array,
    mean: Array,
    band: Array,
    title: str,
    k: int = 1,
) -> Figure:
    """A group figure: the runs in grey, their mean and a band of ``k`` × ``band``
    (see :class:`GroupPanel`)."""
    return figure(GroupPanel(quantity, runs, time, mean, band, k), title)


def run_figure(
    quantity: str,
    time: Array,
    values: Array,
    lower: Array,
    upper: Array,
    title: str,
    band_label: str,
) -> Figure:
    """A run figure: the curve in blue and its band between ``lower`` and ``upper``."""
    return figure(RunPanel(quantity, time, values, lower, upper, title, band_label), title)


def save(figure: Figure, path: Path, metadata: Mapping[str, str]) -> Path:
    """Save a figure as PDF or PNG (by suffix) under a temporary name, then rename it.

    ``metadata`` goes into the PDF's document information (``Title``,
    ``Subject``, ``Keywords``) or the PNG's text chunks.
    """
    keys = ("Title", "Subject", "Keywords", "Author")
    meta = {k: v for k, v in metadata.items() if path.suffix != ".pdf" or k in keys}
    tmp = path.with_name(path.name + ".partial" + path.suffix)
    figure.savefig(tmp, bbox_inches="tight", metadata=meta)
    tmp.replace(path)
    return path


__all__ = [
    "QUANTITIES",
    "GroupPanel",
    "RunPanel",
    "Series",
    "draw",
    "figure",
    "group_figure",
    "group_title",
    "require_matplotlib",
    "run_figure",
    "save",
    "style",
    "temperature_map",
]


def temperature_map(
    image: NDArray[np.floating],
    title: str,
    vmin: float | None = None,
    vmax: float | None = None,
    outline: NDArray[np.floating] | None = None,
) -> Figure:
    """An object-temperature image with a colour bar (``inferno``, K).

    Args:
        image: ``(height, width)`` kelvin; NaN shows as blank.
        title: The figure title.
        vmin, vmax: Colour range; the image's 1st and 99.9th percentiles by default.
        outline: ``(n, 2)`` pixel coordinates ``(x, y)`` of the region, drawn in white.
    """
    require_matplotlib()
    from matplotlib.figure import Figure  # noqa: PLC0415

    finite = image[np.isfinite(image)]
    lo = vmin if vmin is not None else (float(np.percentile(finite, 1)) if finite.size else 0.0)
    hi = vmax if vmax is not None else (float(np.percentile(finite, 99.9)) if finite.size else 1.0)
    fig = Figure(figsize=FIGSIZE)
    ax = fig.subplots()
    shown = ax.imshow(image, cmap="inferno", vmin=lo, vmax=hi, interpolation="nearest")
    if outline is not None:
        closed = np.vstack([outline, outline[:1]])
        ax.plot(closed[:, 0], closed[:, 1], color="white", lw=1.2)
    ax.set_title(title)
    ax.set_xlabel("x (px)")
    ax.set_ylabel("y (px)")
    ax.grid(False)
    fig.colorbar(shown, ax=ax, label="Object temperature (K)")
    return fig
