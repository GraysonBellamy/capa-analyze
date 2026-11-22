"""The built-in steps a filter chains: tests that remove foil, and finishing steps.

Every step reads the :class:`Scene` (the region's pixel temperatures over time
and its geometry) and the :class:`State` left by the steps before it, and says
which pixels it removes and what it measured to decide (a map in its own
unit), so the IR workspace can show both. A step never removes pixels itself:
:func:`capa_analyze.methods.filters.chain.run_filter` does, from its outcome. Each step's settings are a
dataclass whose fields carry a label, a unit, a range and a one-line
description (:data:`STEPS`).

The tests and their numbers are the research repo's bonded-region rules
(``capa_backface_foil_balance.py``, ``classify``): the foil still bonded at
the end of the record was bonded throughout, because a bond that fails never
re-forms, so only the state at the end of the record is judged.

| Step | Removes |
|---|---|
| ``edge_trim`` | the outer ``edge_mm`` of the region (the region's interior is the rest) |
| ``heater_off_loss`` | foil that lost heat of its own when the heater moved away |
| ``sudden_fall`` | foil that fell fast with the heater on |
| ``ring_deviation`` | foil colder (or hotter) than its ring at the end of the record |
| ``margin`` | a margin around everything the tests removed, and inside the interior's edge |
| ``drop_small_pieces`` | pieces of the region smaller than ``min_area_mm2`` |
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage as ndi

from capa_analyze.methods.filters.foil import SIGMA_SB, Foil

Mask = NDArray[np.bool_]
Image = NDArray[np.float64]


@dataclass(frozen=True)
class Scene:
    """What the steps read.

    Attributes:
        t_s: Exposure time of each image, s.
        images: Pixel temperatures ``(frames, rows, cols)``, K; NaN outside the
            region and where a pixel has no temperature.
        region: The region before filtering ``(rows, cols)``.
        centre: Its centre ``(row, col)`` in these pixels.
        px_mm: Size of a pixel, mm.
        heater_off_s: Exposure time the heater moves away, s.
        judge_at_s: End of the record the region is judged at, s (the heater-off
            time, or earlier when the coupon lifts off before it).
        foil: The foil under the coupon.
    """

    t_s: NDArray[np.float64]
    images: NDArray[np.floating]
    region: Mask
    centre: tuple[float, float]
    px_mm: float
    heater_off_s: float
    judge_at_s: float
    foil: Foil = field(default_factory=Foil)

    @property
    def rr_mm(self) -> Image:
        """Distance of each pixel from the region's centre, mm."""
        rows, cols = self.region.shape
        y, x = np.indices((rows, cols))
        return np.asarray(np.hypot(y - self.centre[0], x - self.centre[1]) * self.px_mm)

    @property
    def heater_off_in_record(self) -> bool:
        """The heater moves away at the end of the judged record (within 1 s)."""
        return bool(self.heater_off_s <= self.judge_at_s + 1.0)

    def disc(self, radius_mm: float) -> Mask:
        """A disc structuring element of ``radius_mm``."""
        r = round(radius_mm / self.px_mm)
        y, x = np.ogrid[-r : r + 1, -r : r + 1]
        return np.asarray(y**2 + x**2 <= r**2, dtype=np.bool_)

    def mean_over(self, start_s: float, end_s: float) -> Image:
        """Mean image over ``start_s < t ≤ end_s``, NaN where no frame has a value."""
        sel = (self.t_s > start_s) & (self.t_s <= end_s)
        return _nanmean(self.images[sel])


def _nanmean(stack: NDArray[np.floating]) -> Image:
    """Mean over the first axis, NaN (without a warning) where nothing has a value."""
    a = np.asarray(stack, dtype=float)
    ok = np.isfinite(a)
    n = ok.sum(axis=0)
    total = np.where(ok, a, 0.0).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.asarray(np.where(n > 0, total / n, np.nan))


@dataclass
class State:
    """The region as the steps leave it.

    Attributes:
        kept: Pixels still in the region.
        interior: The region's interior (after the edge trim; the region before it).
        removed_by_tests: Pixels removed by tests so far (not by finishing steps).
        heater_off_read: The heater-off loss was read (the ring comparison's hot
            side stands in for it otherwise).
    """

    kept: Mask
    interior: Mask
    removed_by_tests: Mask
    heater_off_read: bool = False


@dataclass(frozen=True)
class Outcome:
    """What one step did.

    Attributes:
        removed: Pixels it removed (of those still kept).
        measure: The map it decided on, in ``unit``, or None.
        unit: Unit of ``measure``.
        threshold: The value the map was compared with, or None.
        note: Why it was skipped (a phrase: "too few frames around heater-off"), or a
            short fact.
        skipped: It did not apply to this run.
    """

    removed: Mask
    measure: Image | None = None
    unit: str = ""
    threshold: float | None = None
    note: str = ""
    skipped: bool = False


def setting(label: str, unit: str, lo: float, hi: float, help: str) -> Any:
    """A step setting's description, for the filter file and the IR workspace's sliders."""
    return {"label": label, "unit": unit, "min": lo, "max": hi, "help": help}


# Settings ----------------------------------------------------------------------


@dataclass(frozen=True)
class EdgeTrim:
    """Trim the region's edge: the interior is what lies more than ``edge_mm`` inside it."""

    edge_mm: float = field(
        default=2.0,
        metadata=setting(
            "Edge trim", "mm", 0.0, 10.0, "Width cut from the region's edge (smoothing reaches it)."
        ),
    )


@dataclass(frozen=True)
class HeaterOffLoss:
    """Foil that lost heat of its own when the heater moved away.

    Over the step from the last ``window_s`` of exposure to the ``window_s``
    ending ``after_s`` after it, the thin-sheet balance gives the change in the
    heat a pixel receives from above. Within ``after_s`` the back face of a
    bonded column cannot respond to the heater's removal (the char's diffusion
    time is minutes), so a pixel that lost more than ``loss_w_m2`` had a
    source of its own: the heater's light through the edge gap or a crack.
    Read only where the heater moves at the end of the judged record.
    """

    loss_w_m2: float = field(
        default=250.0,
        metadata=setting(
            "Heat lost",
            "W/m²",
            0.0,
            2000.0,
            "Remove foil that lost more heat from above than this at heater-off.",
        ),
    )
    after_s: float = field(
        default=8.0,
        metadata=setting("After heater-off", "s", 2.0, 30.0, "When the step is read."),
    )
    window_s: float = field(
        default=2.0,
        metadata=setting("Averaging window", "s", 0.5, 10.0, "Frames averaged at each end."),
    )
    smooth_px: float = field(
        default=2.0,
        metadata=setting("Smoothing", "px", 0.0, 6.0, "Gaussian smoothing of the maps."),
    )
    emissivity: float = field(
        default=0.917,
        metadata=setting("Foil emissivity", "", 0.5, 1.0, "Painted foil (integrating sphere)."),
    )
    h_gap_w_m2k: float = field(
        default=5.22,
        metadata=setting("Gap coefficient", "W/m²/K", 0.0, 50.0, "Gas gap below the foil (CFD)."),
    )


@dataclass(frozen=True)
class SuddenFall:
    """Foil that fell more than ``fall_k`` within ``window_s`` with the heater on.

    A bonded column (about 1 kJ/m²K within reach of the back face, heater still
    on) cannot fall 1 K/s; loose foil does it in seconds. A three-frame running
    median comes first, so one bad frame cannot trigger it; only falls complete
    by the end of the record count, from ``start_s`` on.
    """

    fall_k: float = field(
        default=5.0,
        metadata=setting("Fall", "K", 0.5, 50.0, "Remove foil that fell more than this."),
    )
    window_s: float = field(
        default=5.0,
        metadata=setting("Within", "s", 1.0, 30.0, "The time the fall happens in."),
    )
    start_s: float = field(
        default=30.0,
        metadata=setting("From", "s", 0.0, 120.0, "Falls before this are not looked at."),
    )


@dataclass(frozen=True)
class RingDeviation:
    """Foil colder (or hotter) than the foil at the same radius at the end of the record.

    On the mean map of the last ``end_window_s`` of the record, a pixel more than
    ``below_k`` under the reference of its ``ring_mm`` ring about the centre
    falls behind: a gap opening under a coupon that is still heating slows the
    foil without it ever falling. The reference is the median of the ring's
    foil kept by the tests before this one, away from the interior's edge, taken
    once and again with foil more than ``above_k`` above the first set aside, so
    lit foil never sets it. The same radius takes out the cavity pattern (the
    centre runs colder than the rim). Foil more than ``above_k`` over the
    reference is lit by the heater; that side is read only where the heater
    moves after the record, or the heater-off loss could not be read for another
    reason (``hot_side = "unless_heater_off_read"``).
    """

    below_k: float = field(
        default=10.0,
        metadata=setting("Colder than its ring", "K", 1.0, 50.0, "Remove foil this far below."),
    )
    above_k: float = field(
        default=10.0,
        metadata=setting("Hotter than its ring", "K", 1.0, 50.0, "Remove foil this far above."),
    )
    hot_side: str = field(
        default="unless_heater_off_read",
        metadata={
            "label": "Hot side",
            "choices": ("unless_heater_off_read", "always", "never"),
            "help": "When foil hotter than its ring is removed.",
        },
    )
    ring_mm: float = field(
        default=4.0, metadata=setting("Ring width", "mm", 1.0, 10.0, "Width of each ring.")
    )
    min_pixels: int = field(
        default=20,
        metadata=setting("Pixels per ring", "px", 5, 200, "A ring with fewer sets no reference."),
    )
    end_window_s: float = field(
        default=10.0,
        metadata=setting("End window", "s", 1.0, 60.0, "Last seconds of the record averaged."),
    )
    reference_edge_mm: float = field(
        default=3.0,
        metadata=setting(
            "Reference edge",
            "mm",
            0.0,
            10.0,
            "Foil this near the interior's edge sets no reference.",
        ),
    )


@dataclass(frozen=True)
class Margin:
    """A margin of ``guard_mm`` around everything the tests removed, and inside the
    interior's edge."""

    guard_mm: float = field(
        default=3.0,
        metadata=setting("Margin", "mm", 0.0, 10.0, "Width around removed foil and the edge."),
    )


@dataclass(frozen=True)
class DropSmallPieces:
    """Pieces of the region smaller than ``min_area_mm2`` are dropped."""

    min_area_mm2: float = field(
        default=100.0,
        metadata=setting("Smallest piece", "mm²", 0.0, 1000.0, "Smaller pieces are dropped."),
    )


# Steps -------------------------------------------------------------------------


def edge_trim(scene: Scene, state: State, s: EdgeTrim) -> Outcome:
    """Pixels within ``edge_mm`` of the region's edge."""
    depth = np.asarray(ndi.distance_transform_edt(scene.region) * scene.px_mm, dtype=float)
    # Production's interior is ``rr < r_roi − edge``: a pixel's centre at least
    # ``edge_mm`` inside the edge, the edge half a pixel beyond the last pixel.
    interior = scene.region & (depth - 0.5 * scene.px_mm >= s.edge_mm)
    state.interior = interior
    return Outcome(state.kept & ~interior, np.where(scene.region, depth, np.nan), "mm", s.edge_mm)


def _smooth(a: Image, weight: Image, sigma: float) -> Image:
    if sigma <= 0:
        return a
    w = ndi.gaussian_filter(weight, sigma)
    wn = np.maximum(w, 1e-6)
    return np.asarray(ndi.gaussian_filter(np.nan_to_num(a) * weight, sigma) / wn)


def _slope(t: NDArray[np.float64], images: NDArray[np.floating]) -> Image:
    dt = t - t.mean()
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.asarray(
            (dt[:, None, None] * (images - _nanmean(images))).sum(axis=0) / (dt**2).sum()
        )


def heater_off_loss(scene: Scene, state: State, s: HeaterOffLoss) -> Outcome:
    """The change in heat from above over the heater-off step, W/m² (negative: lost)."""
    none = np.zeros_like(state.kept)
    if not scene.heater_off_in_record:
        return Outcome(
            none,
            note="the heater moves after the region is judged",
            skipped=True,
        )
    t, images, t_off = scene.t_s, scene.images, scene.heater_off_s
    pre = (t > t_off - s.window_s) & (t <= t_off)
    post = (t > t_off + s.after_s - s.window_s) & (t <= t_off + s.after_s)
    if pre.sum() < 2 or post.sum() < 2:
        return Outcome(none, note="too few frames around heater-off", skipped=True)
    weight = scene.region.astype(float)
    t_pre, t_post = _nanmean(images[pre]), _nanmean(images[post])
    ts_pre = _smooth(t_pre, weight, s.smooth_px)
    ts_post = _smooth(t_post, weight, s.smooth_px)
    foil = scene.foil
    px_m = scene.px_mm * 1e-3
    lap = ndi.laplace(foil.psi(ts_pre) - foil.psi(ts_post)) / px_m**2
    with np.errstate(invalid="ignore"):
        loss = (
            -(
                s.emissivity * SIGMA_SB * (ts_pre**4 - ts_post**4)
                + s.h_gap_w_m2k * (ts_pre - ts_post)
            )
            + foil.kt * lap
            + foil.heat_capacity * (_slope(t[post], images[post]) - _slope(t[pre], images[pre]))
        )
    loss = np.where(scene.region, loss, np.nan)
    if not np.isfinite(loss[state.interior]).all():
        return Outcome(
            none, loss, "W/m²", -s.loss_w_m2, "some pixels have no heat-loss value", True
        )
    with np.errstate(invalid="ignore"):
        hit = state.interior & (loss < -s.loss_w_m2)
    state.heater_off_read = True
    return Outcome(hit & state.kept, loss, "W/m²", -s.loss_w_m2)


def sudden_fall(scene: Scene, state: State, s: SuddenFall) -> Outcome:
    """The time each pixel first fell more than ``fall_k`` within ``window_s``, s."""
    t = scene.t_s
    sel = (t >= s.start_s) & (t <= scene.heater_off_s)
    none = np.zeros_like(state.kept)
    if sel.sum() < 4:
        return Outcome(
            none, note=f"too few frames with the heater on after {s.start_s:g} s", skipped=True
        )
    n = max(1, round(s.window_s / float(np.median(np.diff(t)))))
    if sel.sum() <= n:
        return Outcome(
            none,
            note=f"the heater is on for less than {s.window_s:g} s after {s.start_s:g} s",
            skipped=True,
        )
    tk = ndi.median_filter(np.asarray(scene.images[sel], dtype=float), size=(3, 1, 1))
    with np.errstate(invalid="ignore"):
        hit = (tk[:-n] - tk[n:]) > s.fall_k
    first = np.where(hit.any(axis=0), t[sel][:-n][np.argmax(hit, axis=0)], np.nan)
    first = np.where(scene.region, first, np.nan)
    with np.errstate(invalid="ignore"):
        fell = state.interior & (first <= scene.judge_at_s - s.window_s)
    return Outcome(fell & state.kept, first, "s", None)


def ring_reference(
    values: Image, rr_mm: Image, ref: Mask, ring_mm: float, min_pixels: int
) -> Image:
    """Reference at every pixel's radius: the median of ``ref`` per ring of ``ring_mm``
    (rings with at least ``min_pixels``), linear in radius between ring centres; NaN where
    no ring qualifies."""
    ref = ref & np.isfinite(values)
    if not ref.any():
        return np.full(rr_mm.shape, np.nan)
    edges = np.arange(0.0, float(rr_mm[ref].max()) + ring_mm, ring_mm)
    centres, medians = [], []
    for a, b in itertools.pairwise(edges):
        ring = (rr_mm >= a) & (rr_mm < b) & ref
        if ring.sum() >= min_pixels:
            centres.append(0.5 * (a + b))
            medians.append(float(np.median(values[ring])))
    if not centres:
        return np.full(rr_mm.shape, np.nan)
    return np.asarray(np.interp(rr_mm, centres, medians))


def ring_deviation(scene: Scene, state: State, s: RingDeviation) -> Outcome:
    """Each pixel minus its ring's reference at the end of the record, K."""
    end = scene.mean_over(scene.judge_at_s - s.end_window_s, scene.judge_at_s)
    rr = scene.rr_mm
    edge = ndi.binary_dilation(~state.interior, structure=scene.disc(s.reference_edge_mm))
    ref0 = state.interior & ~edge & ~state.removed_by_tests
    with np.errstate(invalid="ignore"):
        first = ring_reference(end, rr, ref0, s.ring_mm, s.min_pixels)
        ref = ref0 & ~(end - first > s.above_k)
        dev = end - ring_reference(end, rr, ref, s.ring_mm, s.min_pixels)
        out = state.interior & (dev < -s.below_k)
        hot = s.hot_side == "always" or (
            s.hot_side == "unless_heater_off_read" and not state.heater_off_read
        )
        if hot:
            out |= state.interior & (dev > s.above_k)
    note = "Colder and hotter than its ring." if hot else "Colder than its ring."
    dev = np.where(scene.region, dev, np.nan)
    return Outcome(out & state.kept, dev, "K", -s.below_k, note)


def margin(scene: Scene, state: State, s: Margin) -> Outcome:
    """Everything within ``guard_mm`` of foil the tests removed or of the interior's edge."""
    disc = scene.disc(s.guard_mm)
    edge = ndi.binary_dilation(~state.interior, structure=disc)
    near = ndi.binary_dilation(state.removed_by_tests, structure=disc) | edge
    return Outcome(state.kept & near)


def drop_small_pieces(scene: Scene, state: State, s: DropSmallPieces) -> Outcome:
    """Pieces of the kept region under ``min_area_mm2``."""
    labels, n = ndi.label(state.kept)
    if not n:
        return Outcome(np.zeros_like(state.kept))
    area = ndi.sum(state.kept, labels, range(1, n + 1)) * scene.px_mm**2
    small = np.isin(labels, 1 + np.flatnonzero(np.asarray(area) < s.min_area_mm2))
    return Outcome(state.kept & small)


@dataclass(frozen=True)
class StepKind:
    """A built-in step.

    Attributes:
        name: Its name in filter files.
        label: Its name on screen.
        settings: Its settings dataclass.
        run: The step.
        test: It is a test (its removals count for the margin and the ring
            reference), not a finishing step.
        summary: One line for the IR workspace.
    """

    name: str
    label: str
    settings: type
    run: Callable[[Scene, State, Any], Outcome]
    test: bool
    summary: str


STEPS: dict[str, StepKind] = {
    k.name: k
    for k in (
        StepKind(
            "edge_trim", "Edge trim", EdgeTrim, edge_trim, False, "Cut the region's outer edge."
        ),
        StepKind(
            "heater_off_loss",
            "Heater-off loss",
            HeaterOffLoss,
            heater_off_loss,
            True,
            "Foil that lost heat of its own when the heater moved away.",
        ),
        StepKind(
            "sudden_fall",
            "Sudden fall",
            SuddenFall,
            sudden_fall,
            True,
            "Foil that fell fast with the heater on.",
        ),
        StepKind(
            "ring_deviation",
            "Ring comparison",
            RingDeviation,
            ring_deviation,
            True,
            "Foil colder (or hotter) than the foil at the same radius.",
        ),
        StepKind(
            "margin",
            "Margin",
            Margin,
            margin,
            False,
            "A margin around removed foil and inside the edge.",
        ),
        StepKind(
            "drop_small_pieces",
            "Small pieces",
            DropSmallPieces,
            drop_small_pieces,
            False,
            "Drop pieces of the region too small to trust.",
        ),
    )
}
"""The built-in steps by name."""


def settings_fields(kind: StepKind) -> list[tuple[str, Any, dict[str, Any]]]:
    """``(name, default, description)`` of each setting of a step."""
    return [(f.name, f.default, dict(f.metadata)) for f in fields(kind.settings)]


__all__ = [
    "STEPS",
    "DropSmallPieces",
    "EdgeTrim",
    "HeaterOffLoss",
    "Margin",
    "Outcome",
    "RingDeviation",
    "Scene",
    "State",
    "StepKind",
    "SuddenFall",
    "ring_reference",
    "settings_fields",
]
