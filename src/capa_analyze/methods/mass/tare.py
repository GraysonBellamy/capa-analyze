"""Tare, reference shift and the heater-step force on the balance.

**Tare** is the balance level before exposure: the mean over the method's
``baseline`` window (purge on, heater off) when it holds more than 100
samples. Otherwise it is the mean over the 3 s ending 0.5 s before contact,
which reads 15 to 47 mg high in bundle runs because the heater is sliding over
the chamber then; the caller reports that fallback.

**Reference shift**: the whole record moves so the tare level equals the
specimen's dry mass. Mass loss is the trusted quantity; the absolute balance
level of the rig is not.

**Heater steps**: the balance jumps when the heater slides on and off. That is
force, not mass. It is measured (5 to 15 s after contact minus the tare; 5 to
30 s after removal minus the last 10 s under the heater, ending 0.5 s before
removal) and reported, never removed from the record.

These are the production rules of ``capa_bundle.load_mass`` in the research
repo, with the same inclusive bounds and sample-count limits. Times are run
seconds; masses grams.

The 5 to 15 s mean counts the mass lost by then as a fall in the step. A
specimen that loses mass from the first second shows it: on USG gypsum at
35 kW/m² the balance jumps about +0.15 g at contact, but by 5 to 15 s about
0.2 g has gone, and the step reads −0.04 g. The ``extrapolated`` rule fits a
line to the readings 0.5 to 5 s after contact (after the jolt of landing) and
takes its value at contact, so a steady loss in those seconds does not count.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

TARE_MIN_SAMPLES = 100
"""The baseline window must hold more than this many samples."""

STEP_MIN_SAMPLES = 50
"""A heater-step mean needs more than this many samples."""

STEP_ON_RULES = ("mean_5_15_s", "extrapolated")
"""How the heater-on step is measured."""

EXTRAPOLATED_FROM_S = (0.5, 5.0)
"""Seconds after contact the ``extrapolated`` rule fits its line to."""


@dataclass(frozen=True, slots=True)
class TareSettings:
    """Tare rules. Defaults are the production values.

    Attributes:
        min_samples: The window must hold more samples than this.
        fallback_window_s: Length of the pre-contact fallback window, s.
        fallback_gap_s: Gap between the fallback window's end and contact, s.
    """

    min_samples: int = TARE_MIN_SAMPLES
    fallback_window_s: float = 3.0
    fallback_gap_s: float = 0.5


@dataclass(frozen=True, slots=True)
class Tare:
    """The tare and where it came from.

    Attributes:
        value_g: The tare level, g.
        source: ``"window:<name>"``, ``"pre_contact"`` or ``"manual"``.
        samples: Number of samples averaged (0 for manual).
        pre_contact_g: The pre-contact mean, kept for comparison, or None.
    """

    value_g: float
    source: str
    samples: int
    pre_contact_g: float | None


@dataclass(frozen=True, slots=True)
class HeaterSteps:
    """Apparent balance steps when the heater slides on and off (force, not mass).

    Attributes:
        on_g: The level just after contact minus the tare, or None: the mean 5 to
            15 s after contact, or with the ``extrapolated`` rule the line through
            0.5 to 5 s after contact, at contact.
        off_g: Mean 5 to 30 s after removal minus the mean of the last 10 s
            under the heater, or None.
        under_heater_g: Mean of the last 10 s under the heater, or None.
        after_heater_g: Mean 5 to 30 s after removal, or None.
    """

    on_g: float | None
    off_g: float | None
    under_heater_g: float | None
    after_heater_g: float | None


def window_mean(
    t_s: NDArray[np.float64], grams: NDArray[np.float64], lo: float, hi: float, more_than: int
) -> tuple[float | None, int]:
    """Mean of the samples with ``lo <= t <= hi``, when there are more than ``more_than``.

    Returns:
        ``(mean, count)``; the mean is None when there are too few samples.
    """
    inside = (t_s >= lo) & (t_s <= hi)
    count = int(inside.sum())
    if count <= more_than:
        return None, count
    return float(grams[inside].mean()), count


def line_at(
    t_s: NDArray[np.float64],
    grams: NDArray[np.float64],
    lo: float,
    hi: float,
    at_s: float,
    more_than: int,
) -> float | None:
    """Value at ``at_s`` of the least-squares line through the samples with
    ``lo <= t <= hi``, when there are more than ``more_than``; else None."""
    inside = (t_s >= lo) & (t_s <= hi)
    if int(inside.sum()) <= more_than:
        return None
    t = t_s[inside] - at_s
    _, intercept = np.polyfit(t, grams[inside], 1)
    return float(intercept)


def tare(
    t_s: NDArray[np.float64],
    grams: NDArray[np.float64],
    contact_on_s: float,
    window: tuple[float, float] | None,
    settings: TareSettings,
    window_name: str = "baseline",
) -> Tare | None:
    """The tare level of a despiked balance record.

    Args:
        t_s: Sample times, run seconds.
        grams: Despiked balance readings, g.
        contact_on_s: Heater-on time, run seconds.
        window: The method window to average (start, end, run seconds), or None
            when the run has none.
        settings: Sample limits and the fallback window.
        window_name: Name of the method window, for the source label.

    Returns:
        The tare, or None when neither the window nor the fallback has samples.
    """
    gap_end = contact_on_s - settings.fallback_gap_s
    pre, _ = window_mean(t_s, grams, gap_end - settings.fallback_window_s, gap_end, 0)
    if window is not None and np.all(np.isfinite(window)):
        value, count = window_mean(t_s, grams, window[0], window[1], settings.min_samples)
        if value is not None:
            return Tare(value, f"window:{window_name}", count, pre)
    if pre is None:
        return None
    _, count = window_mean(t_s, grams, gap_end - settings.fallback_window_s, gap_end, 0)
    return Tare(pre, "pre_contact", count, pre)


def heater_steps(
    t_s: NDArray[np.float64],
    grams: NDArray[np.float64],
    on_s: float,
    off_s: float,
    tare_g: float | None,
    on_rule: str = "mean_5_15_s",
) -> HeaterSteps:
    """Measure the apparent balance steps when the heater slides on and off.

    Args:
        t_s: Sample times, run seconds.
        grams: Despiked balance readings, g.
        on_s: Heater-on time, run seconds.
        off_s: Heater-off time, run seconds.
        tare_g: The tare, g, or None.
        on_rule: ``mean_5_15_s`` or ``extrapolated`` (see the module).

    Raises:
        ValueError: ``on_rule`` is not one of :data:`STEP_ON_RULES`.
    """
    if on_rule == "mean_5_15_s":
        on_mean, _ = window_mean(t_s, grams, on_s + 5, on_s + 15, STEP_MIN_SAMPLES)
    elif on_rule == "extrapolated":
        lo, hi = EXTRAPOLATED_FROM_S
        on_mean = line_at(t_s, grams, on_s + lo, on_s + hi, on_s, STEP_MIN_SAMPLES)
    else:
        raise ValueError(f"unknown heater-on step rule {on_rule!r}; one of {STEP_ON_RULES}")
    under, _ = window_mean(t_s, grams, off_s - 10, off_s - 0.5, STEP_MIN_SAMPLES)
    after, _ = window_mean(t_s, grams, off_s + 5, off_s + 30, STEP_MIN_SAMPLES)
    step_on = None if on_mean is None or tare_g is None else on_mean - tare_g
    step_off = None if under is None or after is None else after - under
    return HeaterSteps(step_on, step_off, under, after)


def reference_shift(
    grams: NDArray[np.float64], tare_g: float, dry_mass_g: float
) -> NDArray[np.float64]:
    """Shift a record so that its tare level equals the dry mass, g."""
    offset = tare_g - dry_mass_g
    return np.asarray(grams, dtype=np.float64) - offset
