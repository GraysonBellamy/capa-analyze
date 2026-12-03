"""The exposure window: when the heater was over the specimen.

Three sources, tried in the order the recipe gives:

- **Contact switch** (production): the longest run of samples above the
  threshold (0.01 V). The window is its first sample + 0.2 s to its last
  sample − 1.0 s.
- **Wall temperature**: the outer wall heats sharply when the heater slides on
  and cools sharply when it is removed. The first rise faster than +4 K/s held
  for 1 s, and the first fall faster than −4 K/s held for 1 s after it, stand
  in for the switch, with the same buffers. This is the dead-switch fallback.
- **Manual**: a window someone set, with a reason (handled by the caller).

Cross-checks, never sources: the heater removal seen in the outer-wall
temperature (production trims the window end to it when it comes before the
switch opens, which catches a switch stuck closed), the heater arrival seen
there (the first sustained rise within 30 s of the switch closing; a switch
that closes before the heater is in place starts the window early, and the
caller reports it), and the method's
``move_on``/``active``/``move_off`` steps, which the operator acknowledges late
(RO-70: contact at 178.9 s, ``active`` entered at 181.5 s).

Times are integer microseconds on any fixed origin. Production worked on
microsecond wall-clock stamps since the Unix epoch; passing the same stamps
reproduces its floating-point arithmetic exactly. Temperatures may be in K or
degC: only their rate of change is used, in K/s.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

US_PER_S = 1_000_000
ARRIVAL_SEARCH_S = 30.0
"""How far either side of the switch closing the wall's heater arrival is looked for, s."""


@dataclass(frozen=True, slots=True)
class ExposureSettings:
    """How the window is found. Defaults are the production values.

    Attributes:
        contact_threshold_v: Contact-switch level for "closed", V.
        start_buffer_s: Added to the heater-on time, s.
        end_buffer_s: Taken from the heater-off time, s.
        removal_rate_k_per_s: Wall cooling rate that marks heater removal (negative), K/s.
        rise_rate_k_per_s: Wall heating rate that marks heater contact, K/s.
        sustain_s: How long a rate must hold, s.
        smooth_samples: Running-mean width applied to the wall temperature first, samples.
    """

    contact_threshold_v: float = 0.01
    start_buffer_s: float = 0.2
    end_buffer_s: float = 1.0
    removal_rate_k_per_s: float = -4.0
    rise_rate_k_per_s: float = 4.0
    sustain_s: float = 1.0
    smooth_samples: int = 10


@dataclass(frozen=True, slots=True)
class ExposureWindow:
    """A found exposure window. Times in microseconds on the caller's origin.

    Mass samples strictly between ``start_us`` and ``end_us`` belong to the
    exposure.

    Attributes:
        source: ``"contact_switch"``, ``"wall_temperature"`` or ``"manual"``.
        start_us: Window start (heater on + start buffer).
        end_us: Window end (heater off − end buffer).
        on_us: Heater-on time the source gave.
        off_us: Heater-off time the source gave (after any trim to the removal).
        switch_off_us: Last closed contact-switch sample, when the switch was the source.
        removal_us: Heater removal seen in the outer wall, or None.
        trimmed_to_removal: The end was moved to the wall removal because it came
            before the switch opened.
        arrival_us: Heater arrival seen in the outer wall near the switch closing,
            or None (no wall channel, or the wall warmed too slowly to show one).
    """

    source: str
    start_us: int
    end_us: int
    on_us: int
    off_us: int
    switch_off_us: int | None = None
    removal_us: int | None = None
    trimmed_to_removal: bool = False
    arrival_us: int | None = None


def _us(seconds: float) -> int:
    return round(seconds * US_PER_S)


def longest_closure(volts: NDArray[np.float64], threshold: float) -> tuple[int, int] | None:
    """Index of the first and last sample of the longest run above ``threshold``.

    Ties go to the earliest run. Returns None when no sample is above it.
    """
    above = np.asarray(volts > threshold, dtype=np.int8)
    edges = np.diff(np.concatenate(([0], above, [0])))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    if starts.size == 0:
        return None
    best = int(np.argmax(stops - starts))
    return int(starts[best]), int(stops[best] - 1)


def wall_rate(
    t_us: NDArray[np.int64], temperature: NDArray[np.float64], smooth_samples: int
) -> NDArray[np.float64]:
    """Rate of change of a wall temperature after a running mean, K/s.

    The running mean covers ``smooth_samples`` samples (5 before and 4 after
    for 10) and repeats the end values outward, so a flat record has a zero
    rate at its ends.

    Args:
        t_us: Sample times, microseconds, increasing.
        temperature: Temperatures, K or degC.
        smooth_samples: Running-mean width, samples.

    Returns:
        The rate at each sample, K/s. Empty input gives an empty result.
    """
    values = np.asarray(temperature, dtype=np.float64)
    if values.size < 2:
        return np.zeros(values.size)
    k = max(int(smooth_samples), 1)
    left = k // 2
    padded = np.pad(values, (left, k - 1 - left), mode="edge")
    smooth = np.convolve(padded, np.ones(k) / k, mode="valid")
    t_s = np.asarray(t_us, dtype=np.int64).astype(np.float64) / US_PER_S
    return np.asarray(np.gradient(smooth, t_s), dtype=np.float64)


def min_samples(t_us: NDArray[np.int64], sustain_s: float) -> int:
    """Samples a rate must hold for to last ``sustain_s`` at the record's median spacing."""
    if t_us.size < 2:
        return 1
    step_s = (
        float(np.median(np.diff(np.asarray(t_us, dtype=np.int64).astype(np.float64)))) / US_PER_S
    )
    return max(1, round(sustain_s / step_s))


def first_sustained(mask: NDArray[np.bool_], length: int) -> int | None:
    """Index where the first run of at least ``length`` True values starts, or None."""
    edges = np.diff(np.concatenate(([0], np.asarray(mask, dtype=np.int8), [0])))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    for a, b in zip(starts, stops, strict=True):
        if b - a >= length:
            return int(a)
    return None


def heater_removal(
    t_us: NDArray[np.int64],
    rate: NDArray[np.float64],
    after_us: int,
    settings: ExposureSettings,
) -> int | None:
    """Time of the first sustained wall cooling after ``after_us``, or None."""
    t_s = np.asarray(t_us, dtype=np.int64).astype(np.float64) / US_PER_S
    after_s = float(after_us) / US_PER_S
    mask = (t_s > after_s) & (rate < settings.removal_rate_k_per_s)
    index = first_sustained(mask, min_samples(t_us, settings.sustain_s))
    return None if index is None else int(t_us[index])


def heater_arrival(
    t_us: NDArray[np.int64],
    rate: NDArray[np.float64],
    near_us: int,
    settings: ExposureSettings,
) -> int | None:
    """Time of the first sustained wall heating within :data:`ARRIVAL_SEARCH_S` of
    ``near_us``, or None.

    The rise is the one :func:`from_wall` takes as heater on: faster than
    ``rise_rate_k_per_s`` for ``sustain_s``. On bundles whose switch was right
    it falls 1.0 s before to 0.7 s after the switch closing. A low heater
    setting can warm the wall too slowly to show one.
    """
    t = np.asarray(t_us, dtype=np.int64)
    span = _us(ARRIVAL_SEARCH_S)
    mask = (t > near_us - span) & (t < near_us + span) & (rate > settings.rise_rate_k_per_s)
    index = first_sustained(mask, min_samples(t_us, settings.sustain_s))
    return None if index is None else int(t_us[index])


def from_contact(
    t_us: NDArray[np.int64],
    volts: NDArray[np.float64],
    settings: ExposureSettings,
    *,
    wall_t_us: NDArray[np.int64] | None = None,
    wall_temperature: NDArray[np.float64] | None = None,
) -> ExposureWindow | None:
    """The window from the contact switch, cross-checked against the outer wall.

    Args:
        t_us: Contact-switch sample times, microseconds.
        volts: Contact-switch readings, V.
        settings: Thresholds and buffers.
        wall_t_us: Outer-wall sample times, or None when the run has no wall channel.
        wall_temperature: Outer-wall temperatures (K or degC), or None.

    Returns:
        The window, or None when the switch never closed.
    """
    closure = longest_closure(volts, settings.contact_threshold_v)
    if closure is None:
        return None
    on_us, switch_off_us = int(t_us[closure[0]]), int(t_us[closure[1]])
    off_us = switch_off_us
    removal_us = arrival_us = None
    if wall_t_us is not None and wall_temperature is not None and wall_t_us.size > 1:
        rate = wall_rate(wall_t_us, wall_temperature, settings.smooth_samples)
        removal_us = heater_removal(wall_t_us, rate, on_us, settings)
        arrival_us = heater_arrival(wall_t_us, rate, on_us, settings)
    trimmed = removal_us is not None and removal_us < switch_off_us
    if trimmed:
        assert removal_us is not None
        off_us = removal_us
    return ExposureWindow(
        source="contact_switch",
        start_us=on_us + _us(settings.start_buffer_s),
        end_us=off_us - _us(settings.end_buffer_s),
        on_us=on_us,
        off_us=off_us,
        switch_off_us=switch_off_us,
        removal_us=removal_us,
        trimmed_to_removal=trimmed,
        arrival_us=arrival_us,
    )


def from_wall(
    t_us: NDArray[np.int64],
    temperature: NDArray[np.float64],
    settings: ExposureSettings,
) -> ExposureWindow | None:
    """The window from the outer-wall temperature alone (the switch did not close).

    Heater on is the first rise faster than ``rise_rate_k_per_s`` held for
    ``sustain_s``; heater off is the first fall faster than
    ``removal_rate_k_per_s`` held as long, after it.

    Returns:
        The window, or None when no such rise and fall exist.
    """
    if t_us.size < 2 * max(settings.smooth_samples, 1):
        return None
    rate = wall_rate(t_us, temperature, settings.smooth_samples)
    length = min_samples(t_us, settings.sustain_s)
    rise = first_sustained(rate > settings.rise_rate_k_per_s, length)
    if rise is None:
        return None
    on_us = int(t_us[rise])
    off_us = heater_removal(t_us, rate, on_us, settings)
    if off_us is None:
        return None
    return ExposureWindow(
        source="wall_temperature",
        start_us=on_us + _us(settings.start_buffer_s),
        end_us=off_us - _us(settings.end_buffer_s),
        on_us=on_us,
        off_us=off_us,
        removal_us=off_us,
    )


def manual(start_us: int, end_us: int) -> ExposureWindow:
    """A window someone set by hand. Its ends are the heater on and off times as given.

    Raises:
        ValueError: The end is not after the start.
    """
    if end_us <= start_us:
        raise ValueError("the end of the exposure window must come after its start")
    return ExposureWindow(
        source="manual", start_us=start_us, end_us=end_us, on_us=start_us, off_us=end_us
    )


def first_inside(t_us: NDArray[np.int64], window: ExposureWindow) -> int | None:
    """Index of the first sample strictly inside the window, or None."""
    index = int(np.searchsorted(t_us, window.start_us, side="right"))
    if index >= t_us.size or t_us[index] >= window.end_us:
        return None
    return index
