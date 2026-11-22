"""Average replicate runs on their shared 1 s grid, as production does.

Production's ``average.py`` (research repo, ``scripts/capa_ir_uncertainty/``)
reads each run's 1 s file, stacks the columns in run order and reduces them
with NumPy's NaN-aware functions. The functions here are the same
expressions in the same order, so given the same arrays they give the same
bits:

- Runs are aligned by row: every run's grid starts at exposure time 0 with
  the same step, so row ``i`` is the same time in every run. The caller passes
  the runs in run-id order (production's file-name order), which is the order
  ``nanmean`` sums them in.
- **Length.** ``truncate`` (production) keeps the rows every run has;
  ``available`` keeps every row any run has, the shorter runs padded with NaN,
  and the ``n`` columns say how many runs each row averages.
- **Mass and mass loss rate.** Mean over the runs with a value; standard
  error of the mean ``nanstd(ddof=1) / sqrt(n)`` with ``n`` the runs with a
  value, at least 1 (NaN where fewer than two runs have one).
- **Back-face temperature.** The same mean and standard error, NaN where
  fewer than two runs have a value; the mean of the runs' per-second
  uncertainty ``σ_T`` (it does not average down: most of it is the shared
  calibration); and the combined figure ``sqrt(SEM² + mean σ_T²)`` with each
  missing term taken as zero, NaN where the mean temperature is NaN.

Units are those of the inputs (g, kg/m²/s, K). No file access.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

Length = Literal["truncate", "available"]
LENGTHS: tuple[str, ...] = ("truncate", "available")

Array = NDArray[np.float64]


def stack(series: Sequence[NDArray[np.floating]], length: Length = "truncate") -> Array:
    """Stack per-run columns into ``(runs, rows)`` float64.

    Args:
        series: One 1-D array per run, in run order.
        length: ``truncate`` to the shortest run, or ``available`` (pad with NaN to
            the longest).

    Raises:
        ValueError: No runs, or an unknown length policy.
    """
    if not series:
        raise ValueError("no runs to average")
    if length == "truncate":
        rows = min(len(s) for s in series)
        return np.vstack([np.asarray(s)[:rows].astype(float) for s in series])
    if length == "available":
        rows = max(len(s) for s in series)
        out = np.full((len(series), rows), np.nan)
        for i, s in enumerate(series):
            out[i, : len(s)] = np.asarray(s, dtype=float)
        return out
    raise ValueError(f"unknown length policy {length!r}; use one of {', '.join(LENGTHS)}")


@contextmanager
def _quiet() -> Iterator[None]:
    """Silence NumPy's empty-slice and degrees-of-freedom warnings (NaN is the answer)."""
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


@dataclass(frozen=True)
class MeanSe:
    """Mean, standard error of the mean and replicate count of one quantity.

    Attributes:
        mean: Mean over the runs with a value at each row.
        sem: ``nanstd(ddof=1) / sqrt(max(n, 1))``; NaN where ``n < 2``.
        n: Runs with a value at each row.
    """

    mean: Array
    sem: Array
    n: NDArray[np.int64]


def mean_se(values: Array) -> MeanSe:
    """Production's mean and standard error over the runs (rows of ``values``)."""
    with _quiet():
        mean = np.nanmean(values, axis=0)
        n = (~np.isnan(values)).sum(axis=0)
        sem = np.nanstd(values, axis=0, ddof=1) / np.sqrt(np.maximum(n, 1))
    return MeanSe(mean, sem, n.astype(np.int64))


@dataclass(frozen=True)
class TemperatureAverage:
    """The averaged back-face temperature and its uncertainty, K.

    Attributes:
        mean: Mean temperature.
        sem: Between-run standard error of the mean; NaN where fewer than 2 runs.
        n: Runs with a temperature at each row.
        sigma_mean: Mean of the runs' total per-second σ_T.
        sigma_shared_mean: Mean of the runs' shared σ component, or None when not given.
        combined: ``sqrt(nan_to_num(sem)² + nan_to_num(sigma_mean)²)``; NaN where
            ``mean`` is NaN.
    """

    mean: Array
    sem: Array
    n: NDArray[np.int64]
    sigma_mean: Array
    sigma_shared_mean: Array | None
    combined: Array


def temperature(
    values: Array, sigma: Array, sigma_shared: Array | None = None
) -> TemperatureAverage:
    """Production's temperature average with its combined uncertainty.

    Args:
        values: ``(runs, rows)`` back-face temperature, K.
        sigma: ``(runs, rows)`` per-second total σ_T of each run, K.
        sigma_shared: ``(runs, rows)`` shared σ component of each run, K, or None.
    """
    with _quiet():
        n = (~np.isnan(values)).sum(axis=0)
        mean = np.nanmean(values, axis=0)
        sem = np.nanstd(values, axis=0, ddof=1) / np.sqrt(np.maximum(n, 1))
        sem[n < 2] = np.nan
        sigma_mean = np.nanmean(sigma, axis=0)
        combined = np.sqrt(np.nan_to_num(sem) ** 2 + np.nan_to_num(sigma_mean) ** 2)
        combined[np.isnan(mean)] = np.nan
        shared = None if sigma_shared is None else np.nanmean(sigma_shared, axis=0)
    return TemperatureAverage(mean, sem, n.astype(np.int64), sigma_mean, shared, combined)
