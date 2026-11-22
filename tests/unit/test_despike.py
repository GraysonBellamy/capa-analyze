from __future__ import annotations

import numpy as np
import polars as pl

from capa_analyze.methods.mass.despike import spike_mask


def _production(values: np.ndarray) -> np.ndarray:
    """capa_bundle.mass_raw in the research repo, written out."""
    med = pl.Series(values).rolling_median(51, center=True, min_samples=1).to_numpy()
    return np.asarray(~(np.abs(values - med) <= 5.0))


def test_isolated_glitches_are_found_and_steps_are_not() -> None:
    t = np.arange(3000) / 50.0
    mass = 124.4 - 8.0 * np.clip((t - 10.0) / 40.0, 0, 1)
    mass[t > 5.0] += 0.2  # heater step: force, not a spike
    spikes = [400, 1201, 2999]
    mass[spikes] += 344.0
    found = spike_mask(mass)
    assert np.flatnonzero(found).tolist() == spikes


def test_same_samples_as_production() -> None:
    rng = np.random.default_rng(3)
    mass = 120.0 + rng.normal(0, 0.1, 20_000)
    mass[rng.choice(20_000, 25, replace=False)] += 344.0
    mass[100:103] += 344.0  # a short run of glitches
    assert np.array_equal(spike_mask(mass), _production(mass))


def test_edges_and_nan() -> None:
    assert spike_mask(np.zeros(0)).shape == (0,)
    values = np.array([1.0, np.nan, 1.0, 400.0, 1.0, 1.0])
    assert spike_mask(values).tolist() == [False, False, False, True, False, False]
