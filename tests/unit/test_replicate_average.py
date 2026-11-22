"""Replicate averaging: production's rules on small arrays."""

from __future__ import annotations

import math

import numpy as np
import pytest

from capa_analyze.methods.replicate.average import mean_se, stack, temperature

NAN = np.nan


def test_stack_truncates_or_pads() -> None:
    runs = [np.arange(5.0), np.arange(3.0), np.arange(4.0)]
    assert stack(runs).shape == (3, 3)
    padded = stack(runs, "available")
    assert padded.shape == (3, 5)
    assert np.isnan(padded[1, 3:]).all()
    assert np.isnan(padded[2, 4])
    with pytest.raises(ValueError, match="no runs"):
        stack([])
    with pytest.raises(ValueError, match="length policy"):
        stack(runs, "longest")  # type: ignore[arg-type]


def test_mean_and_standard_error() -> None:
    values = np.array([[1.0, 5.0, NAN, NAN], [2.0, NAN, 7.0, NAN], [3.0, NAN, 9.0, NAN]])
    got = mean_se(values)
    assert got.mean[0] == 2.0
    assert got.sem[0] == pytest.approx(1.0 / math.sqrt(3.0))
    assert got.mean[1] == 5.0 and math.isnan(got.sem[1])  # one run: no spread
    assert got.mean[2] == 8.0
    assert got.sem[2] == pytest.approx(np.std([7.0, 9.0], ddof=1) / math.sqrt(2.0))
    assert math.isnan(got.mean[3]) and math.isnan(got.sem[3])
    assert got.n.tolist() == [3, 1, 2, 0]


def test_temperature_rules() -> None:
    values = np.array([[300.0, 400.0, NAN], [302.0, NAN, NAN]])
    sigma = np.array([[1.0, 2.0, 5.0], [3.0, NAN, NAN]])
    shared = np.array([[0.5, 1.0, NAN], [0.7, NAN, NAN]])
    got = temperature(values, sigma, shared)
    assert got.mean.tolist()[:2] == [301.0, 400.0]
    assert got.sem[0] == pytest.approx(1.0)
    assert math.isnan(got.sem[1])  # one run: the SEM is NaN ...
    assert got.combined[1] == 2.0  # ... and counts as zero in the combined figure
    assert got.combined[0] == pytest.approx(math.sqrt(1.0 + 2.0**2))
    assert math.isnan(got.combined[2])  # no temperature: no combined figure
    assert got.sigma_mean[2] == 5.0  # the σ column follows its own values
    assert got.sigma_shared_mean is not None
    assert got.sigma_shared_mean[0] == pytest.approx(0.6)
    assert got.n.tolist() == [2, 1, 0]


def test_summation_order_is_the_callers() -> None:
    """``nanmean`` sums in row order: the same arrays in the same order give the same bits."""
    rng = np.random.default_rng(3)
    values = rng.normal(17.0, 0.1, size=(5, 1000))
    a = mean_se(values).mean
    b = np.nanmean(np.vstack(list(values)), axis=0)
    assert np.array_equal(a, b)
