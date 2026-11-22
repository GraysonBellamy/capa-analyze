"""Synthetic bundles for mass work: wall temperatures, dead switch, profile, known curves."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from capa_analyze.bundle import Run
from capa_analyze.testing import (
    CONTACT_S,
    HEATER_STEP_G,
    MASS_LOSS_G,
    MASS_START_G,
    MASS_TAU_S,
    SPECIMEN_DRY_MASS_G,
    balance_g,
    loss_rate_g_per_s,
    make_bundle,
    outer_wall_c,
    specimen_loss_g,
)


def test_wall_and_heater_channels(tmp_path: Path) -> None:
    run = Run.open(make_bundle(tmp_path))
    outer = run.role("outer_wall")
    inner = run.role("inner_wall")
    heater = run.role("heater")
    contact = run.role("contact")
    assert outer.unit == inner.unit == heater.unit == "degC"
    assert np.array_equal(outer.t_ns, contact.t_ns)
    assert np.allclose(outer.values, outer_wall_c(outer.t_ns / 1e9))
    on, off = CONTACT_S
    t = outer.t_ns / 1e9
    rate = np.gradient(outer.values, t)
    # Sharp rise at contact and sharp fall at removal, as on the rig (about +-7 K/s).
    assert rate[(t > on) & (t < on + 1)].max() > 4.0
    assert rate[(t > off) & (t < off + 1)].min() < -4.0
    assert abs(rate[(t > on + 25) & (t < off - 1)]).max() < 1.0


def test_dead_contact_switch_never_closes(tmp_path: Path) -> None:
    run = Run.open(make_bundle(tmp_path, dead_contact_switch=True))
    contact = run.role("contact")
    assert float(contact.values.max()) == 0.0
    outer = run.role("outer_wall")
    assert outer.values.max() > 80.0  # the wall still shows the heater


def test_mass_curve_has_known_loss_rate(tmp_path: Path) -> None:
    run = Run.open(make_bundle(tmp_path))
    mass = run.role("mass")
    t = mass.t_ns / 1e9
    assert np.allclose(mass.values, balance_g(t))
    on, off = CONTACT_S
    assert np.all(mass.values[t < on] == MASS_START_G)
    inside = (t > on + 1) & (t < off - 1)
    numeric = np.gradient(specimen_loss_g(t), t)
    assert np.allclose(numeric[inside], loss_rate_g_per_s(t)[inside], rtol=1e-3)
    assert loss_rate_g_per_s(np.array([on + 1e-9]))[0] == pytest.approx(MASS_LOSS_G / MASS_TAU_S)
    during = balance_g(np.array([on + 1e-9]))[0]
    assert during == pytest.approx(MASS_START_G + HEATER_STEP_G, abs=1e-6)
    after = balance_g(np.array([off + 5]))[0]
    assert after == pytest.approx(MASS_START_G - specimen_loss_g(np.array([off]))[0])


def test_noise_is_seeded(tmp_path: Path) -> None:
    a = Run.open(make_bundle(tmp_path / "a", mass_noise_g=0.05)).role("mass").values
    b = Run.open(make_bundle(tmp_path / "b", mass_noise_g=0.05)).role("mass").values
    assert np.array_equal(a, b)
    assert 0.03 < float(np.std(a[:200] - MASS_START_G)) < 0.08


def test_profile_and_nominal_diameter(tmp_path: Path) -> None:
    run = Run.open(make_bundle(tmp_path))
    profile = run.specimen_profile
    assert profile is not None
    assert profile.diameter_mm == 69.04
    assert profile.initial_mass_g == SPECIMEN_DRY_MASS_G
    assert run.manifest.sample is not None
    assert run.manifest.sample.extra["nominal_diameter_mm"] == 70.0
    assert run.health().seal.extra == ()  # the profile is sealed like every recorded file


def test_without_profile_or_baseline(tmp_path: Path) -> None:
    run = Run.open(make_bundle(tmp_path, profile_diameter_mm=None, omit_windows=("baseline",)))
    assert run.specimen_profile is None
    assert "baseline" not in run.windows
    assert "active" in run.windows


def test_without_wall_channels(tmp_path: Path) -> None:
    run = Run.open(make_bundle(tmp_path, wall_channels=False))
    with pytest.raises(KeyError, match="outer_wall"):
        run.role("outer_wall")
