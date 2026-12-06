"""Fitting the image model's geometry to made-up images, at reduced cost.

The truth is drawn at four subpixels and fitted at two, in four sectors, with
the out-of-round terms held, from 0.25 px inside the opening and 0.4 px off its
centre. The full-size recovery set runs locally (``tests/recovery``).
"""

from __future__ import annotations

import dataclasses
from concurrent.futures import ThreadPoolExecutor
from functools import cache

import numpy as np
import pytest

from capa_analyze.core.errors import JobCancelledError
from capa_analyze.methods.cavity.fit import FitResult, GeometryFit, default_mask
from capa_analyze.methods.cavity.image_model import Array, Geometry, Term, render
from capa_analyze.methods.cavity.series import projector, sector_medians

from .cavity_scene import LEVELS_C, WINDOW, celsius, counts, true_geometry

SECTORS4 = [0.0, 90.0, 180.0, 270.0, 360.0]
WALLS = {"flat": (360.0, 378.0), "steep": (470.0, 290.0)}
TOP_BOTTOM: dict[str, tuple[Term, ...]] = {"bore": ("a", "b"), "face": ("a", "b")}
ONE_LEVEL: dict[str, tuple[Term, ...]] = {"bore": ("c",), "face": ("a", "b")}


@cache
def scene(wall: str) -> Array:
    levels: dict[tuple[str, Term], float] = {k: counts(v) for k, v in LEVELS_C.items()}
    levels[("bore", "a")], levels[("bore", "b")] = (counts(t) for t in WALLS[wall])
    img = render(true_geometry(), WINDOW, levels, ss=4)
    return img + np.random.default_rng(7).normal(0.0, 10.0, img.shape)


def start() -> Geometry:
    t = true_geometry()
    return dataclasses.replace(t, r0=t.r0 - 0.25, c_face=(t.c_face[0] + 0.3, t.c_face[1] - 0.25))


def make_fit(wall: str, terms: dict[str, tuple[Term, ...]]) -> GeometryFit:
    t = true_geometry()
    mask = default_mask(WINDOW, t.c_face, t.r0, t.setup)
    return GeometryFit(
        scene(wall), WINDOW, start(), terms, mask, sectors=SECTORS4, fit_shape=False, ss=2
    )


@cache
def fitted(wall: str, one_level: bool) -> FitResult:
    with ThreadPoolExecutor(4) as ex:
        return make_fit(wall, ONE_LEVEL if one_level else TOP_BOTTOM).run(executor=ex)


def median_c(res: FitResult, key: tuple[str, Term]) -> float:
    return celsius(np.median(res.values()[key]))


def test_a_flat_wall_and_the_opening_come_back() -> None:
    res = fitted("flat", one_level=False)
    t = true_geometry()
    assert res.geometry.r0 == pytest.approx(t.r0, abs=0.05)
    assert res.geometry.c_face == pytest.approx(t.c_face, abs=0.05)
    wall = 0.5 * (median_c(res, ("bore", "a")) + median_c(res, ("bore", "b")))
    assert wall == pytest.approx(0.5 * sum(WALLS["flat"]), abs=3.0)
    for key in (("ringunder", "a"), ("ringunder", "b"), ("holderbore", "a"), ("holderbore", "b")):
        assert median_c(res, key) == pytest.approx(LEVELS_C[key], abs=2.0), key


def test_a_steep_wall_reads_inside_and_worse_as_one_level() -> None:
    two = fitted("steep", one_level=False)
    one = fitted("steep", one_level=True)
    assert two.geometry.r0 - one.geometry.r0 >= 0.5
    assert one.rms >= 2.0 * two.rms


def test_the_residual_is_lowest_at_the_fitted_opening() -> None:
    res = fitted("flat", one_level=False)
    fit = make_fit("flat", TOP_BOTTOM)
    _, rms, r_min = fit.scan_r0(res.geometry, half=0.1, step=0.05)
    assert r_min == pytest.approx(res.geometry.r0, abs=0.02)
    assert rms.min() == pytest.approx(res.rms, rel=0.01)


def test_the_series_projector_gives_the_fit_s_levels() -> None:
    res = fitted("flat", one_level=False)
    proj = projector(
        res.geometry, WINDOW, make_fit("flat", TOP_BOTTOM).mask, TOP_BOTTOM, sectors=SECTORS4, ss=2
    )
    levels = proj.solve(scene("flat"))
    kept = res.coef[res.keep]
    assert np.allclose(levels, kept, rtol=1e-6, atol=1e-6 * np.abs(kept).max())
    assert proj.design is not None
    model = res.model()[proj.mask]
    assert np.allclose(proj.design @ levels, model, atol=1e-6 * np.abs(model).max())
    medians = sector_medians(proj, levels)
    assert celsius(medians[("holderbore", "a")]) == pytest.approx(
        median_c(res, ("holderbore", "a"))
    )


def test_cancelling_stops_the_fit() -> None:
    fit = make_fit("flat", TOP_BOTTOM)
    calls = iter(range(100))
    with pytest.raises(JobCancelledError):
        fit.run(cancelled=lambda: next(calls) >= 2)
