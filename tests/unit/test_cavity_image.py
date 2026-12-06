"""The image model of the cavity round the face."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from capa_analyze.methods.cavity.fit import SECTORS
from capa_analyze.methods.cavity.geometry import in_sectors
from capa_analyze.methods.cavity.image_model import (
    SURFACES,
    Term,
    basis,
    margin,
    regions,
    render,
    sector_weights,
)

from .cavity_scene import MM, setup, true_geometry

SS = 2


def test_the_registry_places_the_edges_where_the_runs_show_them() -> None:
    s = setup()
    assert s.holder_edge_px == pytest.approx(95.60, abs=0.005)
    assert s.corner_px == pytest.approx(79.48, abs=0.01)
    # The anchor's lower inner corner under DF-72's 7.17 mm face: 0.11 px outside
    # where the face's own depth puts it.
    on_face = s.camera.image_radius(0.5 * s.dims.anchor_bore, 7.17 * MM)
    assert s.anchor_px(7.17 * MM) - on_face == pytest.approx(0.105, abs=0.01)


def test_a_run_s_image_scale_moves_every_edge_with_it() -> None:
    s = setup()
    big = s.scaled(1.003)
    assert big.holder_edge_px == pytest.approx(1.003 * s.holder_edge_px, rel=1e-12)
    assert big.corner_px == pytest.approx(1.003 * s.corner_px, rel=1e-12)
    assert big.anchor_px(7.17 * MM) == pytest.approx(1.003 * s.anchor_px(7.17 * MM), rel=1e-12)
    assert big.camera.slant_px_per_m[1] == pytest.approx(1.003 * s.camera.slant_px_per_m[1])
    assert big.camera.distance == s.camera.distance


def test_coverage_sums_to_one_on_every_subpixel() -> None:
    geo = true_geometry(r_anchor=64.0)
    reg = regions(geo, 60, 30, 180, 200, SS)
    assert np.allclose(reg["W"].sum(axis=0), 1.0)
    assert reg["W"].min() >= 0.0


def test_surfaces_hide_each_other_from_the_axis_out() -> None:
    geo = true_geometry()
    x0, y0 = int(geo.c_face[0]), int(geo.c_face[1])
    reg = regions(geo, x0, y0, 105, 1, 4)
    w = reg["W"][:, 1, :]  # a ray to the right, through the subpixel rows' middle
    order = [int(np.argmax(w[:, k])) for k in range(w.shape[1]) if w[:, k].max() > 0.999]
    seen = [SURFACES[i] for i in dict.fromkeys(order)]
    assert seen == ["face", "bore", "ringunder", "holderbore", "holderunder", "beyond"]


def test_sectors_share_their_boundary_subpixels() -> None:
    geo = true_geometry()
    reg = regions(geo, 60, 30, 180, 200, SS)
    weights = sector_weights(reg["az"], reg["rho"], SECTORS, SS)
    assert len(weights) == 8
    assert np.allclose(np.sum(weights, axis=0), 1.0)
    shared = (weights[0] > 0.01) & (weights[1] > 0.01)
    assert shared.any()


def test_the_image_changes_smoothly_with_the_opening() -> None:
    geo = true_geometry()
    window = (100, 80, 100, 100)

    # A bright face against a dimmer wall: the image moves only at the opening.
    levels: dict[tuple[str, Term], float] = {("face", "a"): 2.0, ("bore", "a"): 1.0}

    def model(r0: float) -> np.ndarray:
        return render(dataclasses.replace(geo, r0=r0), window, levels, ss=SS)

    d1 = (model(geo.r0 + 0.01) - model(geo.r0 - 0.01)) / 0.02
    d2 = (model(geo.r0 + 0.02) - model(geo.r0 - 0.02)) / 0.04
    assert np.abs(d1).max() > 0.1
    assert np.abs(d1 - d2).max() < 0.05 * np.abs(d1).max()


def test_the_model_is_linear_in_its_levels() -> None:
    geo = true_geometry()
    window = (100, 80, 100, 100)
    levels: dict[tuple[str, Term], float] = {
        ("face", "a"): 3.0,
        ("bore", "a"): 2.0,
        ("bore", "b"): 1.0,
        ("beyond", "c"): 0.5,
    }
    img = render(geo, window, levels, ss=SS)
    terms: dict[str, tuple[Term, ...]] = {name: () for name in SURFACES}
    terms.update(face=("a",), bore=("a", "b"), beyond=("c",))
    images, names = basis(geo, window, [0.0, 360.0], SS, terms)
    by_hand = sum(a * levels[(n, t)] for a, (n, _, t) in zip(images, names, strict=True))
    assert np.allclose(img, by_hand)
    # A uniform scene of one level everywhere draws that level everywhere.
    ab: tuple[Term, ...] = ("a", "b")
    flat = {(n, t): 1.0 for n in SURFACES for t in ab if n not in ("beyond", "anchor")}
    flat[("beyond", "c")] = 1.0
    assert np.allclose(render(geo, window, flat, ss=SS), 1.0, atol=1e-9)


def test_the_margin_brings_in_light_from_outside_the_window() -> None:
    geo = true_geometry()
    assert margin(geo) == int(np.ceil(4 * 1.05)) + 1


def test_sectors_wrap_through_zero() -> None:
    az = np.array([0.0, 20.0, 21.0, 144.9, 145.0, 210.0, 334.0, 335.0, 359.0])
    sides = in_sectors(az, ((145.0, 210.0), (335.0, 20.0)))
    assert sides.tolist() == [True, True, False, False, True, True, False, True, True]


def test_positive_slant_shifts_deeper_surfaces_downward() -> None:
    # When the deeper holder sits below (+y) the face disc by 1.5 px, positive slant_y
    # shifts every deeper circle downward (+y) identically to coaxial perspective.
    geo = true_geometry()
    assert geo.setup.camera.slant_px_per_m[1] > 0.0
    depth = geo.setup.dims.holder_centre_depth - geo.z_face
    coaxial_holder = (geo.c_face[0], geo.c_face[1] + 1.5)
    interp = dataclasses.replace(geo, c_holder=coaxial_holder, slant=None)
    slanted = dataclasses.replace(geo, c_holder=coaxial_holder, slant=(0.0, 1.5 / depth))
    z_bot = geo.setup.dims.cup_depth
    assert slanted.centre_ring(z_bot) == pytest.approx(interp.centre(z_bot))
    assert slanted.centre_cup(z_bot) == pytest.approx(interp.centre(z_bot))
    assert float(slanted.centre_ring(z_bot)[1]) > geo.c_face[1]

    # Along the vertical axis, a positive y slant exposes more bore wall below (+y)
    # the face centre than above (-y); reversing the slant flips the asymmetry.
    cx, cy = round(geo.c_face[0]), round(geo.c_face[1])
    above = regions(slanted, cx - 2, cy - 80, 5, 80, SS)["W"][1].sum()
    below = regions(slanted, cx - 2, cy + 1, 5, 80, SS)["W"][1].sum()
    assert below > above
    flipped = dataclasses.replace(slanted, slant=(0.0, -1.5 / depth))
    above_flip = regions(flipped, cx - 2, cy - 80, 5, 80, SS)["W"][1].sum()
    below_flip = regions(flipped, cx - 2, cy + 1, 5, 80, SS)["W"][1].sum()
    assert above_flip > below_flip
    assert below == pytest.approx(above_flip, rel=0.05)
