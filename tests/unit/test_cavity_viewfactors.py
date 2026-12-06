"""The cavity's bands and the face's view factors of them."""

from __future__ import annotations

import itertools
from functools import cache

import numpy as np
import pytest

from capa_analyze.methods.cavity.viewfactors import (
    Band,
    ReceiverRows,
    cavity_bands,
    receiver_rows,
    region_weights,
)

from .cavity_scene import MM, setup

FACE = 7.25 * MM  # a 7 mm coupon, its adhesive and foil
BORE = 65.6 * MM


def bands(face: float = FACE, bore: float = BORE, anchor: bool = True) -> tuple[Band, ...]:
    return cavity_bands(setup().dims, face, bore, anchor=anchor)


@cache
def rows() -> ReceiverRows:
    return receiver_rows(bands(), BORE / 2, zones=8, rays=20_000)


def test_bands_follow_the_band_tables_names() -> None:
    names = [b.name for b in bands()]
    assert len(names) == 43
    assert names[:4] == ["ceiling_0", "ceiling_1", "ceiling_2", "bore_0"]
    assert names[-1] == "aperture"
    bore = [b for b in bands() if b.name.startswith("bore_")]
    assert bore[0].z_top == 0.0
    assert all(a.z_bot == pytest.approx(b.z_top) for a, b in itertools.pairwise(bore))


def test_the_bore_runs_from_the_face_to_the_ring_underside() -> None:
    # The face sits the coupon's thickness and the adhesive and foil down; the
    # bore's bottom is the ring's underside, at the cup's depth.
    bore = [b for b in bands() if b.name.startswith("bore_")]
    assert bore[-1].z_bot == pytest.approx(25.0 * MM - FACE)
    # Under a coupon the wall's bands start below the anchor ring.
    assert bore[1].z_top == pytest.approx(0.66 * MM + (bore[-1].z_bot - 0.66 * MM) / 20)
    slug = [b for b in bands(12.0 * MM, anchor=False) if b.name.startswith("bore_")]
    assert slug[1].z_top == pytest.approx(13.0 * MM / 20)


def test_a_thicker_sample_makes_the_bore_shallower() -> None:
    def depth(face: float) -> float:
        return max(b.z_bot for b in bands(face) if b.name.startswith("bore_"))

    assert depth(9.25 * MM) == pytest.approx(depth(7.25 * MM) - 2.0 * MM)
    with pytest.raises(ValueError, match="ring bore"):
        bands(20.0 * MM)


def test_the_fitted_bore_sets_the_wall_s_radius() -> None:
    wide = cavity_bands(setup().dims, FACE, 65.8 * MM, anchor=True)
    assert next(b for b in wide if b.name == "bore_0").r == pytest.approx(32.9 * MM)
    assert next(b for b in wide if b.name == "ringunder_0").r_in == pytest.approx(32.9 * MM)


def test_rows_are_view_factors() -> None:
    r = rows()
    assert r.rows.shape == (8, 43)
    assert np.allclose(r.rows.sum(axis=1), 1.0)
    assert r.escaped == 0.0
    blind = [
        i for i, n in enumerate(r.names) if n.startswith(("ceiling", "ringunder", "holderunder"))
    ]
    assert np.all(r.rows[:, blind] == 0.0)


def test_the_centre_sees_the_open_end_through_the_tube() -> None:
    # From the axis the open end shows through the tube: a disc of the tube's
    # radius at the open end's depth, R² / (R² + z²).
    z_open = next(b.z for b in bands() if b.name == "aperture")
    r = setup().dims.tube_bore / 2
    open_end = rows().rows[0, rows().names.index("aperture")]
    assert open_end == pytest.approx(r**2 / (r**2 + z_open**2), abs=0.01)


def test_the_edge_sees_more_of_the_bore() -> None:
    bore = [i for i, n in enumerate(rows().names) if n.startswith("bore_")]
    by_zone = rows().rows[:, bore].sum(axis=1)
    assert by_zone[-1] > 2 * by_zone[0]


def test_a_region_s_weights_are_its_pixels_rows_averaged() -> None:
    r = rows()
    edge = r.edges[-1]
    w, beyond = region_weights(r, np.array([0.0, edge / 2, edge]))
    assert beyond == 0
    assert np.allclose(w, (r.rows[0] + r.rows[4] + r.rows[-1]) / 3)
    _, beyond = region_weights(r, np.array([edge * 1.01]))
    assert beyond == 1
    with pytest.raises(ValueError, match="no pixels"):
        region_weights(r, np.array([]))
