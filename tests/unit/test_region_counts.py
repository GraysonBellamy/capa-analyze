"""Region counts: the mask rule, the statistics and the exit test on a known field."""

from __future__ import annotations

import math
import statistics
from pathlib import Path

import numpy as np
import pytest

from capa_analyze.bundle import Run
from capa_analyze.core.geometry import EllipseRoi
from capa_analyze.methods.roi.ellipse import ellipse_mask
from capa_analyze.methods.stats.frame_counts import region_stats
from capa_analyze.pipeline.process import PRODUCT, ManualRoi, process_region_counts
from capa_analyze.pipeline.recipe import Recipe
from capa_analyze.pipeline.revision import RevisionStore
from capa_analyze.testing import BundleSpec, ir_clock_s
from tests.conftest import BundleFactory


def _inside(x: int, y: int, roi: EllipseRoi) -> bool:
    """The production rule, written out pixel by pixel."""
    c, s = math.cos(roi.theta_rad), math.sin(roi.theta_rad)
    u = (x - roi.cx) * c + (y - roi.cy) * s
    v = (x - roi.cx) * s - (y - roi.cy) * c
    return u * u / (roi.a * roi.a) + v * v / (roi.b * roi.b) <= 1


def _pixels(shape: tuple[int, int], roi: EllipseRoi) -> list[tuple[int, int]]:
    return [(x, y) for y in range(shape[0]) for x in range(shape[1]) if _inside(x, y, roi)]


ROIS = [
    EllipseRoi(cx=160.0, cy=120.0, a=40.0, b=25.0, theta_rad=0.0),
    EllipseRoi(cx=101.3, cy=77.8, a=33.5, b=12.25, theta_rad=0.6),
    EllipseRoi(cx=5.0, cy=3.0, a=20.0, b=9.0, theta_rad=-1.2),  # clipped by the edge
]


class TestMask:
    @pytest.mark.parametrize("roi", ROIS)
    def test_matches_the_rule_pixel_by_pixel(self, roi: EllipseRoi) -> None:
        mask = ellipse_mask((240, 320), roi)
        expected = np.zeros((240, 320), bool)
        for x, y in _pixels((240, 320), roi):
            expected[y, x] = True
        assert np.array_equal(mask, expected)

    def test_orientation(self) -> None:
        # theta turns the a axis from +x (columns) towards +y (rows).
        wide = ellipse_mask((41, 41), EllipseRoi(cx=20, cy=20, a=15, b=3))
        tall = ellipse_mask((41, 41), EllipseRoi(cx=20, cy=20, a=15, b=3, theta_rad=math.pi / 2))
        assert wide[20, 35] and not wide[35, 20]
        assert tall[35, 20] and not tall[20, 35]
        diagonal = ellipse_mask(
            (41, 41), EllipseRoi(cx=20, cy=20, a=15, b=2, theta_rad=math.pi / 4)
        )
        assert diagonal[30, 30] and not diagonal[30, 10]

    def test_boundary_pixels_count(self) -> None:
        mask = ellipse_mask((11, 11), EllipseRoi(cx=5, cy=5, a=3, b=3))
        assert mask[5, 8] and mask[8, 5] and not mask[5, 9]


class TestStats:
    def test_mean_sd_and_pixels(self) -> None:
        rng = np.random.default_rng(1)
        frames = rng.integers(0, 65535, size=(5, 24, 32), dtype=np.uint16)
        mask = ellipse_mask((24, 32), EllipseRoi(cx=15, cy=11, a=9, b=6, theta_rad=0.3))
        mean, sd, n = region_stats(frames, mask)
        assert n == int(mask.sum())
        for k in range(5):
            values = [int(v) for v in frames[k][mask]]
            assert mean[k] == sum(values) / n
            assert sd[k] == pytest.approx(statistics.pstdev(values), rel=1e-12)

    def test_empty_mask(self) -> None:
        mean, sd, n = region_stats(np.zeros((2, 4, 4), np.uint16), np.zeros((4, 4), bool))
        assert n == 0 and np.isnan(mean).all() and np.isnan(sd).all()


@pytest.mark.parametrize("roi", ROIS[:2])
def test_region_counts_on_a_known_field_are_exact(
    bundle_factory: BundleFactory, tmp_path: Path, roi: EllipseRoi
) -> None:
    """Exit test: a synthetic bundle with a known field gives the exact mean and pixel count."""
    spec = BundleSpec(trailing_frame_without_clock=True, clock_gap=True, ir_scene="pattern")
    bundle = bundle_factory(trailing_frame_without_clock=True, clock_gap=True, ir_scene="pattern")
    store = RevisionStore(tmp_path / "analysis")
    revision = process_region_counts(
        Run.open(bundle),
        Recipe().with_roi(roi),
        store,
        cache_dir=tmp_path / "cache",
        manual=ManualRoi("tester", "test"),
        block=7,
    )
    table = revision.table(PRODUCT)
    pixels = _pixels((spec.height, spec.width), roi)
    assert table.height == spec.ir_frames - 1  # the frame without a clock row is left out
    assert table["frame"].to_list() == list(range(spec.ir_frames - 1))
    assert set(table["pixels"].to_list()) == {len(pixels)}
    times = np.rint(ir_clock_s(spec) * 1e9).astype(np.int64)[: spec.ir_frames - 1]
    assert table["t_ns"].to_list() == times.tolist()
    for frame, mean, sd in zip(
        table["frame"].to_list(),
        table["mean_counts"].to_list(),
        table["sd_counts"].to_list(),
        strict=True,
    ):
        values = [7000 + 3 * frame + (5 * x + 11 * y) % 97 for x, y in pixels]
        assert mean == sum(values) / len(values)
        assert sd == pytest.approx(statistics.pstdev(values), rel=1e-12)
    qa = revision.json("qa.json")
    assert {q["code"] for q in qa} == {"ROI_MANUAL"}
    assert Recipe.from_toml(revision.text("recipe.resolved.toml")).ir.roi == roi
    provenance = revision.json("provenance.json")
    assert provenance["inputs"]["frames_used"] == spec.ir_frames - 1
    assert provenance["inputs"]["ir_file_sha256_from_seal"] is not None
