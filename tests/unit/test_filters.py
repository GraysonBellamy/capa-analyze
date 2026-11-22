"""Filters: the bonded-region steps against the research repo's, and the filter file."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.methods.filters import (
    STEPS,
    FilterSpec,
    Foil,
    Scene,
    run_filter,
    settings_fields,
)
from capa_analyze.methods.filters.steps import RingDeviation, ring_reference
from tests.unit import bonded_scene as bs

RESEARCH = Path(__file__).parents[1] / "data" / "bonded_region_research.npz"
BONDED: dict[str, Any] = {
    "name": "bonded_region",
    "step": [
        # The research interior is ``rr < r_roi − 2 mm`` and its smoothing weight
        # ``rr < r_roi + 1 mm``: a region 1 mm wider, trimmed by 3 mm.
        {"kind": "edge_trim", "edge_mm": 3.0},
        {"kind": "heater_off_loss"},
        {"kind": "sudden_fall"},
        {"kind": "ring_deviation"},
        {"kind": "margin"},
        {"kind": "drop_small_pieces"},
    ],
}


def _scene(judge_at: float | None) -> Scene:
    region = bs.rr_mm() < bs.R_ROI_MM + 1.0
    images = np.where(region[None], bs.cube(), np.nan)
    judge = bs.HEATER_OFF_S if judge_at is None else judge_at
    return Scene(bs.T_S, images, region, bs.CENTRE, bs.PX_MM, bs.HEATER_OFF_S, judge, Foil())


@pytest.mark.parametrize(("tag", "judge_at"), [("off", None), ("early", 250.0)])
def test_the_research_repos_rules(tag: str, judge_at: float | None) -> None:
    """Each map within float32 rounding, the same pixels removed by the tests, and the
    same region but for the edge, where the research repo trims by radius from the
    centre and the port by distance from the region's edge (an ellipse has no single
    radius)."""
    ref = np.load(RESEARCH)
    scene = _scene(judge_at)
    result = run_filter(scene, FilterSpec.from_dict(BONDED))
    out = {r.spec.id: r.outcome for r in result.steps}
    rr = bs.rr_mm()
    interior = ref[f"{tag}_interior"]
    assert int((interior != result.interior).sum()) <= 20
    both = interior & result.interior
    deep = both & (rr < bs.R_ROI_MM - 8.0)
    loss = out["heater_off_loss"]
    assert loss is not None
    if bool(ref[f"{tag}_off_in_record"]):
        assert not loss.skipped and loss.measure is not None
        assert np.max(np.abs(loss.measure[deep] - ref[f"{tag}_loss"][deep])) < 0.1
    else:
        assert loss.skipped and not loss.removed.any()
    fall = out["sudden_fall"]
    assert fall is not None and fall.measure is not None
    assert np.array_equal(fall.measure[both], ref[f"{tag}_t_event"][both], equal_nan=True)
    ring = out["ring_deviation"]
    assert ring is not None and ring.measure is not None
    assert np.max(np.abs(ring.measure[deep] - ref[f"{tag}_dev"][deep])) < 1e-3
    research_tests = ref[f"{tag}_lost"] | ref[f"{tag}_event"] | ref[f"{tag}_behind"]
    research_tests = research_tests | ref[f"{tag}_lit"]
    mine = np.zeros_like(both)
    for key in ("heater_off_loss", "sudden_fall", "ring_deviation"):
        o = out[key]
        assert o is not None
        mine |= o.removed
    assert np.array_equal(mine[both] | ~result.interior[both], research_tests[both])
    region = ref[f"{tag}_region"]
    differ = region != result.region
    assert differ.sum() <= 20 and (rr[differ] > bs.R_ROI_MM - 8.0).all()


def test_each_planted_defect_is_found_by_its_test() -> None:
    p = bs.patches()
    at_off = run_filter(_scene(None), FilterSpec.from_dict(BONDED))
    removed = {r.spec.id: r.outcome.removed for r in at_off.steps if r.outcome is not None}
    assert removed["heater_off_loss"][p["loss"]].mean() > 0.9
    assert removed["sudden_fall"][p["fall"]].mean() > 0.9
    assert removed["ring_deviation"][p["behind"]].mean() > 0.9
    # With the heater-off step read, foil hotter than its ring stays.
    assert not removed["ring_deviation"][p["lit"]].any()
    # Judged before the heater moves: no heater-off step; the ring's hot side stands in.
    early = run_filter(_scene(250.0), FilterSpec.from_dict(BONDED))
    outcomes = {r.spec.id: r.outcome for r in early.steps if r.outcome is not None}
    assert outcomes["heater_off_loss"].skipped
    assert outcomes["ring_deviation"].removed[p["lit"]].mean() > 0.9
    # Each run keeps what its rules cannot see: at heater-off, foil hotter than its ring;
    # judged earlier, the patch that only betrays itself at heater-off (8 K hot < 10 K).
    for name, patch in p.items():
        if name != "lit":
            assert not (at_off.region & patch).any(), name
        if name != "loss":
            assert not (early.region & patch).any(), name
    shares = at_off.removed_share(_scene(None).region)
    assert set(shares) == {s["kind"] for s in BONDED["step"]}
    assert (
        abs(sum(shares.values()) - (1 - at_off.region.mean() / _scene(None).region.mean())) < 1e-9
    )


def test_whole_region_switches_and_changes() -> None:
    scene = _scene(None)
    whole = run_filter(scene, FilterSpec.from_dict({"name": "whole_circle"}))
    assert np.array_equal(whole.region, scene.region) and not whole.steps
    spec = FilterSpec.from_dict(BONDED)
    off = spec.with_changes({"sudden_fall": {"enabled": False}})
    result = run_filter(scene, off)
    assert result.steps[2].outcome is None
    # The fallen patch ends 25 K under its ring: the ring comparison takes it instead.
    ring = result.steps[3].outcome
    assert ring is not None and ring.removed[bs.patches()["fall"]].mean() > 0.9
    looser = spec.with_changes({"ring_deviation": {"below_k": 30.0}}, judge_at=250.0)
    assert looser.step("ring_deviation").settings.below_k == 30.0 and looser.judge_at == 250.0
    assert looser.digest() != spec.digest()
    assert FilterSpec.from_dict(spec.to_dict()) == spec
    with pytest.raises(CapaAnalyzeError, match="Unknown filter step"):
        FilterSpec.from_dict({"name": "x", "step": [{"kind": "cold_holes"}]})
    with pytest.raises(CapaAnalyzeError, match="no setting"):
        spec.with_changes({"sudden_fall": {"fall_c": 3}})
    with pytest.raises(CapaAnalyzeError, match="repeat"):
        FilterSpec.from_dict({"name": "x", "step": [{"kind": "margin"}, {"kind": "margin"}]})
    with pytest.raises(CapaAnalyzeError, match="one of"):
        spec.with_changes({"ring_deviation": {"hot_side": "sometimes"}})
    with pytest.raises(CapaAnalyzeError, match="no step"):
        spec.with_changes({"cold_holes": {"x": 1}})


def test_every_setting_is_described() -> None:
    for kind in STEPS.values():
        for name, default, meta in settings_fields(kind):
            assert meta.get("label") and meta.get("help"), (kind.name, name)
            if "choices" in meta:
                assert default in meta["choices"]
            else:
                assert meta["min"] <= default <= meta["max"], (kind.name, name)


def test_ring_reference_needs_enough_pixels() -> None:
    rr = bs.rr_mm()
    values = 500.0 + rr
    ref = rr < 10.0
    out = ring_reference(values, rr, ref, 4.0, 20)
    assert np.isfinite(out).all()
    inner = ring_reference(values, rr, rr < 1.0, 4.0, RingDeviation().min_pixels)
    assert np.isnan(inner).all()  # one ring of a few pixels sets no reference


def test_filter_files(tmp_path: Path) -> None:
    """The package's filters, a project's own beside them, and a run's settled copy."""
    from capa_analyze.pipeline.recipe import resolve
    from capa_analyze.pipeline.region_filter import (
        available_filters,
        effective_filter,
        read_filter,
        settle_filter,
        write_filter,
    )

    shipped = available_filters()
    assert set(shipped) == {"whole_circle", "bonded_region"}
    assert not shipped["whole_circle"].steps
    assert [s.kind for s in shipped["bonded_region"].steps] == [s["kind"] for s in BONDED["step"]]
    mine = shipped["bonded_region"].with_changes({"sudden_fall": {"fall_k": 8.0}})
    mine = FilterSpec.from_dict({**mine.to_dict(), "name": "strict", "title": "Strict"})
    write_filter(mine, tmp_path / "strict.toml")
    assert read_filter(tmp_path / "strict.toml") == mine
    found = available_filters(tmp_path)
    assert set(found) == {"whole_circle", "bonded_region", "strict"}
    recipe = resolve(run_settings={"ir.filter.name": "strict"})
    with pytest.raises(CapaAnalyzeError, match="no filter 'strict'"):
        settle_filter(recipe)
    settled = settle_filter(recipe, found)
    assert settled.ir.filter.definition == mine.to_dict()
    assert settle_filter(settled) == settled  # a recorded definition is kept
    assert settled.digest() != settle_filter(resolve(), found).digest()
    assert effective_filter(settled).step("sudden_fall").settings.fall_k == 8.0
    (tmp_path / "bad.toml").write_text('name = "bad"\n[[step]]\nkind = "cold_holes"\n')
    with pytest.raises(CapaAnalyzeError, match=r"bad\.toml is not valid"):
        available_filters(tmp_path)


def test_the_filters_page_names_every_step_and_setting() -> None:
    page = (Path(__file__).parents[2] / "docs" / "reference" / "filters.md").read_text()
    for kind in STEPS.values():
        assert f"### `{kind.name}`" in page, kind.name
        for name, _default, _meta in settings_fields(kind):
            assert f"| `{name}` |" in page, (kind.name, name)
