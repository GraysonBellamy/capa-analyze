"""Replicate groups: ids, the rule, decisions with reasons, the project file."""

from __future__ import annotations

from pathlib import Path

import pytest

from capa_analyze.bundle import Run
from capa_analyze.core.errors import ProjectError
from capa_analyze.project import Project, RunMeta, automatic_id
from capa_analyze.project.groups import build_groups, check_group_id
from capa_analyze.testing import make_bundle

RO = RunMeta(
    material="Red Oak", target_flux_kw_m2=25.0, o2_mole_fraction=0.209, nominal_thickness_mm=7.0
)


def test_automatic_ids_are_production_folder_names() -> None:
    assert automatic_id(RO) == "red_oak/25kW_21O2"
    df = RunMeta(material="Douglas Fir", target_flux_kw_m2=30, o2_mole_fraction=0.209)
    assert automatic_id(df) == "douglas_fir/30kW_21O2"
    n2 = RO.model_copy(update={"o2_mole_fraction": 0.0, "target_flux_kw_m2": 70.0})
    assert automatic_id(n2) == "red_oak/70kW_0O2"
    assert automatic_id(RO, with_thickness=True) == "red_oak/25kW_21O2_7mm"
    with pytest.raises(ProjectError, match="target_flux"):
        automatic_id(RO.model_copy(update={"target_flux_kw_m2": None}))


def test_group_ids_are_checked() -> None:
    assert check_group_id("red_oak/25kW_21O2") == "red_oak/25kW_21O2"
    for bad in ("", "a/../b", "/abs", "a//b", ".hidden", "a/revisions", "a/b/c/d", "a b"):
        with pytest.raises(ProjectError):
            check_group_id(bad)


def test_rule_thickness_and_unplaced_runs() -> None:
    thick = RO.model_copy(update={"nominal_thickness_mm": 12.0})
    runs = {
        "R3": RO,
        "R1": RO,
        "R2": thick,
        "R4": RO.model_copy(update={"target_flux_kw_m2": 35.0}),
        "R5": RO.model_copy(update={"material": None}),
        "R6": None,
    }
    found = build_groups(runs, {})
    assert set(found.groups) == {
        "red_oak/25kW_21O2_7mm",
        "red_oak/25kW_21O2_12mm",
        "red_oak/35kW_21O2",
    }
    assert found.groups["red_oak/25kW_21O2_7mm"].members == ("R1", "R3")
    assert found.groups["red_oak/35kW_21O2"].rule == {
        "material": "Red Oak",
        "target_flux_kw_m2": 35.0,
        "o2_mole_fraction": 0.209,
        "nominal_thickness_mm": 7.0,
    }
    assert set(found.unplaced) == {"R5", "R6"}
    assert "material" in found.unplaced["R5"]
    with pytest.raises(ProjectError, match="no group"):
        found.get("red_oak/50kW_21O2")


def _project(tmp_path: Path) -> tuple[Project, list[Run]]:
    bundles = tmp_path / "bundles"
    runs = [
        Run.open(make_bundle(bundles, run_id="2026-01-05_120000_SYN_RO-01", sample_id="SYN_RO-01")),
        Run.open(make_bundle(bundles, run_id="2026-01-06_120000_SYN_RO-02", sample_id="SYN_RO-02")),
        Run.open(
            make_bundle(
                bundles,
                run_id="2026-01-07_120000_SYN_DF-03",
                sample_id="SYN_DF-03",
                material="Douglas Fir",
                target_flux_kw_m2=30.0,
            )
        ),
    ]
    project = Project.create(tmp_path / "project")
    for run in runs:
        project.add(run)
    return project, runs


def test_project_groups_and_decisions(tmp_path: Path) -> None:
    project, runs = _project(tmp_path)
    ro1, ro2, df3 = (r.run_id for r in runs)
    groups = project.groups()
    assert set(groups.groups) == {"red_oak/25kW_21O2", "douglas_fir/30kW_21O2"}
    assert project.group("red_oak/25kW_21O2").members == (ro1, ro2)
    assert (project.root / "groups").is_dir()

    with pytest.raises(ProjectError, match="not a member"):
        project.exclude("red_oak/25kW_21O2", df3, "wrong group", "tester")
    project.exclude("red_oak/25kW_21O2", ro2, "cracked at 300 s", "tester")
    group = project.group("red_oak/25kW_21O2")
    assert group.members == (ro1,)
    assert [(d.run_id, d.reason, d.author) for d in group.excluded] == [
        (ro2, "cracked at 300 s", "tester")
    ]
    # The decision is in the project file and survives reopening.
    reopened = Project.open(project.root)
    assert reopened.group("red_oak/25kW_21O2").members == (ro1,)

    reopened.include("red_oak/25kW_21O2", ro2, "crack was in the foil only", "tester")
    assert reopened.group("red_oak/25kW_21O2").members == (ro1, ro2)
    assert "red_oak/25kW_21O2" not in reopened.config.groups  # back to the rule

    reopened.include("red_oak/25kW_21O2", df3, "same heater setting", "tester")
    group = reopened.group("red_oak/25kW_21O2")
    assert group.members == (ro1, ro2, df3)
    assert [d.reason for d in group.included] == ["same heater setting"]
    reopened.exclude("red_oak/25kW_21O2", df3, "not comparable after all", "tester")
    assert reopened.group("red_oak/25kW_21O2").members == (ro1, ro2)

    reopened.include("picked/mixed", ro1, "comparison set", "tester")
    reopened.include("picked/mixed", df3, "comparison set", "tester")
    manual = reopened.group("picked/mixed")
    assert manual.rule is None and manual.members == (ro1, df3)

    reopened.set_group_setting(
        "red_oak/25kW_21O2", "replicates.length", "available", "long tail", "tester"
    )
    config = Project.open(project.root).config.groups["red_oak/25kW_21O2"]
    assert config.recipe_settings() == {"replicates.length": "available"}


def test_groups_without_bundles(tmp_path: Path) -> None:
    """The project keeps each run's facts, so groups list while the bundles are away."""
    project, runs = _project(tmp_path)
    for run in runs:
        (run.path / "manifest.json").rename(run.path / "manifest.moved")
    assert Project.open(project.root).group("red_oak/25kW_21O2").members == (
        runs[0].run_id,
        runs[1].run_id,
    )


def test_concurrent_additions_are_kept(tmp_path: Path) -> None:
    """Two open copies of a project each add a run; neither line is lost."""
    project, runs = _project(tmp_path)
    other = Project.open(project.root)
    extra = Run.open(make_bundle(tmp_path / "more", run_id="2026-01-08_120000_SYN_RO-04"))
    other.add(extra)
    project.exclude("red_oak/25kW_21O2", runs[0].run_id, "test", "tester")
    final = Project.open(project.root)
    assert extra.run_id in final.config.runs
    assert final.config.groups != {}
