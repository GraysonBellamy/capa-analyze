"""The public surface is a deliberate list. Changing it means editing this file."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import capa_analyze
from capa_analyze import api

EXPECTED_API = [
    "BatchReport",
    "CsqRawSource",
    "FoundBundle",
    "FrameSource",
    "Group",
    "GroupResult",
    "PackOutcome",
    "PackedSource",
    "Project",
    "QaReport",
    "Recipe",
    "Result",
    "Run",
    "SpecimenDatabase",
    "Table",
    "Temperature",
    "__version__",
    "average",
    "batch",
    "discover",
    "group_result",
    "groups",
    "import_band_table",
    "ir_clip",
    "open_ir",
    "open_project",
    "open_run",
    "open_specimens",
    "pack_ir",
    "process",
    "result",
    "unpack_ir",
    "verify_ir",
]


def test_version_is_a_nonempty_string() -> None:
    assert isinstance(capa_analyze.__version__, str)
    assert capa_analyze.__version__


def test_public_api_snapshot() -> None:
    assert sorted(api.__all__) == sorted(EXPECTED_API)


def test_every_public_name_exists() -> None:
    for name in api.__all__:
        assert hasattr(api, name), name


def test_open_run_and_frames(bundle: Path) -> None:
    run = api.open_run(bundle)
    assert run.windows["baseline"].complete
    with api.open_ir(run) as frames:
        assert frames.counts(0).shape == (240, 320)
    assert [b.run_id for b in api.discover(bundle.parent)] == [run.run_id]


def test_process_and_read_the_result(bundle: Path, tmp_path: Path) -> None:
    result = api.process(bundle, project=tmp_path / "project")
    assert result.mlr.to_frame().columns == [
        "time_s",
        "mlr",
        "mlr_p2_5",
        "mlr_p97_5",
        "mlr_sd",
        "mlr_se",
    ]
    assert result.mass.to_frame()["time_s"][0] == 0.0
    assert result.qa.worst == "warning"  # dry mass and diameter come from the bundle
    # The default: the run's camera bands, the fraction table where they cannot be used.
    background = result.recipe.ir.radiometry.background
    assert (background.provider, background.refused) == ("camera_bands", "fraction_table")
    assert result.recipe.ir.uncertainty.method == "montecarlo"
    temperature = result.back_temperature
    assert temperature.to_frame().columns[:3] == ["time_s", "tc_back_1_k", "tc_back_1_sigma_k"]
    assert np.isfinite(temperature.values[:3]).all() and np.isfinite(temperature.sigma[:3]).all()
    assert result.walls.to_frame()["inner_wall_k"].is_finite().all()
    again = api.result(api.open_run(bundle), project=tmp_path / "project")
    assert again is not None and again.rev_id == result.rev_id
    files = result.export(tmp_path / "out", formats=["csv"])
    assert files[0].name.endswith("_detailed.csv")


def test_groups_and_average(tmp_path: Path) -> None:
    from capa_analyze.testing import make_bundle

    project = tmp_path / "project"
    for i in range(2):
        bundle = make_bundle(
            tmp_path / "bundles",
            run_id=f"2026-01-0{5 + i}_120000_SYN_RO-0{i + 1}",
            sample_id=f"SYN_RO-0{i + 1}",
        )
        with pytest.warns(UserWarning, match="is not a recipe"):
            api.process(bundle, project=project, recipe="quick_look")
    assert list(api.groups(project)) == ["red_oak/25kW_21O2"]
    assert api.group_result("red_oak/25kW_21O2", project=project) is None
    avg = api.average("red_oak/25kW_21O2", project=project)
    assert avg.average.to_frame()["mass_n"][0] == 2
    assert [r.rev_id for r in avg.runs] == [m["rev_id"] for m in avg.members]
    again = api.group_result("red_oak/25kW_21O2", project=project)
    assert again is not None and again.rev_id == avg.rev_id
    files = avg.export(tmp_path / "out", formats=["csv"])
    assert files[0].name == "averaged.csv"
    report = api.batch(project)
    assert [r.state for r in report.runs] == ["current", "current"] and not report.failed
    assert report.groups[0].outcome is not None and report.groups[0].outcome.reused
