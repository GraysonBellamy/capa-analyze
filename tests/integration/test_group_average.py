"""A group's average: production's arithmetic on run products, keys and reuse."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from capa_analyze.bundle import Run
from capa_analyze.core.errors import CapaAnalyzeError, ProjectError
from capa_analyze.pipeline.group import (
    AVG_COLUMNS,
    PRODUCT_AVG,
    Decisions,
    average_group,
    average_products,
)
from capa_analyze.pipeline.process import PRODUCT_1S_COLUMNS, process_run
from capa_analyze.pipeline.recipe import resolve
from capa_analyze.pipeline.revision import Revision
from capa_analyze.project import Project
from tests.integration.conftest import make_group_project

NAN = np.nan


def _product(n: int, offset: float, tc: bool = True) -> pl.DataFrame:
    t = np.arange(n, dtype=float)
    cols: dict[str, np.ndarray] = {name: np.full(n, NAN) for name in PRODUCT_1S_COLUMNS}
    cols["time_s"] = t
    cols["mass_g"] = 10.0 - 0.01 * t + offset
    cols["mlr"] = 0.001 + offset * 1e-4 + 0 * t
    if tc:
        cols["tc_back_1_k"] = 300.0 + t + offset
        cols["tc_back_1_sigma_k"] = np.full(n, 2.0 + offset)
        cols["tc_sigma_shared_k"] = np.full(n, 1.0)
    return pl.DataFrame(cols)


def test_average_products_truncate_and_available() -> None:
    products = [_product(5, 0.0), _product(4, 1.0), _product(6, 2.0, tc=False)]
    short = average_products(products, resolve())
    assert short.columns == list(AVG_COLUMNS) and short.height == 4
    assert short["mass_g"][0] == pytest.approx(11.0)
    assert short["mass_n"].to_list() == [3, 3, 3, 3]
    assert short["tc_n"].to_list() == [2, 2, 2, 2]
    assert short["tc_back_1_k"][0] == pytest.approx(300.5)
    assert short["tc_sigma_mean_k"][0] == pytest.approx(2.5)
    assert short["tc_sigma_shared_mean_k"][0] == pytest.approx(1.0)
    sem = np.std([300.0, 301.0], ddof=1) / np.sqrt(2.0)
    assert short["tc_combined_se_k"][0] == pytest.approx(np.hypot(sem, 2.5))

    long = average_products(products, resolve(run_settings={"replicates.length": "available"}))
    assert long.height == 6
    assert long["mass_n"].to_list() == [3, 3, 3, 3, 2, 1]
    assert long["tc_n"].to_list() == [2, 2, 2, 2, 1, 0]
    assert np.isnan(long["mass_g_sem"][5]) and np.isnan(long["tc_back_1_k"][5])

    shifted = _product(4, 0.0).with_columns(pl.col("time_s") + 0.5)
    with pytest.raises(CapaAnalyzeError, match="grid"):
        average_products([products[0], shifted], resolve())


@pytest.fixture(scope="module")
def processed(tmp_path_factory: pytest.TempPathFactory) -> tuple[Project, list[Revision]]:
    return make_group_project(tmp_path_factory.mktemp("group"))


def test_group_revision_keys_and_reuse(processed: tuple[Project, list[Revision]]) -> None:
    project, revisions = processed
    group = project.group("red_oak/25kW_21O2")
    assert group.members == tuple(r.run.run_id for r in revisions)
    store = project.group_revisions(group.id)
    recipe = resolve()
    first, reused = average_group(group.id, revisions[::-1], recipe, store)
    assert not reused and first.kind == "group" and first.group_id == group.id
    with pytest.raises(ProjectError, match="group's"):
        _ = first.run
    members = first.manifest["group"]["members"]
    assert [m["run_id"] for m in members] == sorted(r.run.run_id for r in revisions)
    assert [m["rev_id"] for m in members] == [r.rev_id for r in revisions]
    assert first.path.parent.parent == project.root / "groups" / "red_oak" / "25kW_21O2"
    table = first.table(PRODUCT_AVG)
    shortest = min(r.table("product_1s.parquet").height for r in revisions)
    assert table.height == shortest
    stacked = np.vstack(
        [r.table("product_1s.parquet")["mass_g"].to_numpy()[:shortest] for r in revisions]
    )
    assert np.array_equal(table["mass_g"].to_numpy(), np.nanmean(stacked, axis=0))
    summary = first.json("summary.json")
    assert summary["n_runs"] == 3 and len(summary["runs"]) == 3
    assert summary["statistics"]["peak_mlr_kg_m2_s"]["n"] == 3
    assert {q["code"] for q in first.json("qa.json")} == {"GROUP_TRUNCATED"}

    again, reused = average_group(group.id, revisions, recipe, store)
    assert reused and again.rev_id == first.rev_id

    decisions = Decisions(
        excluded=({"run_id": revisions[2].run.run_id, "author": "t", "date": "d", "reason": "r"},)
    )
    fewer, reused = average_group(group.id, revisions[:2], recipe, store, decisions)
    assert not reused and fewer.rev_id != first.rev_id
    assert "GROUP_RUN_EXCLUDED" in {q["code"] for q in fewer.json("qa.json")}

    longer = resolve(run_settings={"replicates.length": "available"})
    other, reused = average_group(group.id, revisions, longer, store)
    assert not reused and other.table(PRODUCT_AVG).height > table.height

    # A member's new revision makes a new group revision.
    run = Run.open(project.location(revisions[0].run.run_id).path)  # type: ignore[union-attr]
    newer = process_run(
        run,
        resolve(run_settings={"ir.temperature": False}),
        project.revisions(run.run_id),
        project.products(run.run_id),
    )
    changed, reused = average_group(group.id, [newer, *revisions[1:]], recipe, store)
    assert not reused and changed.rev_id != first.rev_id
    assert len(store.ids()) == 4


def test_one_run_and_refusals(processed: tuple[Project, list[Revision]]) -> None:
    project, revisions = processed
    store = project.group_revisions("single/run")
    alone, _ = average_group("single/run", revisions[:1], resolve(), store)
    assert "GROUP_ONE_RUN" in {q["code"] for q in alone.json("qa.json")}
    assert np.isnan(alone.table(PRODUCT_AVG)["mass_g_sem"].to_numpy()).all()
    with pytest.raises(CapaAnalyzeError, match="no runs"):
        average_group("single/run", [], resolve(), store)
    with pytest.raises(CapaAnalyzeError, match="twice"):
        average_group("single/run", revisions[:1] * 2, resolve(), store)
