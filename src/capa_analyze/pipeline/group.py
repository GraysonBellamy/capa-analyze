"""A group's average as a revision.

```
groups/<group_id>/
├── current                names the accepted revision
├── revisions/<rev_id>/
│   ├── manifest.json      kind "group", the members and the revision of each, the key
│   ├── recipe.resolved.toml
│   ├── provenance.json
│   ├── qa.json
│   ├── summary.json       per-run metrics and replicate statistics
│   └── product_avg.parquet
└── staging/<rev_id>/
```

:func:`average_group` takes the members' run revisions, averages their 1 s
products with :mod:`capa_analyze.methods.replicate.average` and publishes the
result through staging, like a run revision. Its **key** hashes every member's
run id, seal digest, revision and 1 s product digest, the group's decisions,
the ``[replicates]`` settings and the averaging version. Averaging again with
nothing changed finds the revision with that key and reuses it; a member's new
accepted revision, an exclusion or a changed setting makes a new one.

``product_avg.parquet`` (``docs/reference/uncertainty-fields.md``):

| Column | Meaning |
|---|---|
| ``time_s`` | exposure time, s (row ``i`` of every member) |
| ``mass_g``, ``mass_g_sem``, ``mass_n`` | mean mass, its between-run standard error, runs averaged |
| ``mlr``, ``mlr_sem``, ``mlr_n`` | the same for the mass loss rate, kg/m²/s |
| ``tc_back_1_k``, ``tc_back_1_k_sem``, ``tc_n`` | the same for the back-face temperature, K (SEM NaN under 2 runs) |
| ``tc_sigma_mean_k`` | mean of the runs' total per-second σ_T (does not average down) |
| ``tc_sigma_shared_mean_k`` | mean of the runs' shared σ component |
| ``tc_combined_se_k`` | √(SEM² + mean σ_T²), production's combined figure |
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np
import polars as pl

from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.core.quality import QaCode, QaItem, Severity, worst
from capa_analyze.methods.replicate.average import mean_se, stack, temperature
from capa_analyze.pipeline.process import PRODUCT_1S, SUMMARY
from capa_analyze.pipeline.provenance import install_facts
from capa_analyze.pipeline.recipe import Recipe
from capa_analyze.pipeline.revision import Revision, RevisionStore

KIND_GROUP = "group"
PRODUCT_AVG = "product_avg.parquet"
AVERAGE_VERSION = 1
"""Bumped when the averaging changes what a key stands for."""

AVG_COLUMNS = (
    "time_s",
    "mass_g",
    "mass_g_sem",
    "mass_n",
    "mlr",
    "mlr_sem",
    "mlr_n",
    "tc_back_1_k",
    "tc_back_1_k_sem",
    "tc_n",
    "tc_sigma_mean_k",
    "tc_sigma_shared_mean_k",
    "tc_combined_se_k",
)
"""Columns of ``product_avg.parquet``."""

METRICS = (
    ("peak_mlr_kg_m2_s", "Peak MLR", "kg/m2/s"),
    ("peak_mlr_time_s", "Peak MLR time", "s"),
    ("total_mass_loss_g", "Total mass loss", "g"),
    ("residue_fraction", "Residue fraction", ""),
    ("peak_back_temperature_k", "Peak back-face T", "K"),
    ("exposure_duration_s", "Exposure duration", "s"),
)
"""Per-run metrics of a member's ``summary.json`` that the group summarises."""


@dataclass(frozen=True)
class Decisions:
    """A group's decisions as plain records (``run_id``, ``author``, ``date``, ``reason``).

    Attributes:
        excluded: Runs the rule placed here that a person left out.
        included: Runs a person added.
        settings: The group's recipe settings with who, when and why.
        rule: The shared facts of an automatic group, or None.
    """

    excluded: tuple[dict[str, Any], ...] = ()
    included: tuple[dict[str, Any], ...] = ()
    settings: dict[str, dict[str, Any]] = field(default_factory=dict)
    rule: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Plain form for JSON and the key."""
        return {
            "excluded": list(self.excluded),
            "included": list(self.included),
            "settings": self.settings,
            "rule": self.rule,
        }


def _members(members: Sequence[Revision]) -> list[Revision]:
    if not members:
        raise CapaAnalyzeError("The group has no runs to average.")
    ordered = sorted(members, key=lambda r: r.run.run_id)
    ids = [r.run.run_id for r in ordered]
    if len(set(ids)) != len(ids):
        raise CapaAnalyzeError("A run appears twice among the group's members.")
    for rev in ordered:
        if PRODUCT_1S not in rev.manifest.get("files", {}):
            raise CapaAnalyzeError(
                f"Revision {rev.rev_id} of {rev.run.run_id} has no 1 s product; process the run."
            )
    return ordered


def member_record(rev: Revision) -> dict[str, Any]:
    """What the key and the manifest record of a member."""
    return {
        "run_id": rev.run.run_id,
        "seal_digest": rev.run.seal_digest,
        "background_provider": rev.background.get("provider"),
        "rev_id": rev.rev_id,
        "product_sha256": rev.manifest["files"][PRODUCT_1S]["sha256"],
    }


def group_key(
    group_id: str, members: Sequence[Revision], decisions: Decisions, recipe: Recipe
) -> str:
    """The key of a group's average (see the module docstring)."""
    canonical = json.dumps(
        {
            "kind": KIND_GROUP,
            "version": AVERAGE_VERSION,
            "group": group_id,
            "members": [member_record(r) for r in _members(members)],
            "decisions": decisions.to_dict(),
            "replicates": recipe.replicates.model_dump(mode="json"),
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(canonical.encode()).hexdigest()[:32]


def average_products(products: Sequence[pl.DataFrame], recipe: Recipe) -> pl.DataFrame:
    """Average 1 s products given in run-id order into the ``product_avg`` table.

    Raises:
        CapaAnalyzeError: The products do not share one grid.
    """
    length = recipe.replicates.length
    longest = max(products, key=lambda p: p.height)["time_s"].to_numpy()
    for p in products:
        t = p["time_s"].to_numpy()
        if not np.array_equal(t, longest[: t.size]):
            raise CapaAnalyzeError(
                "The runs do not share one 1 s grid (each must start at exposure time 0 with "
                "the same step); process them with the same output.grid_s."
            )
    rows = longest.size if length == "available" else min(p.height for p in products)

    def col(name: str) -> np.ndarray:
        return stack([p[name].to_numpy() for p in products], length)

    mass = mean_se(col("mass_g"))
    mlr = mean_se(col("mlr"))
    tc = temperature(col("tc_back_1_k"), col("tc_back_1_sigma_k"), col("tc_sigma_shared_k"))
    assert tc.sigma_shared_mean is not None
    return pl.DataFrame(
        {
            "time_s": longest[:rows].astype(float),
            "mass_g": mass.mean,
            "mass_g_sem": mass.sem,
            "mass_n": mass.n,
            "mlr": mlr.mean,
            "mlr_sem": mlr.sem,
            "mlr_n": mlr.n,
            "tc_back_1_k": tc.mean,
            "tc_back_1_k_sem": tc.sem,
            "tc_n": tc.n,
            "tc_sigma_mean_k": tc.sigma_mean,
            "tc_sigma_shared_mean_k": tc.sigma_shared_mean,
            "tc_combined_se_k": tc.combined,
        }
    )


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if np.isfinite(value) else None


def _summary(
    group_id: str,
    members: Sequence[Revision],
    table: pl.DataFrame,
    recipe: Recipe,
) -> dict[str, Any]:
    runs: list[dict[str, Any]] = []
    for rev in members:
        s = rev.json(SUMMARY) if SUMMARY in rev.manifest.get("files", {}) else {}
        runs.append(
            {
                "run_id": rev.run.run_id,
                "rev_id": rev.rev_id,
                "specimen_id": s.get("specimen_id"),
                "dry_mass_g": s.get("dry_mass_g"),
                "worst_qa": s.get("worst_qa"),
                "rows": rev.manifest["files"][PRODUCT_1S].get("rows"),
                **{name: s.get(name) for name, _, _ in METRICS},
            }
        )
    stats: dict[str, dict[str, float | int | None]] = {}
    for name, _, _ in METRICS:
        values = np.array(
            [v for v in (_number(r[name]) for r in runs) if v is not None], dtype=float
        )
        stats[name] = {
            "n": int(values.size),
            "mean": float(values.mean()) if values.size else None,
            "sd": float(values.std(ddof=1)) if values.size > 1 else None,
        }
    mlr = table["mlr"].to_numpy()
    tc = table["tc_back_1_k"].to_numpy()
    peak = int(np.nanargmax(mlr)) if np.isfinite(mlr).any() else None
    return {
        "group_id": group_id,
        "n_runs": len(members),
        "rows": table.height,
        "length": recipe.replicates.length,
        "duration_s": float(table["time_s"][-1]) if table.height else None,
        "peak_mean_mlr_kg_m2_s": None if peak is None else float(mlr[peak]),
        "peak_mean_mlr_time_s": None if peak is None else float(table["time_s"][peak]),
        "peak_mean_back_temperature_k": float(np.nanmax(tc)) if np.isfinite(tc).any() else None,
        "runs": runs,
        "statistics": stats,
    }


def _qa(
    members: Sequence[Revision],
    table: pl.DataFrame,
    decisions: Decisions,
    summary: Mapping[str, Any],
) -> list[QaItem]:
    items: list[QaItem] = []
    if len(members) == 1:
        items.append(
            QaItem(
                QaCode.GROUP_ONE_RUN,
                Severity.WARNING,
                "The group has one run: its average is that run and every standard error is NaN.",
                value=1,
                stage="average",
            )
        )
    longest = max(int(r.manifest["files"][PRODUCT_1S].get("rows") or 0) for r in members)
    if table.height < longest:
        items.append(
            QaItem(
                QaCode.GROUP_TRUNCATED,
                Severity.INFO,
                f"The average stops with the shortest run: {longest - table.height} s of the "
                'longest run are not in it (replicates.length = "available" keeps them).',
                value=table.height,
                limit=longest,
                stage="average",
            )
        )
    for run in summary["runs"]:
        if run.get("worst_qa") == "error":
            items.append(
                QaItem(
                    QaCode.GROUP_MEMBER_QA,
                    Severity.WARNING,
                    f"{run['run_id']} has an error in its own QA; check it before using the "
                    "average.",
                    value=run["run_id"],
                    stage="average",
                )
            )
    for d in decisions.excluded:
        items.append(
            QaItem(
                QaCode.GROUP_RUN_EXCLUDED,
                Severity.INFO,
                f"{d['run_id']} left out by {d['author']}"
                + (f": {d['reason']}" if d.get("reason") else ""),
                value=d["run_id"],
                stage="average",
            )
        )
    items.sort(key=lambda q: -q.severity)
    return items


def find(store: RevisionStore, key: str) -> Revision | None:
    """The group revision with this key: the accepted one first, else the newest."""
    current = store.current()
    order = ([current] if current else []) + list(reversed(store.ids()))
    for rev_id in order:
        rev = store.load(rev_id)
        if rev.manifest.get("key") == key:
            return rev
    return None


def average_group(
    group_id: str,
    members: Sequence[Revision],
    recipe: Recipe,
    store: RevisionStore,
    decisions: Decisions | None = None,
) -> tuple[Revision, bool]:
    """Average a group's runs and publish the result, or find it already published.

    Args:
        group_id: The group.
        members: The member runs' revisions (any order; averaged in run-id order).
        recipe: The resolved recipe (its ``[replicates]`` section is used).
        store: The group's revision store.
        decisions: The group's decisions, recorded in the revision.

    Returns:
        The revision, and True when it was already published with the same key.

    Raises:
        CapaAnalyzeError: No members, a member without a 1 s product, or members on
            different grids.
    """
    started = datetime.now(UTC)
    decisions = decisions or Decisions()
    ordered = _members(members)
    key = group_key(group_id, ordered, decisions, recipe)
    found = find(store, key)
    if found is not None:
        return found, True
    table = average_products([r.table(PRODUCT_1S) for r in ordered], recipe)
    summary = _summary(group_id, ordered, table, recipe)
    qa = _qa(ordered, table, decisions, summary)
    staged = store.stage()
    try:
        staged.write_text("recipe.resolved.toml", recipe.to_toml())
        staged.write_table(PRODUCT_AVG, table, AVG_COLUMNS)
        staged.write_json(SUMMARY, summary)
        staged.write_json("qa.json", [q.to_dict() for q in qa])
        staged.write_json(
            "provenance.json",
            {
                "kind": KIND_GROUP,
                "code": install_facts(),
                "python": platform.python_version(),
                "platform": platform.platform(),
                "executable": sys.executable,
                "group": group_id,
                "recipe_sha256": recipe.digest(),
                "members": [member_record(r) for r in ordered],
                "decisions": decisions.to_dict(),
                "started_utc": started.isoformat(),
                "finished_utc": datetime.now(UTC).isoformat(),
            },
        )
        severity = worst(qa)
        revision = staged.publish(
            None,
            KIND_GROUP,
            {
                "group": {
                    "id": group_id,
                    "members": [member_record(r) for r in ordered],
                    **decisions.to_dict(),
                },
                "key": key,
                "summary": {
                    "n_runs": len(ordered),
                    "rows": table.height,
                    "peak_mean_mlr_kg_m2_s": summary["peak_mean_mlr_kg_m2_s"],
                    "peak_mean_mlr_time_s": summary["peak_mean_mlr_time_s"],
                    "worst_qa": severity.label if severity is not None else None,
                },
            },
        )
    except BaseException:
        staged.discard()
        raise
    return revision, False


__all__ = [
    "AVERAGE_VERSION",
    "AVG_COLUMNS",
    "KIND_GROUP",
    "METRICS",
    "PRODUCT_AVG",
    "Decisions",
    "average_group",
    "average_products",
    "find",
    "group_key",
    "member_record",
]
