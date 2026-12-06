"""The fixed sequence that turns a run and a recipe into a revision.

```
check -> exposure -> mass -> thermocouples -> segmentation -> frame counts
      -> temperature -> uncertainty -> assemble -> qa
```

:func:`process_run` is the whole sequence. It publishes one revision with
``product_1s.parquet`` (1 s table on exposure time), ``product_mass_samples.parquet``
(every balance sample in the window), ``product_frames.parquet`` (one row per
timed IR frame: mask statistics, temperature and budget, when the run has
IR), the cavity bands when that stage ran (``product_cavity.parquet``,
``cavity_fit.npz``, ``cavity.json``, ``band_table_camera.npz``),
``summary.json``, ``qa.json``, ``provenance.json`` and
``recipe.resolved.toml``. The mass fit, the IR overview, the frame counts,
the IR solution and the cavity fit and series are keyed products, reused when
their inputs are unchanged.

:func:`process_region_counts` is the IR-only sequence: the raw counts inside a
region drawn by hand, without the mass or temperature stages.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from capa_analyze.bundle import Run
from capa_analyze.bundle.integrity import read_seal
from capa_analyze.core.errors import BundleError, CapaAnalyzeError
from capa_analyze.core.quality import QaCode, QaItem, Severity, worst
from capa_analyze.instrument import Registry
from capa_analyze.pipeline.inputs import InputStore, band_table_arrays
from capa_analyze.pipeline.ir import (
    FRAMES_PRODUCT_COLUMNS,
    PIXELS_COLUMNS,
    run_ir,
    thermocouple_columns,
)
from capa_analyze.pipeline.mass import exposure_stage, mass_stage
from capa_analyze.pipeline.products import (
    ProductStore,
)
from capa_analyze.pipeline.provenance import provenance
from capa_analyze.pipeline.recipe import Recipe, settle_background
from capa_analyze.pipeline.region_filter import settle_filter
from capa_analyze.pipeline.revision import Revision, RevisionStore
from capa_analyze.pipeline.sources import open_ir
from capa_analyze.pipeline.specimen import SpecimenLookup, specimen_facts
from capa_analyze.pipeline.stages import REGION_COUNTS_COLUMNS, region_counts
from capa_analyze.pipeline.threads import one_blas_thread

KIND = "region_counts"
PRODUCT = "product_frames.parquet"
KIND_RUN = "run"
PRODUCT_1S = "product_1s.parquet"
PRODUCT_SAMPLES = "product_mass_samples.parquet"
PRODUCT_PIXELS = "product_pixels.parquet"
FILTER_REGION = "filter_region.npz"
SUMMARY = "summary.json"
PRODUCT_CAVITY = "product_cavity.parquet"
CAVITY_FIT_FILE = "cavity_fit.npz"
CAVITY_JSON = "cavity.json"
CAMERA_BAND_TABLE = "band_table_camera.npz"
PRODUCT_TSURR = "product_tsurr.parquet"

MASS_1S_COLUMNS = (
    "time_s",
    "mass_g",
    "mass_lower_g",
    "mass_upper_g",
    "mlr",
    "mlr_p2_5",
    "mlr_p97_5",
    "mlr_se",
    "mlr_sd",
)
"""Mass columns of the 1 s product (``docs/reference/uncertainty-fields.md``)."""

TEMPERATURE_1S_COLUMNS = (
    "tc_back_1_k",
    "inner_wall_k",
    "outer_wall_k",
    "heater_k",
    "tc_back_1_sigma_k",
    "tc_sigma_shared_k",
    "tc_sigma_emis_ind_k",
    "tc_sigma_spatial_k",
    "tc_sigma_reflected_k",
    "tc_sigma_naive_k",
    "tc_sigma_camera_k",
    "tc_beyond_eps_lookup",
    "tc_ambient_unmeasured",
    "tc_back_1_spread_k",
)
"""Temperature columns of the 1 s product (``docs/reference/uncertainty-fields.md``)."""

PRODUCT_1S_COLUMNS = MASS_1S_COLUMNS + TEMPERATURE_1S_COLUMNS
SAMPLE_COLUMNS = (
    "time_s",
    "run_time_s",
    "mass_g",
    "smoothed_mass_g",
    "residual_g",
    "mlr",
    "mlr_se",
)
REGION_COUNTS_VERSION = 1

Report = Callable[[int, int, str], None]
"""``report(done, total, message)``."""


@dataclass(frozen=True, slots=True)
class ManualRoi:
    """Who drew the region and why (if they said), for the QA record."""

    author: str
    reason: str | None = None


def process_region_counts(
    run: Run,
    recipe: Recipe,
    store: RevisionStore,
    *,
    cache_dir: Path | None = None,
    manual: ManualRoi | None = None,
    report: Report | None = None,
    cancelled: Callable[[], bool] | None = None,
    block: int = 64,
) -> Revision:
    """Compute region counts for a run and publish them as a revision.

    Nothing is published unless every step succeeds. On failure or cancel the
    staging folder is removed.

    Raises:
        BundleError: The bundle is not sealed.
        CapaAnalyzeError: The recipe has no region, or a step failed.
        JobCancelledError: ``cancelled`` returned True.
    """
    started = datetime.now(UTC)
    health = run.health()
    if not health.can_process:
        raise BundleError(health.qa[0].message if health.qa else "the bundle cannot be processed")
    roi = recipe.ir.roi
    if roi is None:
        raise CapaAnalyzeError("No region of interest is set. Draw one, then apply.")

    def say(done: int, total: int, message: str) -> None:
        if report is not None:
            report(done, total, message)

    say(0, 1, "Reading the IR frame index")
    source = open_ir(
        run,
        recipe.ir.camera,
        cache_dir,
        progress=lambda d, t: say(d, t, "Reading the IR frame index"),
        cancelled=cancelled,
    )
    staged = None
    try:
        table = region_counts(
            source,
            roi,
            block=block,
            progress=lambda d, t: say(d, t, "Region counts"),
            cancelled=cancelled,
        )
        qa = list(health.qa) + list(source.qa)
        if manual is not None:
            qa.append(
                QaItem(
                    QaCode.ROI_MANUAL,
                    Severity.INFO,
                    f"Region drawn by {manual.author}"
                    + (f": {manual.reason}" if manual.reason else ""),
                    value=roi.describe(),
                    stage=KIND,
                )
            )
        staged = store.stage()
        staged.write_text("recipe.resolved.toml", recipe.to_toml())
        staged.write_table(PRODUCT, table, REGION_COUNTS_COLUMNS)
        staged.write_json("qa.json", [q.to_dict() for q in qa])
        cam = run.camera(recipe.ir.camera)
        staged.write_json(
            "provenance.json",
            provenance(
                kind=KIND,
                run=run.identity,
                bundle_path=str(run.path),
                recipe_digest=recipe.digest(),
                inputs={
                    "ir_file": cam.container_rel,
                    "ir_file_sha256_from_seal": (read_seal(run.path) or {}).get(cam.container_rel),
                    "frame_clock": str(cam.frames_path.name) if cam.frames_path else None,
                    "frames_physical": source.index.n_physical,
                    "frames_used": table.height,
                    "capabilities": sorted(source.capabilities),
                },
                started_utc=started,
            ),
        )
        severity = worst(qa)
        revision = staged.publish(
            run.identity,
            KIND,
            {
                "summary": {
                    "frames": table.height,
                    "pixels": int(table["pixels"][0]) if table.height else 0,
                    "worst_qa": severity.label if severity is not None else None,
                    "roi": roi.model_dump(),
                }
            },
        )
        say(1, 1, "Done")
        return revision
    except BaseException:
        if staged is not None:
            staged.discard()
        raise
    finally:
        source.close()


@dataclass(frozen=True, slots=True)
class Decisions:
    """Who made the run's manual decisions and why, for the QA record.

    Attributes:
        roi: ``"author: reason"`` (or ``"author"``) of a drawn region, or None.
        exposure: ``"author: reason"`` (or ``"author"``) of a manual exposure
            window, or None.
    """

    roi: str | None = None
    exposure: str | None = None


def _assemble(grid: pl.DataFrame, columns: dict[str, Any]) -> pl.DataFrame:
    nan = np.full(grid.height, np.nan)
    series = [
        pl.Series(name, np.asarray(columns.get(name, nan), dtype=np.float64))
        for name in TEMPERATURE_1S_COLUMNS
    ]
    return grid.with_columns(*series).select(PRODUCT_1S_COLUMNS)


@one_blas_thread
def process_run(
    run: Run,
    recipe: Recipe,
    store: RevisionStore,
    products: ProductStore | None,
    *,
    specimens: SpecimenLookup | None = None,
    decisions: Decisions | None = None,
    cache_dir: Path | None = None,
    report: Report | None = None,
    cancelled: Callable[[], bool] | None = None,
    block: int = 64,
    inputs: InputStore | None = None,
    registry: Registry | None = None,
    threads: int = 1,
) -> Revision:
    """Process a run and publish a revision.

    Nothing is published unless every stage succeeds. On failure or cancel
    the staging folder is removed; keyed products already stored stay (they
    are correct and will be reused).

    Args:
        run: The run.
        recipe: The resolved recipe.
        store: The run's revision store.
        products: The run's keyed products, or None to store nothing.
        specimens: The specimen database, or None.
        decisions: Who made the manual decisions and why.
        cache_dir: Where the IR frame index is cached.
        report: Progress callback ``(done, total, message)``.
        cancelled: Polled between steps; True stops the job.
        block: IR frames read at a time (region counts).
        inputs: The run's imported inputs (band tables), or None.
        registry: The instrument registry; the package's UMD CAPA snapshot by default.
        threads: Threads for the frame pass and the Monte Carlo; results do not
            depend on it. BLAS runs on one thread throughout, as in production.

    Raises:
        BundleError: The bundle is not sealed.
        CapaAnalyzeError: A stage failed; the message names the remedy.
        MissingCapabilityError: The recipe needs an extra this install lacks.
        JobCancelledError: ``cancelled`` returned True.
    """
    started = datetime.now(UTC)
    decisions = decisions or Decisions()
    recipe = settle_background(recipe, [] if inputs is None else [i.ref for i in inputs.list()])
    recipe = settle_filter(recipe)
    health = run.health()
    if not health.can_process:
        raise BundleError(health.qa[0].message if health.qa else "the bundle cannot be processed")

    def say(done: int, total: int, message: str) -> None:
        if report is not None:
            report(done, total, message)

    say(0, 1, "Finding the exposure window")
    exposure = exposure_stage(run, recipe, decisions.exposure)
    specimen = specimen_facts(run, recipe.mass.reference, specimens)
    mass = mass_stage(run, recipe, exposure, specimen, products, say, cancelled)
    qa: list[QaItem] = list(health.qa) + list(exposure.qa) + list(specimen.qa) + mass.qa

    registry = registry or Registry.builtin()
    say(0, 1, "Wall thermocouples")
    walls, wall_facts, wall_qa = thermocouple_columns(run, mass, registry)
    qa += wall_qa
    ir = run_ir(
        run,
        recipe,
        mass,
        products,
        inputs,
        registry,
        cache_dir=cache_dir,
        threads=threads,
        say=say,
        cancelled=cancelled,
        heater_off_us=exposure.window.off_us,
    )
    qa += ir.qa
    frames = ir.frames
    if frames is not None and decisions.roi and recipe.ir.roi is not None:
        qa.append(
            QaItem(
                QaCode.ROI_MANUAL,
                Severity.INFO,
                f"Region drawn by {decisions.roi}",
                value=recipe.ir.roi.describe(),
                stage="ir",
            )
        )
    qa.sort(key=lambda q: -q.severity)

    product = _assemble(mass.grid, {**walls, **ir.grid})
    keys = {"mass_fit": mass.key, **ir.keys}
    staged = store.stage()
    try:
        staged.write_text("recipe.resolved.toml", recipe.to_toml())
        staged.write_table(PRODUCT_1S, product, PRODUCT_1S_COLUMNS)
        staged.write_table(PRODUCT_SAMPLES, mass.samples, SAMPLE_COLUMNS)
        if frames is not None:
            staged.write_table(PRODUCT, frames, FRAMES_PRODUCT_COLUMNS)
        if ir.pixels is not None:
            staged.write_table(PRODUCT_PIXELS, ir.pixels, PIXELS_COLUMNS)
        if ir.region_maps is not None:
            staged.write_arrays(FILTER_REGION, ir.region_maps)
        _write_cavity(staged, ir)
        severity = worst(qa)
        region = (
            None
            if ir.roi is None
            else {
                "frames": frames.height if frames is not None else 0,
                "pixels": ir.summary.get("roi_pixels"),
                "native_pixels": ir.summary.get("roi_native_pixels"),
                "roi": ir.roi.model_dump(),
                "source": ir.summary.get("roi_source"),
            }
        )
        summary = {
            "run_id": run.run_id,
            **mass.summary,
            **{
                k: v
                for k, v in ir.summary.items()
                if k not in ("roi", "roi_pixels", "roi_native_pixels", "roi_source")
            },
            "worst_qa": severity.label if severity is not None else None,
            "region": region,
        }
        staged.write_json(SUMMARY, summary)
        staged.write_json("qa.json", [q.to_dict() for q in qa])
        staged.write_json(
            "provenance.json",
            provenance(
                kind=KIND_RUN,
                run=run.identity,
                bundle_path=str(run.path),
                recipe_digest=recipe.digest(),
                inputs={
                    **mass.provenance,
                    "ir": ir.facts,
                    "thermocouples": wall_facts,
                    "exposure": exposure.facts,
                    "addenda": [r.id for r in run.addenda if r.valid],
                },
                started_utc=started,
                extra={"product_keys": keys},
            ),
        )
        revision = staged.publish(
            run.identity,
            KIND_RUN,
            {
                "summary": {
                    "peak_mlr_kg_m2_s": mass.summary["peak_mlr_kg_m2_s"],
                    "peak_mlr_time_s": mass.summary["peak_mlr_time_s"],
                    "total_mass_loss_g": mass.summary["total_mass_loss_g"],
                    "peak_back_temperature_k": ir.summary.get("peak_back_temperature_k"),
                    "smoother": mass.spline.smoother,
                    "exposure_source": exposure.window.source,
                    "worst_qa": severity.label if severity is not None else None,
                    "frames": frames.height if frames is not None else None,
                    "pixels": ir.summary.get("roi_pixels"),
                    "roi": ir.roi.model_dump() if ir.roi is not None else None,
                },
                "products": keys,
                "exposure_origin_ns": mass.clock.exposure_origin_ns,
            },
        )
        say(1, 1, "Done")
        return revision
    except BaseException:
        staged.discard()
        raise


def _write_cavity(staged: Any, ir: Any) -> None:
    """The cavity bands' files, when the stage ran."""
    cavity = ir.cavity
    if cavity is None:
        return
    record: dict[str, Any] = cavity.facts()
    if cavity.ran:
        record.update({"fits": cavity.fits, "r0_scan": cavity.r0_scan})
        staged.write_arrays(CAVITY_FIT_FILE, {k: np.asarray(v) for k, v in cavity.images.items()})
    tsurr = ir.tsurr
    if tsurr is not None:
        record["tsurr"] = tsurr.facts if tsurr.ran else {"why_not": tsurr.why_not}
    staged.write_json(CAVITY_JSON, record)
    if ir.cavity_table is not None:
        staged.write_table(PRODUCT_CAVITY, ir.cavity_table, ("time_s", "covered"))
    if ir.camera_table is not None:
        staged.write_arrays(CAMERA_BAND_TABLE, band_table_arrays(ir.camera_table))
    if tsurr is not None and tsurr.table is not None:
        staged.write_table(PRODUCT_TSURR, tsurr.table, ("time_s", "covered"))


__all__ = [
    "CAMERA_BAND_TABLE",
    "CAVITY_FIT_FILE",
    "CAVITY_JSON",
    "FILTER_REGION",
    "KIND",
    "KIND_RUN",
    "PRODUCT",
    "PRODUCT_1S",
    "PRODUCT_1S_COLUMNS",
    "PRODUCT_CAVITY",
    "PRODUCT_PIXELS",
    "PRODUCT_SAMPLES",
    "PRODUCT_TSURR",
    "SUMMARY",
    "Decisions",
    "ManualRoi",
    "process_region_counts",
    "process_run",
]
