"""The IR stages: segmentation, frame counts, temperature, uncertainty.

```
setup ─► overview (variance image) ─► region ─► frame counts ─► temperature + uncertainty ─► 1 s columns
              keyed                                 keyed                 keyed (IR solution)
```

- **Setup.** Open the frames, resolve the instrument entries for the run date
  and camera, check the recording's range block against the calibration
  (``IR_CAL_RANGE_MISMATCH`` stops the temperature), and build the
  segmentation conversion: the direct-view model of the rig's segmentation
  imager on the retrieval's calibration, which makes the image the region is
  detected on.
- **Overview.** One pass over every timed frame's segmentation image: the
  float32 Welford variance image (production's ROI input) and the mean,
  maximum, time of maximum and range images. Keyed by the run, the frames and
  the segmentation conversion.
- **Region.** The drawn region, or production's detector on the variance image.
  Every pixel of it counts: there are no masks inside it.
- **Cavity bands.** The cavity under the face fitted once per run and each
  surface's radiance through the run (:mod:`capa_analyze.pipeline.cavity`).
  Keyed by the run, the frames, the stretches, the face and the rig entry. It
  changes no temperature unless the background is ``camera_bands``, the run's
  own band table built from it.
- **Frame counts.** The region's raw-signal statistics per frame, in threads.
  Keyed by the run, the frames, the region and the precision.
- **IR solution.** The production nominal of the region's mean signal and its
  uncertainty per frame (the Monte Carlo, a first-order budget, or none),
  keyed by the frame-counts key and everything the retrieval reads.
- **Pixel temperatures.** At about 2 Hz, each native pixel of the region
  (2 × 2 block means) inverted with its own ε(T) and the background at its own
  temperature; per frame their mean, standard deviation and count. Keyed by
  the run, the frames, the region and everything the retrieval reads. The
  back-face temperature is their mean (``ir.radiometry.quantity =
  "mean_pixel_temperature"``); ``"temperature_of_mean_signal"`` is
  production's, the IR solution's nominal, and skips this stage.
- **Columns.** The 1 s temperature columns, as production's splice wrote them.

Production: ``scripts/capa_ir_uncertainty/{pass1_capture,mc_sigma,
write_processed}.py`` and capa-tools ``processing/ir.py``.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from capa_analyze.bundle import Run
from capa_analyze.core.errors import (
    BundleError,
    CapaAnalyzeError,
    InstrumentError,
    JobCancelledError,
)
from capa_analyze.core.geometry import EllipseRoi
from capa_analyze.core.quality import QaCode, QaItem, Severity
from capa_analyze.instrument import CameraEntry, Instruments, Registry
from capa_analyze.instrument.models import ImageScale
from capa_analyze.ir.sources import FrameSource
from capa_analyze.methods.cavity.fit import Ties
from capa_analyze.methods.filters import FilterResult, Foil, Scene, run_filter
from capa_analyze.methods.radiometry import atmosphere, planck
from capa_analyze.methods.radiometry import background as bg
from capa_analyze.methods.radiometry.emissivity import Extraction
from capa_analyze.methods.radiometry.path import (
    DirectImager,
    mirror_object_signal,
    segmentation_image,
)
from capa_analyze.methods.radiometry.solve import solve_together
from capa_analyze.methods.roi import detect as roi_detect
from capa_analyze.methods.roi.ellipse import ellipse_mask
from capa_analyze.methods.stats.cube import block_mask, block_mean, choose_frames, decode, encode
from capa_analyze.methods.stats.frame_pass import COLUMNS as PASS_COLUMNS
from capa_analyze.methods.stats.frame_pass import PassContext, frame_stats
from capa_analyze.methods.stats.variance import Welford32
from capa_analyze.methods.uncertainty import budget as eb
from capa_analyze.methods.uncertainty import gum
from capa_analyze.methods.uncertainty import montecarlo as mc
from capa_analyze.pipeline import thermocouples as tcs
from capa_analyze.pipeline.cavity import (
    CavityResult,
    FaceFacts,
    camera_band_table,
    clean_sectors,
    counts_per_k,
    region_view,
    run_cavity,
    skipped,
    temperature_table,
)
from capa_analyze.pipeline.inputs import InputStore
from capa_analyze.pipeline.mass import MassResult
from capa_analyze.pipeline.products import (
    FRAME_COUNTS,
    IR_PIXELS,
    IR_SOLUTION,
    OVERVIEW,
    WALL_MODEL,
    ProductStore,
    array_digest,
    product_key,
)
from capa_analyze.pipeline.recipe import BackgroundRecipe, IrRecipe, Recipe, settle_background
from capa_analyze.pipeline.region_filter import effective_filter
from capa_analyze.pipeline.sources import open_ir
from capa_analyze.pipeline.tsurr import TsurrResult, run_tsurr

STAGE = "ir"
IR_VERSION = 3
"""Code version in the IR keys; raise it when a change moves any IR number."""
US = 1_000_000

Say = Callable[[int, int, str], None]
Array = NDArray[np.float64]

FRAME_COUNTS_COLUMNS = ("frame", "t_ns", "pixels_roi", *PASS_COLUMNS)
SOLUTION_COLUMNS = (
    "frame",
    "t_back_k",
    "eps",
    "t_wall_k",
    "background_k",
    "background_band_table",
    "beyond_lookup",
    "sigma_total",
    "sigma_total_no_camera",
    "sigma_camera",
    "sigma_shared",
    "sigma_emis_ind",
    "sigma_spatial",
    "sigma_reflected",
    "sigma_naive",
)
PIXEL_RATE_HZ = 2.0
"""Rate of the pixel temperatures, Hz (the research repo's image cache)."""
PIXEL_BLOCK = 2
"""Displayed pixels averaged along each side: 320 × 240 → the native 160 × 120."""
PIXELS_COLUMNS = ("frame", "t_ns", "time_s", "t_mean_pixel_k", "t_sd_pixel_k", "pixels_valid")
"""Columns of ``product_pixels.parquet`` (one row per frame of the pixel temperatures)."""

FRAMES_PRODUCT_COLUMNS = (
    "frame",
    "t_ns",
    "time_s",
    *FRAME_COUNTS_COLUMNS[2:],
    *SOLUTION_COLUMNS[1:],
    "t_mean_pixel_k",
)
"""Columns of ``product_frames.parquet`` (one row per timed frame)."""


def mean_pixel_series(
    frame: NDArray[np.int64],
    ts: Array,
    t_signal: Array,
    pixel_frame: NDArray[np.int64],
    pixel_mean: Array,
) -> Array:
    """The mean pixel temperature at every frame, from its values at about 2 Hz.

    The mean pixel temperature is known at the pixel frames; the temperature of
    the region's mean signal at every frame. Their difference (the effect of the
    foil's unevenness and of each pixel's own ε) changes slowly, so it is
    interpolated between the pixel frames, held before the first and after the
    last, and added to the signal's temperature: exact at the pixel frames, and
    between them it follows the full-rate curve through the fast rise at contact.
    Without a usable difference, the 2 Hz values are interpolated directly.

    Args:
        frame: Every timed frame, in order.
        ts: Their exposure times, s.
        t_signal: Their temperature of the region's mean signal, K.
        pixel_frame: The pixel frames (a subset of ``frame``).
        pixel_mean: Their mean pixel temperature, K.
    """
    rows = np.searchsorted(frame, pixel_frame)
    delta = pixel_mean - t_signal[rows]
    ok = np.isfinite(delta)
    if ok.sum() >= 1:
        return np.asarray(t_signal + np.interp(ts, ts[rows][ok], delta[ok]), dtype=float)
    good = np.isfinite(pixel_mean)
    out = np.full(ts.shape, np.nan)
    if good.sum() > 1:
        tp = ts[rows][good]
        inside = (ts >= tp[0]) & (ts <= tp[-1])
        out[inside] = np.interp(ts[inside], tp, pixel_mean[good])
    return out


TEMPERATURE_GRID = (
    "tc_back_1_k",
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


@dataclass
class IrResult:
    """What the IR stages produced.

    Attributes:
        grid: The 1 s temperature columns (NaN when no temperature was made).
        frames: One row per timed frame, or None.
        pixels: One row per frame of the pixel temperatures, or None.
        region_maps: The filter's region and what each step measured and removed,
            as native-pixel images, or None without a filter's steps.
        roi: The region used, or None.
        cavity: The cavity bands stage, or None when the run got that far.
        cavity_table: Its surfaces' temperatures per 1 s row, or None.
        camera_table: The run's camera-band table, or None.
        tsurr: The back boundary's T_surr (coupon runs), or None.
        keys: Product keys by kind.
        facts: Provenance.
        summary: Metrics for ``summary.json``.
        qa: Findings.
    """

    grid: dict[str, Array]
    frames: pl.DataFrame | None = None
    pixels: pl.DataFrame | None = None
    region_maps: dict[str, NDArray[Any]] | None = None
    roi: EllipseRoi | None = None
    cavity: CavityResult | None = None
    cavity_table: pl.DataFrame | None = None
    camera_table: bg.BandTable | None = None
    tsurr: TsurrResult | None = None
    keys: dict[str, str] = field(default_factory=dict)
    facts: dict[str, Any] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)
    qa: list[QaItem] = field(default_factory=list)


def _qa(code: QaCode, severity: Severity, message: str, **kw: Any) -> QaItem:
    return QaItem(code, severity, message, stage=STAGE, **kw)


def empty_grid(n: int) -> dict[str, Array]:
    """Temperature columns with no temperature: NaN, flags as production writes them."""
    nan = np.full(n, np.nan)
    out = {name: nan.copy() for name in TEMPERATURE_GRID}
    return out


def grid_interp(ts: Array, values: Array, grid: Array) -> Array:
    """Production's frame-to-grid interpolation: exposure frames with a value,
    up to the last such frame, NaN after it."""
    ok = ~np.isnan(values) & (ts >= 0.0)
    out = np.full_like(grid, np.nan, dtype=float)
    if ok.sum() > 1:
        m = grid <= ts[ok][-1]
        out[m] = np.interp(grid[m], ts[ok], values[ok])
    return out


@dataclass(frozen=True, eq=False)
class Segmentation:
    """The direct-view conversion of the image the region is detected on.

    The rig's segmentation imager on the retrieval's camera calibration. It
    makes the variance image of the automatic region and the IR workspace's
    apparent-temperature view; no number of the result is read from it.
    """

    camera: CameraEntry
    camera_digest: str
    imager: DirectImager
    offset: float
    scale: float

    def facts(self) -> dict[str, Any]:
        """Key and provenance form."""
        return {
            "calibration": self.camera.id,
            "calibration_sha256": self.camera_digest,
            "imager": {
                "emissivity": self.imager.emissivity,
                "atmosphere_k": self.imager.atmosphere_k,
                "distance_m": self.imager.distance_m,
                "relative_humidity": self.imager.relative_humidity,
                "reflected_k": self.imager.reflected_k,
                "external_optics_k": self.imager.external_optics_k,
                "external_optics_transmission": self.imager.external_optics_transmission,
            },
        }


def recipe_pins(recipe: Recipe) -> dict[str, str]:
    """The registry entries a recipe pins (``camera``, ``mirror``, ``emissivity``)."""
    r = recipe.ir.radiometry
    pins = {}
    for kind, value in (
        ("camera", r.calibration),
        ("mirror", r.mirror),
        ("emissivity", r.emissivity),
    ):
        if value != "registry":
            pins[kind] = value
    return pins


def segmentation(instruments: Instruments) -> Segmentation:
    """The segmentation conversion on the resolved camera calibration."""
    loaded = instruments.loaded("camera")
    camera = loaded.entry
    if not isinstance(camera, CameraEntry):
        raise InstrumentError(f"{loaded.id} is not a camera entry")
    si = instruments.rig.segmentation_imager
    imager = DirectImager(
        si.emissivity,
        si.atmosphere_k,
        si.distance_m,
        si.relative_humidity,
        si.reflected_k,
        si.external_optics_k,
        si.external_optics_transmission,
    )
    offset, scale = imager.coefficients(camera.response)
    return Segmentation(camera, loaded.digest, imager, offset, scale)


def overview(
    source: FrameSource,
    frames: NDArray[np.int64],
    seg: Segmentation,
    *,
    say: Say,
    cancelled: Callable[[], bool] | None,
    block: int = 256,
) -> dict[str, NDArray[Any]]:
    """Statistic images of the segmentation images of ``frames``, in order."""
    w = Welford32(source.shape)
    total = int(frames.size)
    done = 0
    for stack in source.blocks(frames, block):
        temps = segmentation_image(stack, seg.offset, seg.scale, seg.camera.response)
        w.add_stack(temps, done)
        done += len(stack)
        say(done, total, "Variance image")
        if cancelled is not None and cancelled():
            raise JobCancelledError("IR overview cancelled")
    return {
        "variance": w.variance,
        "mean": w.mean,
        "maximum": w.maximum,
        "argmax_frame": np.asarray(frames)[np.minimum(w.argmax, max(total - 1, 0))],
        "range": w.range,
    }


def frame_counts(
    source: FrameSource,
    frames: NDArray[np.int64],
    ctx: PassContext,
    *,
    threads: int,
    say: Say,
    cancelled: Callable[[], bool] | None,
    chunk: int = 512,
) -> dict[str, NDArray[Any]]:
    """The region's per-frame statistics over ``frames``, in threads."""
    total = int(frames.size)
    starts = list(range(0, total, chunk))
    parts: list[dict[str, NDArray[Any]] | None] = [None] * len(starts)

    def work(i: int) -> int:
        if cancelled is not None and cancelled():
            raise JobCancelledError("frame counts cancelled")
        sel = frames[starts[i] : starts[i] + chunk]
        stack = np.stack([source.counts(int(f)) for f in sel])
        parts[i] = frame_stats(stack, ctx)
        return len(sel)

    done = 0
    with ThreadPoolExecutor(max(1, threads)) as pool:
        for n in pool.map(work, range(len(starts))):
            done += n
            say(done, total, "Frame counts")
    keys = PASS_COLUMNS
    return {k: np.concatenate([p[k] for p in parts if p is not None]) for k in keys}


def _ts_rel(t_ns: NDArray[np.int64], span_us: tuple[int, int], anchor_us: int) -> Array:
    return ((anchor_us + np.asarray(t_ns, dtype=np.int64) // 1000) - span_us[0]).astype(
        np.float64
    ) / US


def run_ir(
    run: Run,
    recipe: Recipe,
    mass: MassResult,
    products: ProductStore | None,
    inputs: InputStore | None,
    registry: Registry,
    *,
    cache_dir: Any = None,
    threads: int = 1,
    say: Say | None = None,
    cancelled: Callable[[], bool] | None = None,
    heater_off_us: int | None = None,
) -> IrResult:
    """The IR stages for one run.

    ``heater_off_us`` is the exposure window's heater-off time (epoch
    microseconds), which a filter judges the region at; without it the last
    balance sample of the window stands in.

    Returns temperature columns of NaN, with a QA item saying why, when the run
    has no usable IR (no camera, an unqualified profile, another range block).

    Raises:
        CapaAnalyzeError: An input the recipe names is missing or inconsistent
            (a band table, a registry entry); the message names the remedy.
        JobCancelledError: ``cancelled`` returned True.
    """

    def report(done: int, total: int, message: str) -> None:
        if say is not None:
            say(done, total, message)

    grid_s = mass.grid["time_s"].to_numpy()
    n_grid = grid_s.size
    result = IrResult(grid=empty_grid(n_grid))
    ir = recipe.ir
    if not ir.temperature:
        return result

    try:
        source = open_ir(run, ir.camera, cache_dir, cancelled=cancelled)
    except (BundleError, KeyError) as exc:
        result.qa.append(
            _qa(QaCode.IR_TEMPERATURE_SKIPPED, Severity.WARNING, f"No temperature: {exc}")
        )
        return result
    try:
        return _run_with_source(
            run,
            recipe,
            mass,
            products,
            inputs,
            registry,
            source,
            result,
            threads,
            report,
            cancelled,
            heater_off_us,
        )
    finally:
        source.close()


def _run_with_source(
    run: Run,
    recipe: Recipe,
    mass: MassResult,
    products: ProductStore | None,
    inputs: InputStore | None,
    registry: Registry,
    source: FrameSource,
    result: IrResult,
    threads: int,
    report: Say,
    cancelled: Callable[[], bool] | None,
    heater_off_us: int | None = None,
) -> IrResult:
    ir = recipe.ir
    grid_s = mass.grid["time_s"].to_numpy()
    result.qa.extend(source.qa)
    if "counts" not in source.capabilities or "factory_constants" not in source.capabilities:
        result.qa.append(
            _qa(
                QaCode.IR_TEMPERATURE_SKIPPED,
                Severity.WARNING,
                "No temperature: the IR recording profile is not qualified for calibrated reads.",
            )
        )
        return result
    try:
        run.role_channel("inner_wall")
    except KeyError:
        result.qa.append(
            _qa(
                QaCode.IR_TEMPERATURE_SKIPPED,
                Severity.WARNING,
                "No temperature: the run has no inner-wall thermocouple, which the reflected "
                "background needs.",
            )
        )
        return result
    header = source.header
    serial = header.serial if header is not None else None
    run_date = run.clock.started_utc.date()
    try:
        instruments = registry.resolve(
            run_date, camera_serial=serial or None, pins=recipe_pins(recipe)
        )
        instruments.require_consistent()
        seg = segmentation(instruments)
    except InstrumentError as exc:
        raise CapaAnalyzeError(f"The instrument registry cannot serve this run: {exc}") from exc
    camera = instruments.camera
    if header is not None:
        bad = camera.matches_factory(header.factory_constants)
        if bad:
            result.qa.append(
                _qa(
                    QaCode.IR_CAL_RANGE_MISMATCH,
                    Severity.ERROR,
                    f"The IR file's factory constants ({', '.join(bad)}) differ from those of "
                    f"the calibration {camera.id}: it was recorded on another range block. "
                    "No temperature is computed.",
                )
            )
            return result
    frames = np.asarray(source.index.timed, dtype=np.int64)
    t_ns = np.asarray(source.index.t_ns[frames], dtype=np.int64)
    frames_sha = array_digest(frames, t_ns)
    base_inputs = {
        "run": run.identity.to_dict(),
        "camera": ir.camera,
        "frames_sha256": frames_sha,
        "segmentation": seg.facts(),
        "version": IR_VERSION,
    }

    # Overview and region.
    overview_key = product_key(OVERVIEW, base_inputs)
    images = products.get_arrays(OVERVIEW, overview_key) if products is not None else None
    reused = {"overview": images is not None}
    if ir.roi is None:
        if images is None:
            images = overview(source, frames, seg, say=report, cancelled=cancelled)
            if products is not None:
                products.put_arrays(OVERVIEW, overview_key, images, {"inputs": base_inputs})
        d = ir.detect
        try:
            found = roi_detect.detect(
                images["variance"],
                roi_detect.RoiSettings(
                    d.gradient_percentile,
                    d.shrink,
                    d.max_iter,
                    d.min_axis_px,
                    d.min_pixels,
                    d.blob_percentile,
                ),
            )
        except ValueError as exc:
            result.qa.append(
                _qa(
                    QaCode.IR_TEMPERATURE_SKIPPED,
                    Severity.ERROR,
                    f"No temperature: {exc}. Draw the region on the IR tab of the desktop app.",
                )
            )
            return result
        roi = found.roi
        if found.method == "blob_fallback":
            result.qa.append(
                _qa(
                    QaCode.ROI_DEGENERATE,
                    Severity.WARNING,
                    f"The ellipse fit was not usable ({found.reason}); the region is the "
                    "circle of the largest high-variance blob.",
                    value=roi.describe(),
                )
            )
        roi_source = found.method
    else:
        roi = ir.roi
        roi_source = "drawn"
    mask = ellipse_mask(source.shape, roi)
    if not mask.any():
        raise CapaAnalyzeError("The region of interest covers no pixel of the image. Redraw it.")
    result.roi = roi
    if roi_source != "drawn":
        result.qa.append(
            _qa(
                QaCode.ROI_DETECTED,
                Severity.INFO,
                f"Region found from the variance image: {roi.describe()}, {int(mask.sum())} px.",
                value=int(mask.sum()),
            )
        )

    result.keys = {OVERVIEW: overview_key} if images is not None else {}
    ts = _ts_rel(t_ns, mass.span_us, mass.anchor_us)

    # The cavity under the face, before the retrieval, whose background may use it.
    face_mm_per_px, face_facts = face_scale(
        run, instruments.rig.image_scale, back_layer=run.kind != "emissivity_slug"
    )
    depth_mm = face_facts["face_depth_mm"]
    try:
        cavity = run_cavity(
            run,
            ir.cavity,
            instruments.rig,
            instruments.digests().get("rig", {}).get("sha256", ""),
            source,
            frames,
            ts,
            mass.span_us,
            mass.anchor_us,
            roi,
            FaceFacts(None if depth_mm is None else depth_mm * 1e-3, face_facts),
            base_inputs,
            products,
            threads=threads,
            say=report,
            cancelled=cancelled,
            ties=Ties(
                counts_per_k=counts_per_k(dict(instruments.camera.response), instruments.mirror.rho)
            ),
        )
    except JobCancelledError:
        raise
    except Exception as e:
        # The stage only reports unless the background uses its bands.
        cavity = _cavity_failed(ir.radiometry.background, "the cavity fit", e)
    result.cavity = cavity
    result.qa.extend(cavity.qa)
    result.keys.update(cavity.keys)

    # The region's pixel temperatures at about 2 Hz, then the filter over them.
    retr = retrieval(
        run,
        recipe,
        mass,
        instruments,
        inputs,
        ts,
        cavity=cavity,
        region=mask,
        face_mm_per_px=face_mm_per_px,
    )
    result.cavity_table = retr.cavity_table
    result.camera_table = retr.camera_table
    result.qa.extend(retr.qa)
    spec = effective_filter(recipe)
    heater_off_s = (
        (heater_off_us - mass.span_us[0]) / US
        if heater_off_us is not None
        else (mass.span_us[1] - mass.span_us[0]) / US
    )
    judge_at_s = heater_off_s if spec.judge_at == "heater_off" else float(spec.judge_at)
    circle_native = block_mask(mask, PIXEL_BLOCK)
    pixels_facts: dict[str, Any] = {"quantity": ir.radiometry.quantity}
    cube: PixelCube | None = None
    if ir.radiometry.quantity == "mean_pixel_temperature" or spec.steps:
        cube, px_key, reused["ir_pixels"] = _pixel_cube(
            source,
            frames,
            ts,
            circle_native,
            retr,
            recipe,
            mass,
            base_inputs,
            products,
            threads,
            report,
            cancelled,
        )
        result.keys[IR_PIXELS] = px_key
        pixels_facts.update(
            {"rate_hz": PIXEL_RATE_HZ, "block": PIXEL_BLOCK, "frames": int(cube.frame.size)}
        )
    native = circle_native
    filter_facts: dict[str, Any] = {
        "name": spec.name,
        "title": spec.title,
        "sha256": spec.digest(),
        "steps": len(spec.steps),
    }
    if spec.steps:
        assert cube is not None
        mm_per_px, scale_facts = face_scale(run, instruments.rig.image_scale)
        scene, origin = filter_scene(
            cube, circle_native, roi, heater_off_s, judge_at_s, instruments, mm_per_px
        )
        filtered = run_filter(scene, spec)
        native = _place(filtered.region, origin, circle_native.shape)
        result.region_maps = _region_maps(filtered, scene, origin, circle_native)
        shares = filtered.removed_share(scene.region)
        filter_facts.update(
            {
                "heater_off_s": heater_off_s,
                "judged_at_s": judge_at_s,
                "kept_share": float(native.sum()) / max(int(circle_native.sum()), 1),
                "removed_share": shares,
                "skipped": {
                    r.spec.id: r.outcome.note
                    for r in filtered.steps
                    if r.outcome is not None and r.outcome.skipped
                },
                "switched_off": [r.spec.id for r in filtered.steps if r.outcome is None],
                "image_scale": scale_facts,
            }
        )
        for step_id, note in filter_facts["skipped"].items():
            result.qa.append(
                _qa(
                    QaCode.FILTER_STEP_SKIPPED,
                    Severity.INFO,
                    f"The {spec.title} filter's {step_id} step did not apply: {note}",
                )
            )
    region = mask & _displayed(native, mask.shape) if spec.steps else mask
    empty = not region.any()
    solve_recipe = recipe
    if empty:
        removed = ", ".join(
            f"{k} {v:.0%}" for k, v in filter_facts.get("removed_share", {}).items() if v > 0
        )
        result.qa.append(
            _qa(
                QaCode.REGION_EMPTY,
                Severity.WARNING,
                f"No temperature: the {spec.title} filter left no pixel of the region "
                f"({removed}). Adjust its steps for this run on the IR tab of the desktop app, "
                "or choose another filter in the recipe (ir.filter.name).",
            )
        )
        # The frames still describe the whole region, so the IR workspace can show the
        # run (object temperature, the filter's preview); its nominal only, no band.
        region = mask
        solve_recipe = recipe.with_settings({"ir.uncertainty.method": "none"})

    # Frame counts.
    fc_inputs = {
        **base_inputs,
        "roi": roi.model_dump(),
        "roi_mask_sha256": array_digest(region),
        "precision": ir.frames.precision,
    }
    fc_key = product_key(FRAME_COUNTS, fc_inputs)
    counts_table = products.get_table(FRAME_COUNTS, fc_key) if products is not None else None
    reused["frame_counts"] = counts_table is not None
    if counts_table is None:
        limits = (header.raw_min, header.raw_max) if header is not None else None
        ctx = PassContext(region, precision=ir.frames.precision, raw_limits=limits)
        stats = frame_counts(source, frames, ctx, threads=threads, say=report, cancelled=cancelled)
        counts_table = pl.DataFrame(
            {
                "frame": frames,
                "t_ns": t_ns,
                "pixels_roi": np.full(frames.size, int(region.sum()), dtype=np.int64),
                **stats,
            }
        ).select(FRAME_COUNTS_COLUMNS)
        if products is not None:
            products.put_table(FRAME_COUNTS, fc_key, counts_table, {"inputs": fc_inputs})
    result.keys[FRAME_COUNTS] = fc_key

    sat = int((counts_table["saturated"] > 0).sum())
    if sat:
        result.qa.append(
            _qa(
                QaCode.IR_SATURATED_PIXELS,
                Severity.WARNING,
                f"{sat} frames have ROI pixels at the camera's raw limits.",
                value=sat,
            )
        )

    # Temperature and uncertainty of the region's mean signal.
    solution, sol_facts, sol_qa, sol_key, sol_reused = _solution(
        run,
        solve_recipe,
        mass,
        retr,
        products,
        counts_table,
        fc_key,
        threads,
        report,
        cancelled,
    )
    result.qa.extend(sol_qa)
    result.keys[IR_SOLUTION] = sol_key
    reused["ir_solution"] = sol_reused

    # The back-face temperature is the mean of the region's pixel temperatures.
    if ir.radiometry.quantity == "mean_pixel_temperature" and not empty:
        assert cube is not None
        result.pixels = cube.region_table(native, t_ns[np.searchsorted(frames, cube.frame)])

    joined = counts_table.join(solution, on="frame", how="left")
    if result.pixels is not None:
        t_pixel = mean_pixel_series(
            frames,
            ts,
            joined["t_back_k"].to_numpy().astype(float),
            result.pixels["frame"].to_numpy(),
            result.pixels["t_mean_pixel_k"].to_numpy(),
        )
    else:
        t_pixel = np.full(ts.shape, np.nan)
    frames_table = joined.with_columns(
        pl.Series("time_s", ts), pl.Series("t_mean_pixel_k", t_pixel)
    ).select(FRAMES_PRODUCT_COLUMNS)
    result.frames = frames_table
    record_end_s = judge_at_s if spec.steps and judge_at_s < heater_off_s - 1.0 else None
    result.grid = _grid(frames_table, ts, grid_s, result.pixels, record_end_s)
    if empty:
        result.grid = empty_grid(grid_s.size)
    tc = result.grid["tc_back_1_k"]
    finite = np.isfinite(tc)
    result.summary = {
        "peak_back_temperature_k": float(np.nanmax(tc)) if finite.any() else None,
        "peak_back_temperature_time_s": float(grid_s[int(np.nanargmax(tc))])
        if finite.any()
        else None,
        "median_tc_sigma_k": float(np.nanmedian(result.grid["tc_back_1_sigma_k"]))
        if np.isfinite(result.grid["tc_back_1_sigma_k"]).any()
        else None,
        "roi": roi.model_dump(),
        "roi_pixels": 0 if empty else int(region.sum()),
        "roi_native_pixels": int(native.sum()),
        "roi_source": roi_source,
        "back_temperature_quantity": ir.radiometry.quantity,
        "filter": filter_facts,
    }
    result.tsurr = _tsurr(
        result, run, ir, region, face_mm_per_px, grid_s, retr, products, threads, empty, cancelled
    )
    if result.tsurr is not None:
        result.qa.extend(result.tsurr.qa)
        if result.tsurr.ran:
            result.keys[WALL_MODEL] = str(result.tsurr.facts.get("key"))
    result.facts = {
        "ir_file": run.camera(ir.camera).container_rel,
        "frames_physical": source.index.n_physical,
        "frames_used": int(frames.size),
        "instruments": instruments.to_dict(),
        "segmentation": seg.facts(),
        "roi_source": roi_source,
        "filter": filter_facts,
        "pixels": pixels_facts,
        "reused": reused,
        "cavity": cavity.facts(),
        **sol_facts,
    }
    return result


def _grid(
    frames: pl.DataFrame,
    ts: Array,
    grid_s: Array,
    pixels: pl.DataFrame | None,
    record_end_s: float | None = None,
) -> dict[str, Array]:
    """The 1 s columns, as production's splice wrote them.

    The back-face temperature is the mean pixel temperature at every frame
    (:func:`mean_pixel_series`) when there are pixel temperatures, else the
    temperature of the region's mean signal (production's); its spread is the
    pixel temperatures' standard deviation. A filter judged before the heater
    moved (the coupon lifted off first) ends the record there: the temperature
    columns are NaN after ``record_end_s``.
    """
    if pixels is not None:
        tp = pixels["time_s"].to_numpy()
        out = {
            "tc_back_1_k": grid_interp(ts, frames["t_mean_pixel_k"].to_numpy(), grid_s),
            "tc_back_1_spread_k": grid_interp(tp, pixels["t_sd_pixel_k"].to_numpy(), grid_s),
        }
    else:
        out = {
            "tc_back_1_k": grid_interp(ts, frames["t_back_k"].to_numpy().astype(float), grid_s),
            "tc_back_1_spread_k": np.full(grid_s.shape, np.nan),
        }
    for col, name in (
        ("sigma_total", "tc_back_1_sigma_k"),
        ("sigma_shared", "tc_sigma_shared_k"),
        ("sigma_emis_ind", "tc_sigma_emis_ind_k"),
        ("sigma_spatial", "tc_sigma_spatial_k"),
        ("sigma_reflected", "tc_sigma_reflected_k"),
        ("sigma_naive", "tc_sigma_naive_k"),
        ("sigma_camera", "tc_sigma_camera_k"),
    ):
        out[name] = grid_interp(ts, frames[col].to_numpy().astype(float), grid_s)
    beyond = grid_interp(ts, frames["beyond_lookup"].cast(pl.Float64).to_numpy(), grid_s)
    out["tc_beyond_eps_lookup"] = np.where(np.isnan(beyond), 0.0, (beyond > 0).astype(float))
    unmeasured = 1.0 - frames["background_band_table"].cast(pl.Float64).fill_null(0.0).to_numpy()
    unm = grid_interp(ts, unmeasured, grid_s)
    out["tc_ambient_unmeasured"] = np.where(np.isnan(unm), 1.0, (unm > 0).astype(float))
    if record_end_s is not None:
        after = grid_s > record_end_s
        for name in out:
            if name.endswith("_k"):
                out[name] = np.where(after, np.nan, out[name])
    return out


def _atmosphere(
    run: Run, recipe: Recipe, wall: tcs.WallRecord, instruments: Instruments
) -> tuple[mc.Atmosphere, str, list[QaItem]]:
    a = recipe.ir.radiometry.atmosphere
    qa: list[QaItem] = []
    rig = instruments.rig.optical_path
    if a.source == "manual":
        if a.t_atm_k is None or a.rh_percent is None:
            raise CapaAnalyzeError(
                "The recipe asks for manual atmosphere values but does not give t_atm_k and "
                "rh_percent."
            )
        t_mirr = a.t_mirr_k if a.t_mirr_k is not None else a.t_atm_k
        return (
            mc.Atmosphere(
                a.t_atm_k,
                t_mirr,
                a.rh_percent,
                a.sigma_t_atm_k,
                a.sigma_t_mirr_k,
                a.sigma_rh_percent,
            ),
            "manual",
            qa,
        )
    if a.source == "bundle_sensors":
        air = tcs.room_air(run, a.window)
        if air is not None:
            return (
                mc.Atmosphere(
                    air.t_k,
                    air.t_k,
                    air.rh_percent,
                    a.sigma_t_atm_k,
                    a.sigma_t_mirr_k,
                    a.sigma_rh_percent,
                ),
                "bundle_sensors",
                qa,
            )
        qa.append(
            _qa(
                QaCode.ATMOSPHERE_FALLBACK,
                Severity.WARNING,
                f"No room-sensor readings over the {a.window!r} window; the air and mirror "
                "temperature come from the inner wall over the first 10 s of exposure.",
            )
        )
    early = wall.t_s <= 10.0
    if early.any():
        raw = float(np.mean(wall.inner_k[early]))
        t_wall = float(
            tcs.correct(np.array([raw]), "inner_wall", wall.mode, instruments.thermocouples)[0]
        )
    else:
        t_wall = rig.t_atm_k_default
    return (
        mc.Atmosphere(
            t_wall,
            t_wall,
            rig.rh_percent_default,
            a.sigma_t_atm_k,
            a.sigma_t_mirr_k,
            a.sigma_rh_percent,
        ),
        "wall",
        qa,
    )


@dataclass
class Retrieval:
    """Everything the temperature retrieval reads for one run.

    Shared by the region's nominal and Monte Carlo (:func:`_solution`) and by the
    pixel temperatures (:func:`pixel_temperatures`), so the two read the same
    wall, atmosphere, emissivity curve and background.

    Attributes:
        instruments: The registry entries.
        wall: The inner wall over the exposure window.
        atmo: Air and mirror temperature and humidity.
        atmo_source: Where the atmosphere came from.
        ex: The emissivity extraction.
        curve_budget: The emissivity curve and its uncertainty.
        background: The settled background settings.
        table: The band table, for a band-table background.
        table_facts: The background's provenance.
        sigma_band: 1 sigma common offset of the camera-read bands, K.
        qa: What setting it up noticed.
        cavity_table: The cavity bands' temperatures per row, when the stage ran.
        camera_table: The run's camera-band table, when the stage ran.
    """

    instruments: Instruments
    wall: tcs.WallRecord
    atmo: mc.Atmosphere
    atmo_source: str
    ex: Extraction
    curve_budget: eb.CurveBudget
    background: Any
    table: bg.BandTable | None
    table_facts: dict[str, Any]
    sigma_band: float
    qa: list[QaItem]
    cavity_table: pl.DataFrame | None = None
    camera_table: bg.BandTable | None = None
    band_kinds: tuple[str, ...] = ()

    @property
    def response(self) -> dict[str, float]:
        """The camera response constants."""
        return dict(self.instruments.camera.response)

    def t_wall(self, ts: Array) -> Array:
        """The corrected inner wall at exposure times ``ts``, K."""
        raw = np.interp(ts, self.wall.t_s, self.wall.inner_k)
        return tcs.correct(raw, "inner_wall", self.wall.mode, self.instruments.thermocouples)

    def provider(self, ts: Array) -> bg.BackgroundProvider | None:
        """The background for values at exposure times ``ts`` (None: the wall itself)."""
        ft = self.instruments.rig.fraction_table
        n = int(np.size(ts))
        fraction = bg.FractionTableBackground(
            ft.t_sample_c, ft.insulation, ft.sample_holder, ft.view_factors, n
        )
        b = self.background
        if b.provider in ("band_table", "camera_bands"):
            assert self.table is not None
            return bg.BandTableBackground(self.table, ts, fraction)
        if b.provider == "fraction_table":
            return fraction
        if b.provider == "channel":
            return None
        return bg.ConstantBackground(float(b.constant_k), n)

    def key_inputs(self, mass: MassResult) -> dict[str, Any]:
        """What the retrieval reads, for product keys (a camera-band table's shifts
        only when the draws take them)."""
        out: dict[str, Any] = {
            "instruments": self.instruments.digests(),
            "atmosphere": {"source": self.atmo_source, **dataclasses.asdict(self.atmo)},
            "wall_sha256": array_digest(self.wall.t_s, self.wall.inner_k),
            **(
                {"per_row_coverage": True}
                if self.background.provider == "band_table"
                and self.table is not None
                and self.table.per_row
                else {}
            ),
            "timing_mode": self.wall.mode,
            "span_us": list(mass.span_us),
            "anchor_us": mass.anchor_us,
            "background": {**self.background.model_dump(), "table": self.table_facts.get("table")},
        }
        if self.band_kinds:
            assert self.table is not None and self.table.shifts is not None
            out["band_shifts"] = {
                "kinds": list(self.band_kinds),
                "names": list(self.table.shift_names),
                "sha256": array_digest(self.table.shifts),
            }
        return out

    def solve(self, signal: Array, ts: Array, t_wall: Array, *, tol: float, max_iter: int) -> Array:
        """Object temperature of each value of ``signal`` with its own ε(T), K.

        Args:
            signal: Raw counts, ``(frames, pixels)``.
            ts: Exposure time of each frame, s.
            t_wall: Corrected inner wall of each frame, K.
            tol: The ε(T) loop stops when the largest change is under this.
            max_iter: Rounds at most.

        Returns:
            Temperature, ``(frames, pixels)``; NaN where the inversion has no answer.
        """
        m, n = signal.shape
        a = self.atmo
        response = self.response
        tw = np.repeat(np.asarray(t_wall, dtype=float), n)
        model = self.provider(np.repeat(np.asarray(ts, dtype=float), n))
        background = None
        if model is not None:

            def background(t: Array) -> Array:
                return model(t, tw, response, a.t_mirr_k)

        tau = atmosphere.mirror_segment_transmission(
            self.instruments.rig.optical_path.distance_m, a.rh_percent, a.t_atm_k, response
        )
        t, _ = solve_together(
            np.asarray(signal, dtype=float).ravel(),
            tw,
            response,
            self.instruments.mirror.rho,
            tau,
            self.curve_budget.t_k,
            self.ex.curve.eps,
            a.t_atm_k,
            a.t_mirr_k,
            background,
            tol=tol,
            max_iter=max_iter,
        )
        return t.reshape(m, n)


def _tsurr(
    result: IrResult,
    run: Run,
    ir: IrRecipe,
    region: NDArray[np.bool_],
    face_mm_per_px: float,
    grid_s: Array,
    retr: Retrieval,
    products: ProductStore | None,
    threads: int,
    empty: bool,
    cancelled: Callable[[], bool] | None,
) -> TsurrResult | None:
    """The back boundary's T_surr on a coupon run whose cavity bands are there; a
    failure inside it is a warning (it moves no temperature of the run)."""
    cavity = result.cavity
    if (
        not ir.cavity.tsurr
        or empty
        or cavity is None
        or not cavity.ran
        or cavity.geometry is None
        or cavity.settings.get("kind") != "pyrolysis_test"
        or result.cavity_table is None
        or result.camera_table is None
    ):
        return None
    try:
        if cavity.blocking:
            return TsurrResult(False, camera_bands_refusal(cavity))
        if cavity.geometry.r_anchor is None:
            return TsurrResult(
                False, "the coupon wall model needs an anchor ring in the cavity geometry"
            )
        weights, _, _ = region_view(cavity, region, face_mm_per_px)
        curve = retr.ex.curve
        return run_tsurr(
            cavity,
            result.cavity_table,
            result.camera_table,
            weights,
            grid_s,
            result.grid["tc_back_1_k"],
            (np.asarray(curve.t_k, dtype=float), np.asarray(curve.eps, dtype=float)),
            retr.response,
            products,
            insulation=str(run.manifest.sample.extra.get("insulation", ""))
            if run.manifest.sample
            else "",
            threads=threads,
            cancelled=cancelled,
        )
    except JobCancelledError:
        raise
    except Exception as e:
        why = f"the back boundary's T_surr failed ({type(e).__name__}: {e})"
        out = TsurrResult(False, why)
        out.qa.append(
            _qa(
                QaCode.CAVITY_SKIPPED,
                Severity.WARNING,
                f"The cavity bands stage did not finish: {why}. The run's temperatures do not "
                "use it.",
            )
        )
        return out


def _cavity_failed(background: BackgroundRecipe, part: str, error: Exception) -> CavityResult:
    """A failure inside the cavity bands stage: it stops processing when the background
    is camera bands named to stop on refusal, and is a warning otherwise (the stage
    then only reports, and ``auto`` falls back to the fraction table)."""
    why = f"{part} failed ({type(error).__name__}: {error})"
    if background.provider == "camera_bands" and background.refused == "stop":
        raise CapaAnalyzeError(
            f"The background is camera bands, but {why}. Choose another background for "
            "this run (ir.radiometry.background.provider), or fix what that names."
        ) from error
    return skipped(
        f"The cavity bands stage did not finish: {why}. The run's temperatures do not use it.",
        QaCode.CAVITY_SKIPPED,
        Severity.WARNING,
    )


def _camera_bands(
    run: Run,
    ir: IrRecipe,
    instruments: Instruments,
    atmo: mc.Atmosphere,
    wall: tcs.WallRecord,
    cavity: CavityResult,
    region: NDArray[np.bool_] | None,
    face_mm_per_px: float | None,
) -> tuple[pl.DataFrame, bg.BandTable, dict[str, Any]]:
    """The run's cavity temperature table and its camera-band table."""
    assert cavity.series is not None and region is not None and face_mm_per_px is not None
    to_k = radiosity_converter(instruments, atmo)
    assert cavity.setup is not None
    cavity_table = temperature_table(
        cavity.series,
        ir.cavity.wall,
        to_k,
        clean_sectors(cavity.setup),
        wall_low_k=float(cavity.shift_inputs.get("wall_reading", {}).get("sigma", 0.0)),
    )
    weights, names, view = region_view(cavity, region, face_mm_per_px)
    t_rows = cavity_table["time_s"].to_numpy().astype(float)
    t_wall_rows = tcs.correct(
        np.interp(t_rows, wall.t_s, wall.inner_k),
        "inner_wall",
        wall.mode,
        instruments.thermocouples,
    )
    camera_facts: dict[str, Any] = {
        "run": run.run_id,
        "source": "camera bands",
        "receiver": view["receiver"],
        "view": view,
        "wall": ir.cavity.wall,
        "open_end_k": atmo.t_mirr_k,
        "keys": dict(cavity.keys),
    }
    camera_table = camera_band_table(
        cavity_table, names, weights, ir.cavity.wall, t_wall_rows, atmo.t_mirr_k, camera_facts
    )
    blend = bg.band_blend(
        camera_table.t_band_k,
        camera_table.weights,
        camera_table.camera,
        camera_table.tube,
        dict(instruments.camera.response),
    )
    cavity_table = cavity_table.with_columns(
        pl.Series("camera_background_k", np.where(camera_table.covered, blend, np.nan))
    )
    return cavity_table, camera_table, camera_facts


def retrieval(
    run: Run,
    recipe: Recipe,
    mass: MassResult,
    instruments: Instruments,
    inputs: InputStore | None,
    ts_all: Array,
    *,
    cavity: CavityResult | None = None,
    region: NDArray[np.bool_] | None = None,
    face_mm_per_px: float | None = None,
) -> Retrieval:
    """Set up the retrieval of a run: wall, atmosphere, emissivity curve, background.

    Args:
        run: The run.
        recipe: Its recipe (an ``auto`` background not settled is settled here).
        mass: The mass stage (its exposure window).
        instruments: The registry entries.
        inputs: The run's imported inputs (band tables), or None.
        ts_all: Exposure time of every timed frame, for the background's coverage.
        cavity: The cavity bands stage, whose camera-band table is built whenever
            it ran and used when the background is ``camera_bands``.
        region: The region the pixel temperatures start from (the camera-band
            table's receiver).
        face_mm_per_px: A displayed pixel's size on the face, mm.

    Raises:
        CapaAnalyzeError: A band table without a project, a constant background
            without its value, or camera bands the cavity stage could not give.
    """
    ir = recipe.ir
    rad = ir.radiometry
    qa: list[QaItem] = []
    wall = tcs.wall_record(run, mass.span_us, mass.anchor_us)
    qa.extend(wall.qa)
    atmo, atmo_source, atmo_qa = _atmosphere(run, recipe, wall, instruments)
    qa.extend(atmo_qa)

    camera = instruments.camera
    response = dict(camera.response)
    rows = instruments.paint_rows
    floor = instruments.rig.optical_path.t_amb_k_default + rad.lookup_floor_delta_k
    ex = Extraction(
        t_tc_k=rows.t_tc_k,
        s_tot=rows.s_tot,
        eps=rows.eps,
        eps_1sigma=rows.eps_1sigma,
        t_amb_eff_k=rows.t_amb_eff_k,
        t_atm_k=rows.t_atm_k,
        t_mirror_k=rows.t_mirror_k,
        floor_k=floor,
        rh_percent=instruments.emissivity.rh_percent,
        distance_m=instruments.emissivity.distance_m,
        response=response,
        rho=instruments.mirror.rho,
    )
    curve_budget = eb.partition(
        ex,
        eb.components(
            ex,
            response,
            camera.fitted,
            camera.covariance_matrix(),
            instruments.mirror.sigma_rho,
            eb.ReflectedSigmas(),
        ),
    )

    # The run's own camera-band table, whenever the cavity stage ran.
    cavity_table: pl.DataFrame | None = None
    camera_table: bg.BandTable | None = None
    camera_facts: dict[str, Any] = {}
    if cavity is not None and cavity.ran and cavity.series is not None:
        try:
            cavity_table, camera_table, camera_facts = _camera_bands(
                run, ir, instruments, atmo, wall, cavity, region, face_mm_per_px
            )
        except Exception as e:
            # As for the fit: a failure stops only a camera-band background.
            failed = _cavity_failed(rad.background, "the camera-band table", e)
            qa.extend(failed.qa)
            cavity_table, camera_table, camera_facts = None, None, {}

    # Background (an ``auto`` one not settled by the caller is settled here).
    b = rad.background
    if b.provider == "auto":
        refs = [] if inputs is None else [i.ref for i in inputs.list()]
        b = settle_background(recipe, refs).ir.radiometry.background
    table_facts: dict[str, Any] = {"provider": b.provider}
    if b.provider == "camera_bands" and (camera_table is None or cavity is None or cavity.blocking):
        if b.refused == "stop":
            raise CapaAnalyzeError(camera_bands_refusal(cavity))
        why, remedy = camera_bands_reason(cavity)
        broke = cavity is not None and (
            cavity.ran or any(q.severity == Severity.WARNING for q in cavity.qa)
        )
        qa.append(
            _qa(
                QaCode.CAMERA_BANDS_REFUSED,
                Severity.WARNING if broke else Severity.INFO,
                f"The camera bands cannot give this run's background ({why}), so the fraction "
                "table does. To use camera bands, " + remedy + "; to keep the fraction table, "
                'set ir.radiometry.background.provider = "fraction_table".',
            )
        )
        table_facts.update({"provider": "fraction_table", "camera_bands_refused": why})
        b = b.model_copy(update={"provider": "fraction_table"})
    table: bg.BandTable | None = None
    sigma_band = 0.0
    band_kinds: tuple[str, ...] = ()
    if b.provider == "band_table":
        if inputs is None:
            raise CapaAnalyzeError(
                "The recipe uses a band table, which needs a project. Process the run in a "
                "project, or choose the fraction-table background."
            )
        stored, table = inputs.band_table(b.table)
        sigma_band = b.sigma_band_k
        table_facts.update(
            {
                "table": stored.ref,
                "receiver": table.meta.get("receiver"),
                "view_factors": table.group_view(),
            }
        )
        if ir.roi is not None:
            qa.append(
                _qa(
                    QaCode.BACKGROUND_RECEIVER_DIFFERS,
                    Severity.WARNING,
                    "The band table's view factors were traced for the region of the run "
                    "that made it; this run uses a drawn region. Check that they are the same "
                    f"(the table says: {table.meta.get('receiver', 'no receiver recorded')}).",
                )
            )
        covered = table.on(ts_all)[2]
        unc = int((~covered & (ts_all >= 0)).sum())
        if unc:
            qa.append(
                _qa(
                    QaCode.BACKGROUND_FALLBACK_FRAMES,
                    Severity.INFO,
                    f"{unc} exposure frames lie outside the band table and use the fraction table.",
                    value=unc,
                )
            )
    elif b.provider == "camera_bands":
        assert camera_table is not None and cavity is not None
        table = camera_table
        if ir.cavity.uncertainty == "geometry" and table.shifts is not None:
            band_kinds = table.shift_kinds
            table_facts["uncertainty"] = {
                name: cavity.shift_inputs.get(name, {}) for name in table.shift_names
            }
        else:
            sigma_band = b.sigma_band_k
        table_facts.update(
            {
                "table": "camera_bands:"
                + array_digest(table.t_s, table.t_band_k, table.weights, table.covered),
                "series": cavity.keys.get("cavity_series"),
                "receiver": camera_facts["receiver"],
                "view_factors": table.group_view(),
                "view": camera_facts["view"],
            }
        )
        covered = table.on(ts_all)[2]
        unc = int((~covered & (ts_all >= 0)).sum())
        if unc:
            qa.append(
                _qa(
                    QaCode.BACKGROUND_FALLBACK_FRAMES,
                    Severity.INFO,
                    f"{unc} exposure frames lie outside the camera bands' covered rows and use "
                    "the fraction table.",
                    value=unc,
                )
            )
    elif b.provider == "fraction_table":
        qa.append(
            _qa(
                QaCode.BACKGROUND_UNMEASURED,
                Severity.INFO,
                "The reflected background comes from the fraction table; every row is marked "
                "ambient unmeasured.",
            )
        )
    elif b.provider == "constant" and b.constant_k is None:
        raise CapaAnalyzeError("The constant background needs ir.radiometry.background.constant_k.")
    return Retrieval(
        instruments,
        wall,
        atmo,
        atmo_source,
        ex,
        curve_budget,
        b,
        table,
        table_facts,
        sigma_band,
        qa,
        cavity_table,
        camera_table,
        band_kinds,
    )


def radiosity_converter(instruments: Instruments, atmo: mc.Atmosphere) -> Callable[[Array], Array]:
    """Counts to radiosity temperature (emissivity 1), K, through the run's mirror and
    air: a cavity surface as the camera reads it."""
    response = dict(instruments.camera.response)
    rho = instruments.mirror.rho
    tau = atmosphere.mirror_segment_transmission(
        instruments.rig.optical_path.distance_m, atmo.rh_percent, atmo.t_atm_k, response
    )
    s_atm = float(planck.signal(atmo.t_atm_k, response))
    s_mirr = float(planck.signal(atmo.t_mirr_k, response))

    def to_k(counts: Array) -> Array:
        s_obj = mirror_object_signal(np.asarray(counts, float), s_atm, s_mirr, 0.0, rho, 1.0, tau)
        with np.errstate(invalid="ignore"):
            return np.asarray(planck.temperature(s_obj, response), dtype=float)

    return to_k


def camera_bands_reason(cavity: CavityResult | None) -> tuple[str, str]:
    """Why a run's camera bands cannot be used, and what would let them be."""
    if cavity is None or not cavity.ran:
        why = (cavity.why_not if cavity is not None else None) or "The cavity stage did not run."
        return f"the cavity stage did not run: {why.rstrip('.')}", "fix what that names"
    if not cavity.blocking:
        return (
            "its camera-band table could not be made (see the cavity stage's warning)",
            "fix what that names",
        )
    failed = cavity.blocking[0]
    if failed.name == "holder_edge":
        h = cavity.holder
        return (
            f"the holder edge reads {h['radius_px']:.2f} px against the rig entry's "
            f"{h['expected_px']:.2f} ± {failed.limit:.2f}, further off than the camera's small "
            "moves between sessions: the run was probably on another setup",
            "re-measure the camera facts on a target run",
        )
    return (
        "the cavity fit did not run to its end (the residual's minimum is "
        f"{failed.value:.3f} px from the fitted opening)",
        "fit another stretch (ir.cavity.fit_window)",
    )


def camera_bands_refusal(cavity: CavityResult | None) -> str:
    """Why the camera-band background cannot be used for a run, with the remedy."""
    why, remedy = camera_bands_reason(cavity)
    return (
        f"The background is camera bands, but {why}. Choose another background for this run "
        f"(ir.radiometry.background.provider), or {remedy}."
    )


def _solution(
    run: Run,
    recipe: Recipe,
    mass: MassResult,
    retr: Retrieval,
    products: ProductStore | None,
    counts: pl.DataFrame,
    fc_key: str,
    threads: int,
    report: Say,
    cancelled: Callable[[], bool] | None,
) -> tuple[pl.DataFrame, dict[str, Any], list[QaItem], str, bool]:
    """The nominal and uncertainty of the region's mean signal, per frame."""
    ir = recipe.ir
    rad = ir.radiometry
    qa: list[QaItem] = []
    instruments = retr.instruments
    s_mean = counts["mean_roi"].to_numpy().astype(float)
    s_sd = counts["sd_roi"].to_numpy().astype(float)
    n_px = counts["pixels_roi"].to_numpy()
    valid = ~np.isnan(s_mean) & (n_px > 0)
    t_ns = counts["t_ns"].to_numpy()
    ts_all = _ts_rel(t_ns, mass.span_us, mass.anchor_us)
    ts = ts_all[valid]
    t_wall = retr.t_wall(ts)
    atmo = retr.atmo
    camera = instruments.camera
    response = retr.response
    n_valid = int(valid.sum())
    covered_all = (
        retr.table.on(ts_all)[2] if retr.table is not None else np.zeros(ts_all.size, dtype=bool)
    )

    def factory() -> bg.BackgroundProvider | None:
        return retr.provider(ts)

    unc_settings = ir.uncertainty
    sem_n = np.maximum(n_px, 1).astype(float)
    if unc_settings.spatial_pixels == "native":
        sem_n = np.maximum(sem_n / 4.0, 1.0)
    inp = mc.McInputs(
        s_raw=s_mean[valid],
        sem=(s_sd / np.sqrt(sem_n))[valid],
        t_wall_k=t_wall,
        response=response,
        fitted=camera.fitted,
        covariance=camera.covariance_matrix(),
        rho=instruments.mirror.rho,
        sigma_rho=instruments.mirror.sigma_rho,
        distance_m=instruments.rig.optical_path.distance_m,
        sigma_distance_fraction=unc_settings.sigma_distance_fraction,
        atmosphere=atmo,
        extraction=retr.ex,
        budget=retr.curve_budget,
        background=factory,
        sigma_band_k=retr.sigma_band,
        band_kinds=retr.band_kinds,
        lack_of_fit_k=camera.rms_kelvin if unc_settings.lack_of_fit else 0.0,
        camera_state=unc_settings.camera_state,
        eps_tol=rad.eps_tol,
        eps_max_iter=rad.eps_max_iter,
    )

    sol_inputs = {
        "frame_counts": fc_key,
        **retr.key_inputs(mass),
        "radiometry": rad.model_dump(exclude={"atmosphere", "background", "quantity"}),
        "uncertainty": unc_settings.model_dump(),
        "run_id": run.run_id,
        "version": IR_VERSION,
    }
    key = product_key(IR_SOLUTION, sol_inputs)
    cached = products.get_table(IR_SOLUTION, key) if products is not None else None
    ex = retr.ex
    facts: dict[str, Any] = {
        "atmosphere": sol_inputs["atmosphere"],
        "background": retr.table_facts,
        "lookup": {
            "entry": instruments.emissivity.id,
            "t_min_k": float(ex.curve.t_k[0]),
            "t_max_k": float(ex.curve.t_k[-1]),
            "bins": int(ex.curve.t_k.size),
        },
        "uncertainty": unc_settings.model_dump(),
        "thermocouples": tcs.facts(retr.wall, instruments.thermocouples),
        "frames_valid": n_valid,
    }
    if cached is not None:
        return cached, facts, qa, key, True

    method = unc_settings.method
    n_all = ts_all.size

    def full(vec: Array, fill: float = np.nan) -> Array:
        out = np.full(n_all, fill)
        out[valid] = vec
        return out

    if n_valid == 0:
        cols = {c: np.full(n_all, np.nan) for c in SOLUTION_COLUMNS[1:]}
        cols["beyond_lookup"] = np.zeros(n_all, dtype=bool)
        cols["background_band_table"] = covered_all
    else:
        if method == "montecarlo":
            res = mc.run(
                inp,
                unc_settings.draws,
                mc.run_seed(unc_settings.seed, run.run_id),
                threads=threads,
                progress=lambda d, t: report(d, t, "Monte Carlo"),
                cancelled=cancelled,
            )
        elif method == "gum":
            res = gum.run(inp)
        else:
            t_nom, eps_nom = mc.nominal(inp)
            nan = np.full(t_nom.shape, np.nan)
            curve_t = retr.curve_budget.t_k
            res = mc.McResult(
                t_nom,
                eps_nom,
                nan,
                nan,
                nan,
                nan,
                nan,
                nan,
                nan,
                nan,
                np.asarray((t_nom > curve_t[-1]) | (t_nom < curve_t[0]), dtype=np.bool_),
                nan,
            )
        model = factory()
        if model is not None:
            background_k = model(res.t_nom, t_wall, response, atmo.t_mirr_k)
        else:
            background_k = t_wall
        cols = {
            "t_back_k": full(res.t_nom),
            "eps": full(res.eps_nom),
            "t_wall_k": full(t_wall),
            "background_k": full(np.asarray(background_k, dtype=float)),
            "background_band_table": covered_all,
            "beyond_lookup": full(res.beyond_lookup.astype(float), 0.0) > 0.5,
            "sigma_total": full(res.sigma_total),
            "sigma_total_no_camera": full(res.sigma_total_no_camera),
            "sigma_camera": full(res.sigma_camera),
            "sigma_shared": full(res.sigma_shared),
            "sigma_emis_ind": full(res.sigma_emis_ind),
            "sigma_spatial": full(res.sigma_spatial),
            "sigma_reflected": full(res.sigma_reflected),
            "sigma_naive": full(res.sigma_naive),
        }
        beyond = int(res.beyond_lookup[ts >= 0].sum())
        if beyond:
            qa.append(
                _qa(
                    QaCode.EPS_OUTSIDE_LOOKUP,
                    Severity.INFO,
                    f"{beyond} exposure frames lie outside the emissivity lookup "
                    f"({ex.curve.t_k[0]:.0f} to {ex.curve.t_k[-1]:.0f} K); they are flagged.",
                    value=beyond,
                )
            )
    solution = pl.DataFrame({"frame": counts["frame"], **cols}).select(SOLUTION_COLUMNS)
    if products is not None:
        products.put_table(IR_SOLUTION, key, solution, {"inputs": sol_inputs, "facts": facts})
    return solution, facts, qa, key, False


def pixel_temperatures(
    source: FrameSource,
    frames: NDArray[np.int64],
    ts: Array,
    pixels: tuple[NDArray[np.intp], NDArray[np.intp]],
    retr: Retrieval,
    *,
    tol: float,
    max_iter: int,
    threads: int,
    say: Say,
    cancelled: Callable[[], bool] | None,
    chunk: int = 32,
) -> Array:
    """Object temperature of each native pixel of the region in ``frames``, K.

    Each frame is block-averaged 2 × 2 (the camera's native pixels) and each
    pixel inverted through the mirror path with its own ε(T) and the background
    at its own temperature, as the research repo's pixel retrieval does.

    Args:
        source: The IR frames.
        frames: Physical frame numbers.
        ts: Their exposure times, s.
        pixels: Row and column of each native pixel.
        retr: The run's retrieval.
        tol: The ε(T) loop's tolerance.
        max_iter: Its rounds at most.
        threads: Worker threads.
        say: Progress.
        cancelled: Stop when it returns True.
        chunk: Frames per piece of work.

    Returns:
        ``(frames, pixels)``, NaN where the inversion has no answer.
    """
    py, px = pixels
    total = int(frames.size)
    out = np.full((total, py.size), np.nan)
    t_wall = retr.t_wall(ts)
    starts = list(range(0, total, chunk))

    def work(start: int) -> int:
        if cancelled is not None and cancelled():
            raise JobCancelledError("pixel temperatures cancelled")
        sel = slice(start, start + chunk)
        stack = np.stack([source.counts(int(f)) for f in frames[sel]])
        signal = block_mean(stack, PIXEL_BLOCK)[:, py, px]
        out[sel] = retr.solve(signal, ts[sel], t_wall[sel], tol=tol, max_iter=max_iter)
        return int(signal.shape[0])

    done = 0
    with ThreadPoolExecutor(max(1, threads)) as pool:
        for n in pool.map(work, starts):
            done += n
            say(done, total, "Pixel temperatures")
    return out


@dataclass(frozen=True)
class PixelCube:
    """The region's native pixel temperatures at about 2 Hz.

    Attributes:
        frame: Physical frame of each image.
        time_s: Its exposure time, s.
        pixels: Row and column of each native pixel, ``(n, 2)``.
        steps: Temperatures ``(frames, pixels)`` in the compact code
            (:func:`capa_analyze.methods.stats.cube.decode`).
    """

    frame: NDArray[np.int64]
    time_s: Array
    pixels: NDArray[np.int16]
    steps: NDArray[np.uint16]

    def kelvin(self, select: NDArray[np.bool_] | None = None) -> NDArray[np.float32]:
        """Temperatures ``(frames, pixels)``, K; only the pixels ``select`` keeps."""
        steps = self.steps if select is None else self.steps[:, select]
        return decode(steps)

    def region_table(self, native: NDArray[np.bool_], t_ns: NDArray[np.int64]) -> pl.DataFrame:
        """Mean, standard deviation and count of the temperatures of the pixels in
        ``native`` (a native-pixel image), per frame."""
        keep = native[self.pixels[:, 0], self.pixels[:, 1]]
        temps = self.kelvin(keep).astype(np.float64)
        ok = np.isfinite(temps)
        n_ok = ok.sum(axis=1)
        filled = np.where(ok, temps, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_k = np.where(n_ok > 0, filled.sum(axis=1) / n_ok, np.nan)
            sq = np.where(ok, (temps - mean_k[:, None]) ** 2, 0.0)
            sd_k = np.where(n_ok > 0, np.sqrt(sq.sum(axis=1) / n_ok), np.nan)
        return pl.DataFrame(
            {
                "frame": self.frame,
                "t_ns": t_ns,
                "time_s": self.time_s,
                "t_mean_pixel_k": mean_k,
                "t_sd_pixel_k": sd_k,
                "pixels_valid": n_ok.astype(np.int64),
            }
        ).select(PIXELS_COLUMNS)


def _pixel_cube(
    source: FrameSource,
    frames: NDArray[np.int64],
    ts: Array,
    native: NDArray[np.bool_],
    retr: Retrieval,
    recipe: Recipe,
    mass: MassResult,
    base_inputs: dict[str, Any],
    products: ProductStore | None,
    threads: int,
    report: Say,
    cancelled: Callable[[], bool] | None,
) -> tuple[PixelCube, str, bool]:
    """The pixel temperatures of the native pixels ``native``, made or reused."""
    rad = recipe.ir.radiometry
    pick, pick_ts = choose_frames(frames, ts, PIXEL_RATE_HZ)
    inputs = {
        **base_inputs,
        "roi_native_sha256": array_digest(native),
        "rate_hz": PIXEL_RATE_HZ,
        "block": PIXEL_BLOCK,
        **retr.key_inputs(mass),
        "eps_tol": rad.eps_tol,
        "eps_max_iter": rad.eps_max_iter,
    }
    key = product_key(IR_PIXELS, inputs)
    arrays = products.get_arrays(IR_PIXELS, key) if products is not None else None
    if arrays is not None:
        cube = PixelCube(pick, pick_ts, arrays["pixels"], arrays["steps"])
        return cube, key, True
    py, px = np.nonzero(native)
    temps = pixel_temperatures(
        source,
        pick,
        pick_ts,
        (py, px),
        retr,
        tol=rad.eps_tol,
        max_iter=rad.eps_max_iter,
        threads=threads,
        say=report,
        cancelled=cancelled,
    )
    arrays = {
        "frame": pick,
        "pixels": np.column_stack([py, px]).astype(np.int16),
        "steps": encode(temps),
    }
    if products is not None:
        products.put_arrays(IR_PIXELS, key, arrays, {"inputs": inputs})
    return PixelCube(pick, pick_ts, arrays["pixels"], arrays["steps"]), key, False


FILTER_PAD = 16
"""Native pixels around the region in a filter's images, so the steps' margins and
smoothing see the region's edge."""


# A painted face deeper than the cup itself is a typing error, not a sample.
CUP_DEPTH_MM = 25.0


def face_scale(
    run: Run, scale: ImageScale, *, back_layer: bool = True
) -> tuple[float, dict[str, Any]]:
    """mm per displayed pixel on a run's painted face, and how it was found.

    The sample's top is flush with the cup's top, so the face sits the sample's
    thickness and, under a coupon, the back layer (adhesive and foil) below it;
    a slug is painted directly (``back_layer=False``). The thickness is the
    bundle's measured one (specimen profile, then manifest), else the manifest's
    nominal one; without a plausible one, the registry's reference face stands in.
    """
    layer = scale.back_layer_mm if back_layer else 0.0
    profile = run.specimen_profile
    sample = run.manifest.sample
    nominal = sample.extra.get("nominal_thickness_mm") if sample is not None else None
    candidates = (
        (profile.thickness_mm if profile is not None else None, "bundle_profile"),
        (sample.thickness_mm if sample is not None else None, "manifest"),
        (nominal if isinstance(nominal, (int, float)) else None, "manifest_nominal"),
    )
    thickness, source = None, "none"
    for value, where in candidates:
        if value is not None and 0.0 < float(value) + layer < CUP_DEPTH_MM:
            thickness, source = float(value), where
            break
    depth = None if thickness is None else thickness + layer
    mm_per_px = scale.at_depth(depth)
    facts = {
        "mm_per_px": mm_per_px,
        "face_depth_mm": depth,
        "thickness_mm": thickness,
        "thickness_source": source,
    }
    return mm_per_px, facts


def filter_scene(
    cube: PixelCube,
    native: NDArray[np.bool_],
    roi: EllipseRoi,
    heater_off_s: float,
    judge_at_s: float,
    instruments: Instruments,
    mm_per_px: float,
) -> tuple[Scene, tuple[int, int]]:
    """A filter's scene: the cube's images over the region's box, and the box's origin.

    ``mm_per_px`` is a displayed pixel's size on the painted face (:func:`face_scale`).
    """
    rows, cols = np.nonzero(native)
    y0, x0 = max(int(rows.min()) - FILTER_PAD, 0), max(int(cols.min()) - FILTER_PAD, 0)
    y1 = min(int(rows.max()) + FILTER_PAD + 1, native.shape[0])
    x1 = min(int(cols.max()) + FILTER_PAD + 1, native.shape[1])
    images = np.full((cube.frame.size, y1 - y0, x1 - x0), np.nan, dtype=np.float32)
    images[:, cube.pixels[:, 0] - y0, cube.pixels[:, 1] - x0] = cube.kelvin()
    rig = instruments.rig
    f = rig.foil
    foil = Foil(
        thickness_m=f.thickness_um * 1e-6,
        density_kg_m3=f.density_kg_m3,
        cp_j_kgk=f.cp_j_kgk,
        k_ref_w_mk=f.k_293_w_mk,
    )
    scene = Scene(
        cube.time_s,
        images,
        native[y0:y1, x0:x1].copy(),
        (roi.cy / PIXEL_BLOCK - y0, roi.cx / PIXEL_BLOCK - x0),
        PIXEL_BLOCK * mm_per_px,
        heater_off_s,
        judge_at_s,
        foil,
    )
    return scene, (y0, x0)


def _place(
    image: NDArray[Any], origin: tuple[int, int], shape: tuple[int, ...], fill: Any = False
) -> NDArray[Any]:
    """A scene's image placed back into the native frame."""
    out = np.full(shape, fill, dtype=image.dtype)
    y0, x0 = origin
    out[y0 : y0 + image.shape[0], x0 : x0 + image.shape[1]] = image
    return out


def _displayed(native: NDArray[np.bool_], shape: tuple[int, int]) -> NDArray[np.bool_]:
    """A native-pixel mask on the displayed image (each native pixel is 2 × 2 of it)."""
    up = np.repeat(np.repeat(native, PIXEL_BLOCK, axis=0), PIXEL_BLOCK, axis=1)
    out = np.zeros(shape, dtype=np.bool_)
    out[: up.shape[0], : up.shape[1]] = up[: shape[0], : shape[1]]
    return out


def _region_maps(
    filtered: FilterResult,
    scene: Scene,
    origin: tuple[int, int],
    circle: NDArray[np.bool_],
) -> dict[str, NDArray[Any]]:
    """The filter's images on the native frame, for the revision and the IR workspace:
    the region before (``circle``) and after (``region``), the interior, and per step
    ``removed/<id>`` and ``measure/<id>``."""
    shape = circle.shape
    out: dict[str, NDArray[Any]] = {
        "circle": circle,
        "region": _place(filtered.region, origin, shape),
        "interior": _place(filtered.interior, origin, shape),
    }
    for run_ in filtered.steps:
        o = run_.outcome
        if o is None:
            continue
        out[f"removed/{run_.spec.id}"] = _place(o.removed, origin, shape)
        if o.measure is not None:
            out[f"measure/{run_.spec.id}"] = _place(
                o.measure.astype(np.float32), origin, shape, np.float32(np.nan)
            )
    return out


def thermocouple_columns(
    run: Run, mass: MassResult, registry: Registry
) -> tuple[dict[str, Array], dict[str, Any], list[QaItem]]:
    """Wall and heater columns on the 1 s grid (NaN when the channels are missing)."""
    grid_s = mass.grid["time_s"].to_numpy()
    try:
        wall = tcs.wall_record(run, mass.span_us, mass.anchor_us)
    except CapaAnalyzeError as exc:
        nan = np.full(grid_s.shape, np.nan)
        return (
            {"inner_wall_k": nan, "outer_wall_k": nan.copy(), "heater_k": nan.copy()},
            {},
            [_qa(QaCode.BUNDLE_FILE_MISSING, Severity.WARNING, str(exc))],
        )
    entry = registry.resolve(run.clock.started_utc.date()).thermocouples
    return tcs.grid_columns(wall, grid_s, entry), tcs.facts(wall, entry), list(wall.qa)


__all__ = [
    "FRAMES_PRODUCT_COLUMNS",
    "FRAME_COUNTS_COLUMNS",
    "IR_VERSION",
    "PIXELS_COLUMNS",
    "PIXEL_BLOCK",
    "PIXEL_RATE_HZ",
    "SOLUTION_COLUMNS",
    "TEMPERATURE_GRID",
    "IrResult",
    "PixelCube",
    "Retrieval",
    "Segmentation",
    "empty_grid",
    "filter_scene",
    "frame_counts",
    "grid_interp",
    "mean_pixel_series",
    "overview",
    "pixel_temperatures",
    "retrieval",
    "run_ir",
    "segmentation",
    "thermocouple_columns",
]
