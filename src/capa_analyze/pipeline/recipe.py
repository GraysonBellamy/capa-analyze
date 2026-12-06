"""The recipe: everything that decides how a run is processed.

A pydantic model stored as TOML, with a schema number and migrations. Every
default reproduces the current production pipeline, except the pixels the
back-face temperature averages: the whole region, with no mask. An improvement is a named option, off by default.

**Layers**, lowest to highest: the defaults, the project recipe (``recipes/default.toml``), the group's settings (in
``capa-project.toml``, for a group's average), then the run's override file
(each changed setting with author, date and reason). :func:`resolve` builds the
recipe a revision uses, and that fully resolved recipe is written into the
revision.

There are no presets. The defaults fit the mass with the analytic P-spline,
its band widened for the balance's correlated noise; take
the reflected background from the run's imported band table when it has one
and from the fraction table otherwise (``ir.radiometry.background.provider =
"auto"``, settled per run by :func:`settle_background`); and give the
back-face temperature its Monte Carlo uncertainty. A run with an imported band
table so gets production's temperatures. ``ir.uncertainty.method = "gum"``
gives a first-order band in seconds, for scripts.

A recipe that names a ``preset`` (schema 4 and before) still reads; the name
is ignored. So do the cold-hole and attached-region masks and the pinned
segmentation calibration of schema 5 (``ir.masks``, ``ir.segmentation``), in a recipe and in a run's or group's settings.
:func:`obsolete_keys` and :func:`obsolete_settings` list what was ignored.
"""

from __future__ import annotations

import copy
import difflib
import hashlib
import json
import tomllib
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import tomli_w
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.core.geometry import EllipseRoi

RECIPE_SCHEMA = 6
OBSOLETE = ("preset", "ir.masks", "ir.segmentation")
"""Settings older recipes may hold that are read and ignored, as dotted paths."""


class _Part(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class DetectRecipe(_Part):
    """The automatic region, used when no region is drawn (``methods.roi.detect``).

    Attributes:
        method: ``ellipse_variance`` (production's detector, with its guard).
        gradient_percentile: Edge threshold on the variance gradient, percent.
        shrink: Factor applied to the fitted semi-axes.
        max_iter: SLSQP iteration limit.
        min_axis_px: A semi-axis under this is degenerate, pixels.
        min_pixels: A region with fewer pixels is degenerate.
        blob_percentile: Variance percentile of the fallback blob, percent.
    """

    method: Literal["ellipse_variance"] = "ellipse_variance"
    gradient_percentile: float = 98.0
    shrink: float = 0.95
    max_iter: int = 100_000
    min_axis_px: float = 10.0
    min_pixels: int = 1000
    blob_percentile: float = 80.0


class FramesRecipe(_Part):
    """The frame pass.

    Attributes:
        precision: Arithmetic of the per-frame statistics: ``float32``
            (production's) or ``float64``.
    """

    precision: Literal["float32", "float64"] = "float32"


class AtmosphereRecipe(_Part):
    """Air and mirror temperature and humidity along the optical path.

    Attributes:
        source: ``bundle_sensors`` (medians of the room sensors over
            ``window``; the mirror at the room temperature), ``wall`` (the
            inner wall over the first 10 s of exposure, the intermediate
            stage's choice) or ``manual``.
        window: Method window the sensors are averaged over.
        t_atm_k: Air temperature for ``manual``, K.
        t_mirr_k: Mirror temperature for ``manual``, K.
        rh_percent: Relative humidity for ``manual``, %.
        sigma_t_atm_k: 1 sigma of the air temperature, K.
        sigma_t_mirr_k: 1 sigma of the mirror temperature, K.
        sigma_rh_percent: 1 sigma of the humidity, %.
    """

    source: Literal["bundle_sensors", "wall", "manual"] = "bundle_sensors"
    window: str = "baseline"
    t_atm_k: float | None = None
    t_mirr_k: float | None = None
    rh_percent: float | None = None
    sigma_t_atm_k: float = 1.0
    sigma_t_mirr_k: float = 1.5
    sigma_rh_percent: float = 2.0


class BackgroundRecipe(_Part):
    """The reflected background (``methods.radiometry.background``).

    Attributes:
        provider: ``auto`` (the default: the run's camera bands, and the
            fraction table where they cannot be used), ``camera_bands`` (the
            run's own band table from its cavity bands, ``ir.cavity``),
            ``band_table`` (an imported per-run table, used only when named),
            ``fraction_table``, ``channel`` (the inner wall) or ``constant``.
        table: ``sha256:<digest>`` of the imported band table, or None for the
            run's only imported table.
        refused: What a run gets when its camera bands cannot be used (the
            cavity stage did not run, or its holder edge or fit checks refuse
            them): ``stop`` (processing stops and says why; the default when
            camera bands are named) or ``fraction_table`` (the fraction table,
            with a warning; what ``auto`` settles to).
        outside_coverage: Background of frames the band table does not cover.
        constant_k: Temperature for ``constant``, K.
        sigma_band_k: 1 sigma common offset of the camera-read bands, K.
    """

    provider: Literal[
        "auto", "band_table", "camera_bands", "fraction_table", "channel", "constant"
    ] = "auto"
    table: str | None = None
    refused: Literal["stop", "fraction_table"] = "stop"
    outside_coverage: Literal["fraction_table"] = "fraction_table"
    constant_k: float | None = None
    sigma_band_k: float = 15.0


class RadiometryRecipe(_Part):
    """The temperature retrieval.

    Attributes:
        calibration: Camera entry, or ``registry`` (by run date).
        mirror: Mirror entry, or ``registry``.
        emissivity: Emissivity entry, or ``registry``.
        quantity: ``mean_pixel_temperature`` (each native pixel inverted with
            its own ε(T), then averaged: the mean temperature of the region)
            or ``temperature_of_mean_signal`` (production's ``TC back
            1``: the region's raw signal averaged, then inverted once).
        lookup_floor_delta_k: Extraction rows at or below the rig ambient plus
            this are left out of the lookup, K.
        eps_tol: The ε(T) loop stops when the largest change is under this.
        eps_max_iter: Rounds of the ε(T) loop at most.
        atmosphere: Air and mirror.
        background: Reflected background.
    """

    calibration: str = "registry"
    mirror: str = "registry"
    emissivity: str = "registry"
    quantity: Literal["mean_pixel_temperature", "temperature_of_mean_signal"] = (
        "mean_pixel_temperature"
    )
    lookup_floor_delta_k: float = 55.0
    eps_tol: float = 1e-6
    eps_max_iter: int = 80
    atmosphere: AtmosphereRecipe = Field(default_factory=AtmosphereRecipe)
    background: BackgroundRecipe = Field(default_factory=BackgroundRecipe)


class UncertaintyRecipe(_Part):
    """Uncertainty of the back-face temperature (``methods.uncertainty``).

    Attributes:
        method: ``montecarlo`` (production's), ``gum`` (first order, for quick
            looks) or ``none``.
        draws: Monte Carlo draws.
        seed: Seed; each run's stream is ``[seed, crc32(run_id)]``.
        spatial_pixels: ``native`` (the 160×120 detector's pixel count: the
            displayed 320×240 image upsamples it, so its pixels are not
            independent) or ``displayed`` (production's, four times
            as many, which understates the spatial standard error by half).
        sigma_distance_fraction: 1 sigma of the optical path length, fraction.
        camera_state: 1 sigma scale on the emissivity transfer, fraction.
        lack_of_fit: Add the calibration's fit rms in quadrature.
    """

    method: Literal["montecarlo", "gum", "none"] = "montecarlo"
    draws: int = 800
    seed: int = 20260721
    spatial_pixels: Literal["native", "displayed"] = "native"
    sigma_distance_fraction: float = 0.01
    camera_state: float = 0.02
    lack_of_fit: bool = True


class FilterRecipe(_Part):
    """Which pixels of the region the back-face temperature averages.

    Attributes:
        name: The filter: ``whole_circle`` (every pixel, the default),
            ``bonded_region`` (the research repo's), or a file of the project's
            ``filters/`` folder by its stem.
        judge_at_s: For this run, the exposure second the region is judged at,
            or None for the filter's own (heater-off, by default).
        changes: For this run, ``{step id: {setting or "enabled": value}}`` over
            the filter's numbers (set as ``ir.filter.changes.<step>.<setting>``).
        definition: The filter's full definition, filled in from its file when
            the run is processed (:func:`capa_analyze.pipeline.region_filter.settle_filter`),
            so the recipe a revision records holds every step and number.
    """

    name: str = "whole_circle"
    judge_at_s: float | None = None
    changes: dict[str, dict[str, Any]] = Field(default_factory=dict)
    definition: dict[str, Any] | None = None


RESIDUAL_RATIO_LIMIT = 0.045
"""The cavity fit's residual rms against the face's signal (its edge level minus
beyond the holder, counts): 1.5 times the largest of three reference runs'
ratios (SLUG_r1 hold 5 0.0155, DF-72 0.0174, RO-63 0.0303, the last with its
anchor ring uneven round the circle). The fifteen runs of 2026-11 read 0.017 to
0.030."""


class CavityChecks(_Part):
    """Limits of the cavity fit's checks (``docs/reference/cavity-bands.md``). The
    holder edge's tolerance is the rig entry's.

    Attributes:
        r0_scan_px: The residual's minimum against ``r0`` may sit this far from
            the fitted ``r0``, px...
        r0_scan_counts: ...or further, when the residual at the fitted ``r0``
            sits less than this above the lowest (counts): openings the image
            cannot tell apart.
        wall_split_px: The one-level fit's ``r0`` may sit this far from the
            top-and-bottom fit's, px.
        wall_residual_ratio: ...and its residual this many times larger.
        slant_px: The slant fitted free (wall one level) may move the bore's bottom
            edge against the opening this far from where the camera's puts it, px.
        residual_ratio: The fit's residual rms against the face's signal above
            the holder's surroundings.
    """

    r0_scan_px: float = 0.02
    r0_scan_counts: float = 1.0
    wall_split_px: float = 0.15
    wall_residual_ratio: float = 1.2
    slant_px: float = 0.3
    residual_ratio: float = RESIDUAL_RATIO_LIMIT


class CavityRecipe(_Part):
    """The cavity bands stage (``pipeline.cavity``).

    Attributes:
        run: Run the stage on IR runs it applies to (coupon and slug runs). It
            changes no number unless the background uses it.
        force: Run it on other kinds of run too.
        fit_window: The stretch the geometry is fitted on: ``auto`` (a slug run's
            hottest hold, a coupon run's end of exposure), a method window such
            as ``"hold#5"``, or ``[start, end]`` in exposure seconds.
        fit_seconds: Length of an ``auto`` or window fit stretch (its last seconds), s.
        cold_window: The cold stretch: ``auto`` (the baseline or cold window, else
            the minute before exposure), a method window, or ``[start, end]``.
        step_s: Rows of the series and of the camera-band table, s.
        anchor: The copper anchor ring under a coupon's foil: ``auto`` (held at its
            measured edge on coupon runs, none on slug runs), ``held``, ``free``
            (fitted) or ``none``.
        wall: The bore wall in the camera-band table: ``one_level`` (flat at its
            one-level reading) or ``top_bottom`` (the line between top and bottom).
        subpixels: Subpixels per pixel along each side when the model is drawn.
        check_fits: Fit the wall one level and the slant free as checks. Off by
            default: they cost most of the stage's time (up to an hour on a run).
        checks: The checks' limits.
        tsurr: On coupon runs, the back boundary's surroundings temperature for an
            inverse model: the bore wall modelled, tied to the camera's wall
            (about a minute; ``docs/reference/cavity-bands.md``).
        uncertainty: The camera bands' uncertainty: ``geometry`` (each band moved by
            the geometry's inputs, drawn one by one, and on coupon runs the wall's
            reading doubt) or ``offset`` (one common offset,
            ``ir.radiometry.background.sigma_band_k``, as an imported table's).
    """

    run: bool = True
    force: bool = False
    fit_window: str | tuple[float, float] = "auto"
    fit_seconds: float = Field(default=300.0, gt=0)
    cold_window: str | tuple[float, float] = "auto"
    step_s: float = Field(default=1.0, gt=0)
    anchor: Literal["auto", "held", "free", "none"] = "auto"
    wall: Literal["one_level", "top_bottom"] = "one_level"
    subpixels: int = Field(default=4, ge=1, le=8)
    check_fits: bool = False
    tsurr: bool = True
    checks: CavityChecks = Field(default_factory=CavityChecks)
    uncertainty: Literal["geometry", "offset"] = "geometry"


class IrRecipe(_Part):
    """IR settings.

    Attributes:
        camera: Name of the IR camera in the bundle.
        roi: A region drawn by a person, in source pixels; None to detect it.
        temperature: Compute the back-face temperature.
        detect: The automatic region.
        filter: Which of its pixels count.
        frames: The frame pass.
        radiometry: The temperature retrieval.
        uncertainty: Its uncertainty.
        cavity: The cavity bands stage.
    """

    camera: str = "ir_cam0"
    roi: EllipseRoi | None = None
    temperature: bool = True
    detect: DetectRecipe = Field(default_factory=DetectRecipe)
    filter: FilterRecipe = Field(default_factory=FilterRecipe)
    frames: FramesRecipe = Field(default_factory=FramesRecipe)
    radiometry: RadiometryRecipe = Field(default_factory=RadiometryRecipe)
    uncertainty: UncertaintyRecipe = Field(default_factory=UncertaintyRecipe)
    cavity: CavityRecipe = Field(default_factory=CavityRecipe)


class ManualWindow(_Part):
    """An exposure window set by hand, run seconds."""

    start_s: float
    end_s: float


class ExposureRecipe(_Part):
    """How the exposure window is found (``methods.mass.exposure``).

    Attributes:
        sources: Tried in order; a manual window overrides them all.
        contact_threshold_v: Contact-switch level for "closed", V.
        start_buffer_s: Added to the heater-on time, s.
        end_buffer_s: Taken from the heater-off time, s.
        removal_rate_k_per_s: Outer-wall cooling rate that marks heater removal, K/s.
        rise_rate_k_per_s: Outer-wall heating rate that marks heater contact, K/s.
        sustain_s: How long a wall rate must hold, s.
        smooth_samples: Running mean applied to the wall temperature first, samples.
        cross_check_tolerance_s: Largest accepted gap between the switch and the
            wall removal, s.
        method_window_slack_s: Slack around the ``move_on`` and ``move_off`` steps
            when checking the switch times against them, s.
        ack_delay_limit_s: Operator acknowledgement delays above this are reported, s.
        manual: A window set by hand, or None.
    """

    sources: tuple[Literal["contact_switch", "wall_temperature"], ...] = (
        "contact_switch",
        "wall_temperature",
    )
    contact_threshold_v: float = 0.01
    start_buffer_s: float = 0.2
    end_buffer_s: float = 1.0
    removal_rate_k_per_s: float = -4.0
    rise_rate_k_per_s: float = 4.0
    sustain_s: float = 1.0
    smooth_samples: int = 10
    cross_check_tolerance_s: float = 2.0
    method_window_slack_s: float = 2.0
    ack_delay_limit_s: float = 5.0
    manual: ManualWindow | None = None


class DespikeRecipe(_Part):
    """Balance spike removal (running median)."""

    window_samples: int = 51
    threshold_g: float = 5.0


class TareRecipe(_Part):
    """Tare.

    Attributes:
        source: ``method_window`` (falls back to ``pre_contact`` with a QA
            item), ``pre_contact`` or ``manual``.
        window: Method window averaged.
        min_samples: The window must hold more samples than this.
        fallback_window_s: Length of the pre-contact window, s.
        fallback_gap_s: Gap between it and contact, s.
        manual_g: Tare for ``source = "manual"``, g.
    """

    source: Literal["method_window", "pre_contact", "manual"] = "method_window"
    window: str = "baseline"
    min_samples: int = 100
    fallback_window_s: float = 3.0
    fallback_gap_s: float = 0.5
    manual_g: float | None = None


class ReferenceRecipe(_Part):
    """Reference mass and specimen size.

    Attributes:
        dry_mass: ``specimen_database`` (then additions after the run, then the
            bundle), ``bundle`` or ``manual``.
        diameter: ``specimen_database`` (then additions, the bundle profile, the
            nominal value), ``bundle``, ``nominal`` or ``manual``.
        manual_dry_mass_g: Dry mass for ``manual``, g.
        manual_diameter_mm: Diameter for ``manual``, mm.
        nominal_diameter_mm: Used when no measured diameter exists, mm.
    """

    dry_mass: Literal["specimen_database", "bundle", "manual"] = "specimen_database"
    diameter: Literal["specimen_database", "bundle", "nominal", "manual"] = "specimen_database"
    manual_dry_mass_g: float | None = None
    manual_diameter_mm: float | None = None
    nominal_diameter_mm: float = 70.0


class BayesRecipe(_Part):
    """The Bayesian fit's settings, kept so recipes and revisions that used it still
    read. The fit itself is not available."""

    chains: int = 4
    draws: int = 2500
    tune: int = 2500
    sampler: Literal["nutpie", "pymc"] = "nutpie"
    seed: int = 42
    target_accept: float = 0.9
    lambda_shape: float = 0.2
    lambda_rate: float = 0.2 / 3
    sigma_shape: float = 2.25
    sigma_scale: float = 1.35
    cores: int = 4


class SmoothRecipe(_Part):
    """The mass fit.

    Attributes:
        method: Fitting method (``pspline``).
        segments: P-spline segments.
        degree: B-spline degree.
        penalty_order: Difference penalty order.
        uncertainty: ``analytic``. (``bayes``, the removed Bayesian fit, still
            reads in older recipes and stops processing with a message.)
        grid: ``interpolate_samples`` (production) or ``evaluate_spline``.
        axis: ``epoch_microseconds`` (production's basis) or ``exposure_seconds``.
        lambda_method: How the smoothing weight λ is chosen: ``v_curve``
            (production's), ``blocked_cv`` (cross-validation that leaves out
            interleaved blocks of the record; not fooled by the balance's
            correlated noise, and steadier where the V-curve chooses far too
            stiff a curve), or ``fixed`` (``lambda_value``).
        lambda_value: The smoothing weight λ of ``fixed``; larger is smoother.
        lambda_bounds: Search range of λ (V-curve and cross-validation).
        lambda_points: Points of λ's search grid, log-spaced.
        cv_block_s: Length of the blocks ``blocked_cv`` leaves out together, s.
        cv_folds: Interleaved folds of ``blocked_cv``: block ``i`` is in fold
            ``i % cv_folds``.
        cv_rule: Which λ ``blocked_cv`` takes: ``one_se``, the smoothest whose
            excess prediction error over the best is within one standard
            error, or ``minimum``, the best.
        noise: Correction of the band for the balance's correlated noise:
            ``psd_band`` (residual PSD just above the spline's passband, the
            default), ``batch_means`` or ``none``.
        noise_band_hz: PSD band of ``psd_band``, Hz.
        noise_batch_s: Batch length of ``batch_means`` (and of the cross-check), s.
        bayes: The removed Bayesian fit's settings (read only).
    """

    method: Literal["pspline"] = "pspline"
    segments: int = 70
    degree: int = 3
    penalty_order: int = 2
    uncertainty: Literal["analytic", "bayes"] = "analytic"
    noise: Literal["psd_band", "batch_means", "none"] = "psd_band"
    noise_band_hz: tuple[float, float] = (0.03, 0.1)
    noise_batch_s: float = 10.0
    grid: Literal["interpolate_samples", "evaluate_spline"] = "interpolate_samples"
    axis: Literal["epoch_microseconds", "exposure_seconds"] = "epoch_microseconds"
    lambda_method: Literal["v_curve", "blocked_cv", "fixed"] = "v_curve"
    lambda_value: float | None = Field(default=None, gt=0)
    lambda_bounds: tuple[float, float] = (1.0, 1e12)
    lambda_points: int = 81
    cv_block_s: float = Field(default=10.0, gt=0)
    cv_folds: int = Field(default=10, ge=2)
    cv_rule: Literal["one_se", "minimum"] = "one_se"
    bayes: BayesRecipe = Field(default_factory=BayesRecipe)

    @model_validator(mode="after")
    def _fixed_needs_a_value(self) -> SmoothRecipe:
        if self.lambda_method == "fixed" and self.lambda_value is None:
            raise ValueError('mass.smooth.lambda_method = "fixed" needs mass.smooth.lambda_value')
        return self

    @property
    def smoother(self) -> str:
        """Name in ``methods.mass.smooth.SMOOTHERS``."""
        return f"{self.method}_{self.uncertainty}"


class MassRecipe(_Part):
    """Mass and mass loss rate.

    Attributes:
        despike: Balance spike removal.
        tare: Tare.
        reference: Dry mass and diameter.
        smooth: The fit.
        closure_limit_g: QA limit on ``|∫MLR·A − drop|``, g.
        edge_s: Negative mass loss rate in this many final seconds is flagged, s.
        heater_step_limit_g: Heater steps larger than this are reported, g.
        heater_step_on: How the heater-on step is measured: ``mean_5_15_s``
            (the mean 5 to 15 s after contact minus the tare; production's) or
            ``extrapolated`` (a line through the readings 0.5 to 5 s after
            contact, taken at contact, minus the tare). The mean counts mass
            already lost as a fall in the step, so it reads low, even negative,
            for a specimen losing mass from the start, such as gypsum. Reported
            only; the record is never changed.
    """

    despike: DespikeRecipe = Field(default_factory=DespikeRecipe)
    tare: TareRecipe = Field(default_factory=TareRecipe)
    reference: ReferenceRecipe = Field(default_factory=ReferenceRecipe)
    smooth: SmoothRecipe = Field(default_factory=SmoothRecipe)
    closure_limit_g: float = 0.001
    edge_s: float = 30.0
    heater_step_limit_g: float = 0.15
    heater_step_on: Literal["mean_5_15_s", "extrapolated"] = "mean_5_15_s"


class OutputRecipe(_Part):
    """The 1 s product."""

    grid_s: float = 1.0


class ReplicatesRecipe(_Part):
    """Replicate groups.

    Attributes:
        length: ``truncate`` to the shortest run (production), or ``available``:
            every second any run has, with the number of runs averaged.
        band: Width of the figures' band in standard errors: 1 (production's
            ±1 SEM and ±combined SE) or 2.
    """

    length: Literal["truncate", "available"] = "truncate"
    band: Literal[1, 2] = 1


class Recipe(BaseModel):
    """The processing recipe.

    Attributes:
        schema_version: Recipe schema number, ``schema`` in the file.
        exposure: Exposure window.
        mass: Mass and mass loss rate.
        ir: IR settings.
        output: Output grid.
        replicates: How a group of runs is averaged.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    schema_version: int = Field(default=RECIPE_SCHEMA, alias="schema")
    exposure: ExposureRecipe = Field(default_factory=ExposureRecipe)
    mass: MassRecipe = Field(default_factory=MassRecipe)
    ir: IrRecipe = Field(default_factory=IrRecipe)
    output: OutputRecipe = Field(default_factory=OutputRecipe)
    replicates: ReplicatesRecipe = Field(default_factory=ReplicatesRecipe)

    @field_validator("schema_version")
    @classmethod
    def _current(cls, value: int) -> int:
        if value != RECIPE_SCHEMA:
            raise ValueError(
                f"recipe schema {value}; migrate it first (this version: {RECIPE_SCHEMA})"
            )
        return value

    def to_dict(self) -> dict[str, Any]:
        """Plain data, as written to TOML."""
        return self.model_dump(by_alias=True, exclude_none=True, mode="json")

    def to_toml(self) -> str:
        """The recipe as TOML text."""
        return tomli_w.dumps(self.to_dict())

    @classmethod
    def from_toml(cls, text: str) -> Recipe:
        """Read a full recipe from TOML text, migrating older schemas."""
        return cls.model_validate(migrate(tomllib.loads(text)))

    def digest(self) -> str:
        """SHA-256 of the recipe's canonical JSON form."""
        canonical = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()

    def with_roi(self, roi: EllipseRoi | None) -> Recipe:
        """A copy with another region of interest."""
        return self.model_copy(update={"ir": self.ir.model_copy(update={"roi": roi})})

    def with_settings(self, settings: Mapping[str, Any]) -> Recipe:
        """A copy with dotted-path settings applied, such as ``{"mass.smooth.segments": 80}``.

        Raises:
            CapaAnalyzeError: A path or value is not valid.
        """
        data = self.to_dict()
        for path, value in settings.items():
            if not _is_obsolete(path):
                _set_path(data, path, value)
        return _validate(data)


def migrate(data: Mapping[str, Any]) -> dict[str, Any]:
    """Bring recipe data of an older schema to the current one.

    Schema 1 held only the IR camera and region; schema 2 added the mass
    sections, schema 3 the IR temperature sections. Schema 4 added
    ``[replicates]``; schema 5 drops ``preset`` and schema 6 ``ir.masks`` and
    ``ir.segmentation``, which are read and ignored. Other keys in older files mean the
    same, so everything missing takes its default.

    Raises:
        CapaAnalyzeError: The schema is newer than this version reads.
    """
    out = copy.deepcopy(dict(data))
    schema = int(out.get("schema", out.get("schema_version", RECIPE_SCHEMA)))
    if schema > RECIPE_SCHEMA:
        raise CapaAnalyzeError(
            f"This recipe has schema {schema}; this version of capa-analyze reads up to "
            f"{RECIPE_SCHEMA}. Update capa-analyze."
        )
    out.pop("schema_version", None)
    for path in OBSOLETE:
        _pop_path(out, path)
    # Older schemas' other keys mean the same in schema 6; anything else in
    # such a file is refused by validation rather than dropped.
    out["schema"] = RECIPE_SCHEMA
    return out


def obsolete_keys(data: Mapping[str, Any]) -> list[str]:
    """The settings of recipe data that are read and ignored, as dotted paths."""
    return [path for path in OBSOLETE if _has_path(data, path)]


def obsolete_settings(settings: Mapping[str, Any]) -> list[str]:
    """The dotted-path settings (a run's or a group's) that are read and ignored."""
    return [path for path in settings if _is_obsolete(path)]


def _is_obsolete(path: str) -> bool:
    return any(path == old or path.startswith(old + ".") for old in OBSOLETE)


def _has_path(data: Mapping[str, Any], path: str) -> bool:
    node: Any = data
    for part in path.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return False
        node = node[part]
    return True


def _pop_path(data: dict[str, Any], path: str) -> None:
    *parents, last = path.split(".")
    node: Any = data
    for part in parents:
        node = node.get(part) if isinstance(node, dict) else None
    if isinstance(node, dict):
        node.pop(last, None)


def _deep_merge(base: dict[str, Any], top: Mapping[str, Any]) -> dict[str, Any]:
    for key, value in top.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def _set_path(data: dict[str, Any], path: str, value: Any) -> None:
    parts = path.split(".")
    node = data
    for part in parts[:-1]:
        child = node.get(part)
        if child is None:
            child = node[part] = {}
        if not isinstance(child, dict):
            raise CapaAnalyzeError(f"{path!r} is not a recipe setting")
        node = child
    node[parts[-1]] = value


def _validate(data: dict[str, Any]) -> Recipe:
    try:
        return Recipe.model_validate(data)
    except ValueError as exc:
        raise CapaAnalyzeError(f"The recipe is not valid: {exc}") from exc


def resolve(
    project: Mapping[str, Any] | None = None,
    run_settings: Mapping[str, Any] | None = None,
    group_settings: Mapping[str, Any] | None = None,
) -> Recipe:
    """Build the recipe a run is processed with, or a group averaged with.

    Layers, lowest to highest: the defaults, the project recipe, the group's
    settings, the run's settings. The background stays ``auto`` here;
    :func:`settle_background` picks it for one run.

    Args:
        project: The project recipe as plain data (partial), or None.
        run_settings: The run's decided settings as dotted paths, or None.
        group_settings: The group's settings as dotted paths (applied before the
            run's), or None.

    Raises:
        CapaAnalyzeError: An invalid setting.
    """
    if project is not None and not isinstance(project, Mapping):
        raise CapaAnalyzeError(
            f"resolve() takes the project recipe as data, not {project!r}; there are no presets."
        )
    project_data = migrate(project) if project else {}
    data = Recipe().to_dict()
    project_data.pop("schema", None)
    _deep_merge(data, project_data)
    for path, value in {**(group_settings or {}), **(run_settings or {})}.items():
        if not _is_obsolete(path):
            _set_path(data, path, value)
    return _validate(data)


def settle_background(recipe: Recipe, band_tables: Sequence[str]) -> Recipe:
    """The recipe with an ``auto`` background made definite for one run.

    ``auto`` becomes the run's camera bands, with the fraction table for a run
    whose camera bands cannot be used (``refused = "fraction_table"``). An
    imported band table is used only when named (``band_table``). Any other
    provider is left as it is.

    Args:
        recipe: The recipe.
        band_tables: References of the run's imported band tables, oldest first.
    """
    background = recipe.ir.radiometry.background
    if background.provider != "auto":
        return recipe
    del band_tables  # imported tables are used only when named
    settled = background.model_copy(
        update={"provider": "camera_bands", "table": None, "refused": "fraction_table"}
    )
    radiometry = recipe.ir.radiometry.model_copy(update={"background": settled})
    return recipe.model_copy(update={"ir": recipe.ir.model_copy(update={"radiometry": radiometry})})


def flatten(data: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Dotted paths to leaf values."""
    out: dict[str, Any] = {}
    for key, value in data.items():
        path = f"{prefix}{key}"
        if isinstance(value, Mapping):
            out.update(flatten(value, path + "."))
        else:
            out[path] = value
    return out


def diff(a: Recipe, b: Recipe) -> list[tuple[str, Any, Any]]:
    """Settings that differ between two recipes: ``(path, value in a, value in b)``."""
    fa, fb = flatten(a.to_dict()), flatten(b.to_dict())
    return [
        (k, fa.get(k), fb.get(k)) for k in sorted(fa.keys() | fb.keys()) if fa.get(k) != fb.get(k)
    ]


def diff_text(a: Recipe, b: Recipe, a_name: str = "a", b_name: str = "b") -> str:
    """A unified diff of two recipes' TOML."""
    lines = difflib.unified_diff(
        a.to_toml().splitlines(), b.to_toml().splitlines(), a_name, b_name, lineterm=""
    )
    return "\n".join(lines)
