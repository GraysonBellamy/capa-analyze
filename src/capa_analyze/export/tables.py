"""The exported tables: one definition of each table's columns, shared by every format.

A run has three tables and a group one:

| Table | One row per | From |
|---|---|---|
| ``results`` | second of the exposure | ``product_1s.parquet`` |
| ``balance`` | balance reading in the exposure | ``product_mass_samples.parquet`` |
| ``ir_frames`` | timed IR frame | ``product_frames.parquet`` |
| ``average`` (group) | second of the exposure | ``product_avg.parquet`` |

Excel, CSV and Parquet hold the same columns under the same names, in the
order below. The results and the average start with the columns of
``<run_id>_detailed.csv`` and ``averaged.csv`` as the research repo has
always read them (``LEGACY_HEADER``, ``AVERAGED_HEADER``), formatted the same
way; the columns after them were added later, so code that reads those
files by column name is not affected. Each column's meaning is written into
the workbook's Columns sheet (``docs/reference/uncertainty-fields.md``).
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.pipeline.group import PRODUCT_AVG
from capa_analyze.pipeline.process import PRODUCT, PRODUCT_1S, PRODUCT_CAVITY, PRODUCT_SAMPLES
from capa_analyze.pipeline.revision import Revision


@dataclass(frozen=True)
class Column:
    """One exported column.

    Attributes:
        source: The product column it comes from.
        name: Its name in every format.
        meaning: What it holds, for the Columns sheet.
    """

    source: str
    name: str
    meaning: str


@dataclass(frozen=True)
class Table:
    """One exported table.

    Attributes:
        key: ``results``, ``balance``, ``ir_frames`` or ``average``.
        title: Its name on screen and as a workbook sheet.
        product: The revision file it comes from.
        columns: Its columns, in file order.
    """

    key: str
    title: str
    product: str
    columns: tuple[Column, ...]

    def names(self, present: list[str] | tuple[str, ...]) -> list[str]:
        """The exported names of the columns whose source is in ``present``."""
        return [c.name for c in self.columns if c.source in present]


ATTACHED = "tc_attached_fraction"
FLAGS = ("tc_beyond_eps_lookup", "tc_ambient_unmeasured")

RESULTS = Table(
    "results",
    "Results",
    PRODUCT_1S,
    (
        Column("time_s", "Time (s)", "Seconds from the start of the exposure."),
        Column(
            "mass_g",
            "Mass (g)",
            "Smoothed specimen mass; the balance record is shifted so its tare level equals "
            "the dry mass.",
        ),
        Column(
            "mlr",
            "MLR (kg/m2/s)",
            "Mass loss rate: minus the slope of the smoothed mass, over the exposed area.",
        ),
        Column(
            "mlr_se",
            "MLR SE (kg/m2/s)",
            "(MLR upper 95 % - MLR) / 1.96: half the upper band width. Not a standard "
            "deviation; MLR SD is.",
        ),
        Column(
            "tc_back_1_k",
            "TC back 1 (K)",
            "Back-face temperature: the mean temperature of the region's pixels (or the "
            "temperature of their mean signal, when the recipe asks for that).",
        ),
        Column("inner_wall_k", "Inner Wall Temperature (K)", "Inner wall thermocouple, corrected."),
        Column("outer_wall_k", "Outer Wall Temperature (K)", "Outer wall thermocouple, corrected."),
        Column("heater_k", "Heater Temperature (K)", "The heater controller's reading."),
        Column(
            "tc_back_1_sigma_k",
            "TC back 1 sigma (K)",
            "Total standard uncertainty of the back-face temperature. Almost all of it is "
            "shared by every second of the run.",
        ),
        Column(
            "tc_sigma_shared_k",
            "TC sigma shared (K)",
            "Part from the inputs shared with the emissivity calibration.",
        ),
        Column(
            "tc_sigma_emis_ind_k",
            "TC sigma emis-ind (K)",
            "Part from the emissivity curve's own uncertainty.",
        ),
        Column(
            "tc_sigma_spatial_k",
            "TC sigma spatial (K)",
            "Part from the spread of the signal over the region (its standard error).",
        ),
        Column(
            "tc_sigma_reflected_k",
            "TC sigma reflected (K)",
            "Part from the reflected background: air, mirror and wall temperatures, humidity.",
        ),
        Column(
            "tc_sigma_naive_k",
            "TC sigma naive (K)",
            "What adding the parts as independent would give. For comparison only.",
        ),
        Column(
            "tc_sigma_camera_k",
            "TC sigma camera (K)",
            "Part from the camera's state: a 2 % change in its response.",
        ),
        Column(
            "tc_beyond_eps_lookup",
            "TC beyond eps lookup",
            "1 where the temperature is outside the emissivity table (its end value was used).",
        ),
        Column(
            "tc_ambient_unmeasured",
            "TC ambient unmeasured",
            "1 where the reflected background was estimated, not measured.",
        ),
        Column(ATTACHED, "TC attached fraction", "1 where TC back 1 has a value, else empty."),
        Column("mass_lower_g", "Mass lower 95 % (g)", "Lower edge of the 95 % band of the mass."),
        Column("mass_upper_g", "Mass upper 95 % (g)", "Upper edge of the 95 % band of the mass."),
        Column(
            "mlr_p2_5",
            "MLR lower 95 % (kg/m2/s)",
            "Lower edge of the 95 % band of the mass loss rate.",
        ),
        Column(
            "mlr_p97_5",
            "MLR upper 95 % (kg/m2/s)",
            "Upper edge of the 95 % band of the mass loss rate.",
        ),
        Column("mlr_sd", "MLR SD (kg/m2/s)", "Standard error of the mass loss rate."),
        Column(
            "tc_back_1_spread_k",
            "TC back 1 spread (K)",
            "Standard deviation of the region's pixel temperatures: how uneven the back face is.",
        ),
    ),
)
"""A run's results, one row per second."""

LEGACY_HEADER = tuple(c.name for c in RESULTS.columns[:18])
"""The columns of ``<run_id>_detailed.csv`` as the research repo reads them."""

BALANCE = Table(
    "balance",
    "Balance",
    PRODUCT_SAMPLES,
    (
        Column("time_s", "Time (s)", "Seconds from the start of the exposure."),
        Column("run_time_s", "Run time (s)", "Seconds from the start of the run."),
        Column(
            "mass_g",
            "Balance reading (g)",
            "The reading with spikes removed, shifted so the tare level equals the dry mass.",
        ),
        Column("smoothed_mass_g", "Mass (g)", "Smoothed specimen mass at this reading."),
        Column("residual_g", "Residual (g)", "Balance reading minus Mass."),
        Column("mlr", "MLR (kg/m2/s)", "Mass loss rate at this reading."),
        Column("mlr_se", "MLR SE (kg/m2/s)", "(MLR upper 95 % - MLR) / 1.96, as in the results."),
        Column(
            "smoothed_mass_lower_g",
            "Mass lower 95 % (g)",
            "Lower edge of the 95 % band of the mass.",
        ),
        Column(
            "smoothed_mass_upper_g",
            "Mass upper 95 % (g)",
            "Upper edge of the 95 % band of the mass.",
        ),
        Column(
            "mlr_p2_5",
            "MLR lower 95 % (kg/m2/s)",
            "Lower edge of the 95 % band of the mass loss rate.",
        ),
        Column(
            "mlr_p97_5",
            "MLR upper 95 % (kg/m2/s)",
            "Upper edge of the 95 % band of the mass loss rate.",
        ),
    ),
)
"""Every balance reading of the exposure."""

IR_FRAMES = Table(
    "ir_frames",
    "IR frames",
    PRODUCT,
    (
        Column("frame", "Frame", "Frame number in the IR file."),
        Column("time_s", "Time (s)", "Seconds from the start of the exposure."),
        Column("t_ns", "Run time (s)", "Seconds from the start of the run, from the frame clock."),
        Column("pixels_roi", "Region pixels", "Pixels in the region after the filter."),
        Column("mean_roi", "Mean signal (counts)", "Mean raw signal over the region."),
        Column(
            "sd_roi", "Signal SD (counts)", "Standard deviation of the raw signal over the region."
        ),
        Column(
            "saturated",
            "Saturated pixels",
            "Region pixels at the camera's limits (counted, not removed).",
        ),
        Column(
            "t_mean_pixel_k",
            "Mean pixel temperature (K)",
            "Mean temperature of the region's pixels: the back-face temperature.",
        ),
        Column(
            "t_back_k",
            "Temperature of mean signal (K)",
            "Temperature of the region's mean signal; the uncertainty below is computed for it.",
        ),
        Column("eps", "Emissivity", "Emissivity at the temperature of mean signal."),
        Column("t_wall_k", "Inner Wall Temperature (K)", "Inner wall thermocouple, corrected."),
        Column("background_k", "Background temperature (K)", "Effective reflected background."),
        Column(
            "background_band_table",
            "Background from band table",
            "1 where the background came from the run's band table.",
        ),
        Column(
            "beyond_lookup",
            "TC beyond eps lookup",
            "1 where the temperature is outside the emissivity table.",
        ),
        Column("sigma_total", "TC back 1 sigma (K)", "Total standard uncertainty."),
        Column(
            "sigma_total_no_camera",
            "TC back 1 sigma without camera (K)",
            "Total standard uncertainty without the camera part.",
        ),
        Column("sigma_shared", "TC sigma shared (K)", "As in the results."),
        Column("sigma_emis_ind", "TC sigma emis-ind (K)", "As in the results."),
        Column("sigma_spatial", "TC sigma spatial (K)", "As in the results."),
        Column("sigma_reflected", "TC sigma reflected (K)", "As in the results."),
        Column("sigma_naive", "TC sigma naive (K)", "As in the results."),
        Column("sigma_camera", "TC sigma camera (K)", "As in the results."),
    ),
)
"""One row per timed IR frame."""

AVERAGE = Table(
    "average",
    "Average",
    PRODUCT_AVG,
    (
        Column("time_s", "Time (s)", "Seconds from the start of the exposure."),
        Column("mass_g", "Mass (g)", "Mean mass of the runs with a value."),
        Column("mass_g_sem", "Mass (g) SE", "Standard error of the mean between runs."),
        Column("mlr", "MLR (kg/m2/s)", "Mean mass loss rate."),
        Column("mlr_sem", "MLR (kg/m2/s) SE", "Standard error of the mean between runs."),
        Column("tc_back_1_k", "TC back 1 (K)", "Mean back-face temperature."),
        Column(
            "tc_back_1_k_sem",
            "TC back 1 (K) SE",
            "Standard error of the mean between runs; empty under 2 runs.",
        ),
        Column(
            "tc_sigma_mean_k",
            "TC sigma_T mean (K)",
            "Mean of the runs' total uncertainty. It is mostly shared calibration, so it does "
            "not shrink with more runs.",
        ),
        Column(
            "tc_combined_se_k",
            "TC back 1 (K) combined SE",
            "Square root of (SE squared + TC sigma_T mean squared).",
        ),
        Column("tc_n", "TC n replicates", "Runs with a temperature at this second."),
        Column("mass_n", "Mass n replicates", "Runs with a mass at this second."),
        Column("mlr_n", "MLR n replicates", "Runs with a mass loss rate at this second."),
        Column(
            "tc_sigma_shared_mean_k",
            "TC sigma shared mean (K)",
            "Mean of the runs' shared uncertainty part.",
        ),
    ),
)
"""A group's average, one row per second."""

AVERAGED_HEADER = tuple(c.name for c in AVERAGE.columns[:10])
"""The columns of ``averaged.csv`` as the research repo reads them."""


def _cavity_columns() -> tuple[Column, ...]:
    cols = [
        Column(
            "time_s",
            "Time (s)",
            "Seconds from the start of the exposure: the bin's mean frame time.",
        ),
        Column("frames", "Frames", "IR frames in the 1 s bin."),
        Column(
            "covered",
            "Covered",
            "1 where the bin has enough frames and its wall and holder bore vary round the "
            "circle as usual.",
        ),
        Column("rms_counts", "Residual rms (counts)", "The model's residual, wall top and bottom."),
        Column(
            "rms_one_level_counts",
            "Residual rms, wall one level (counts)",
            "The model's residual with the wall one level.",
        ),
    ]
    cols.append(
        Column(
            "camera_background_k",
            "Camera-band background (K)",
            "The camera bands' effective background at the nominal camera response.",
        )
    )
    for stem, label in CAVITY_SURFACES:
        cols.append(
            Column(
                f"{stem}_k", f"{label} (K)", f"{label}: radiosity temperature, median over sectors."
            )
        )
        cols.append(Column(f"{stem}_min_k", f"{label} min (K)", f"{label}: the coldest sector."))
        cols.append(Column(f"{stem}_max_k", f"{label} max (K)", f"{label}: the hottest sector."))
    return tuple(cols)


CAVITY_SURFACES = (
    ("wall_one_level", "Insulation bore wall, one level"),
    ("wall_top", "Insulation bore wall, top"),
    ("wall_bottom", "Insulation bore wall, bottom"),
    ("ring_underside_inner", "Insulation underside, inner edge"),
    ("ring_underside_outer", "Insulation underside, outer edge"),
    ("holder_bore_top", "Pedestal bore wall, top"),
    ("holder_bore_bottom", "Pedestal bore wall, bottom"),
    ("holder_underside_inner", "Pedestal underside, inner edge"),
    ("holder_underside_outer", "Pedestal underside, outer edge"),
    ("beyond", "Beyond pedestal"),
    ("face_centre", "Painted face, centre"),
    ("face_edge", "Painted face, at bore edge"),
    ("face_rim", "Painted face, last 4 px"),
    ("anchor", "Anchor ring"),
)
"""The cavity bands' surfaces, by column stem and label."""

CAVITY_BANDS = Table("cavity_bands", "Cavity bands", PRODUCT_CAVITY, _cavity_columns())
"""The cavity bands, one row per 1 s bin."""

RUN_TABLES = {t.key: t for t in (RESULTS, BALANCE, IR_FRAMES, CAVITY_BANDS)}
GROUP_TABLES = {AVERAGE.key: AVERAGE}


def _attached(product: pl.DataFrame) -> pl.Series:
    """The stored fraction (results made before the attached region was dropped), else 1."""
    if ATTACHED in product.columns:
        return product[ATTACHED]
    valid = pl.col("tc_back_1_k").is_finite()
    one = pl.when(valid).then(pl.lit(1.0)).otherwise(pl.lit(None, dtype=pl.Float64))
    return product.select(one.alias(ATTACHED)).to_series()


def legacy_table(product: pl.DataFrame) -> pl.DataFrame:
    """The 1 s product's first 18 columns as ``<run_id>_detailed.csv`` has always held them.

    ``Time (s)`` is whole seconds, the two flags whole numbers when every row has
    one, and ``TC attached fraction`` 1 where the temperature is valid.
    """
    time = product["time_s"]
    whole = time.round(0)
    time_col = whole.cast(pl.Int64) if bool((time == whole).all()) else time
    columns = [time_col.alias(LEGACY_HEADER[0])]
    for column in RESULTS.columns[1:18]:
        source = column.source
        col = (_attached(product) if source == ATTACHED else product[source]).alias(column.name)
        if source in FLAGS and bool(col.is_finite().all()):
            col = col.cast(pl.Int64)
        columns.append(col)
    return pl.DataFrame(columns)


def averaged_table(average: pl.DataFrame) -> pl.DataFrame:
    """The average's first 10 columns as ``averaged.csv`` has always held them (all floats)."""
    return pl.DataFrame(
        [average[c.source].cast(pl.Float64).alias(c.name) for c in AVERAGE.columns[:10]]
    )


def _rest(table: Table, product: pl.DataFrame, skip: int) -> list[pl.Series]:
    out = []
    for column in table.columns[skip:]:
        if column.source not in product.columns:
            continue
        series = product[column.source]
        if series.dtype == pl.Boolean:
            series = series.cast(pl.Int8)
        if column.source == "t_ns":
            series = series.cast(pl.Float64) / 1e9
        out.append(series.alias(column.name))
    return out


def build(table: Table, revision: Revision) -> pl.DataFrame:
    """The table of a revision, under its exported names.

    Raises:
        CapaAnalyzeError: The revision does not have this table.
    """
    if table.product not in revision.manifest.get("files", {}):
        raise CapaAnalyzeError(missing(table, revision))
    product = revision.table(table.product)
    if table is RESULTS:
        return legacy_table(product).hstack(_rest(table, product, 18))
    if table is AVERAGE:
        return averaged_table(product).hstack(_rest(table, product, 10))
    return pl.DataFrame(_rest(table, product, 0))


def has(table: Table, revision: Revision) -> bool:
    """True when the revision has this table."""
    return table.product in revision.manifest.get("files", {})


def missing(table: Table, revision: Revision) -> str:
    """Why a revision has no such table, in one sentence."""
    what = {
        "results": "no results; process the run first",
        "balance": "no balance readings; process the run first",
        "ir_frames": "no IR data",
        "cavity_bands": "no cavity bands (the stage did not fit the run, or the run was "
        "processed before it existed)",
        "average": "no average; average the group first",
    }[table.key]
    return f"Revision {revision.rev_id} has {what}."


def columns_of(table: Table, revision: Revision) -> int | None:
    """How many columns the exported table will have, from the revision's manifest."""
    facts = revision.manifest.get("files", {}).get(table.product, {})
    present = facts.get("columns")
    if not isinstance(present, list):
        return None
    n = len(table.names(present))
    if table is RESULTS and ATTACHED not in present:
        n += 1
    return n


__all__ = [
    "AVERAGE",
    "AVERAGED_HEADER",
    "BALANCE",
    "CAVITY_BANDS",
    "CAVITY_SURFACES",
    "GROUP_TABLES",
    "IR_FRAMES",
    "LEGACY_HEADER",
    "RESULTS",
    "RUN_TABLES",
    "Column",
    "Table",
    "averaged_table",
    "build",
    "columns_of",
    "has",
    "legacy_table",
    "missing",
]
