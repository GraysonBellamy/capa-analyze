"""Paint emissivity extraction: rows in, an emissivity entry's table out.

A slug run gives one row per thermocouple sample: the slug temperature, the
ROI signal and its standard error, the effective background from the cavity
field, the air and mirror temperatures, and the cavity surfaces' share of the
1 sigma. :func:`extract` solves each row's emissivity and 1 sigma with a
camera entry and a mirror entry (``methods.calibration.emissivity``), and
:func:`table_csv` writes the valid rows as an emissivity entry's table.

The rows come from production's extraction (``rows_from_production``: its
``extract_emissivity.csv``, because the MDH runs are TDMS and ``.seq``
recordings this package does not read) or from an existing entry
(``rows_from_entry``), to re-extract its curve with a new calibration. An
entry's rows keep their effective background, which the cavity field made
with the calibration of its day; a curve re-extracted with another one
shifts that background by the difference of the two readings, which this
leaves out (as the Monte Carlo's re-extraction does).

The settings with production's values are the ``emissivity_slug`` preset.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.instrument import CameraEntry, LoadedEntry, MirrorEntry, read_paint_rows
from capa_analyze.instrument.models import EmissivityEntry
from capa_analyze.methods.calibration import emissivity as em
from capa_analyze.pipeline.threads import one_blas_thread

FloatArray = NDArray[np.float64]

TABLE_COLUMNS = (
    "t_s",
    "T_tc_K",
    "s_tot",
    "s_tot_sem",
    "eps",
    "eps_1sigma",
    "T_amb_eff_K",
    "T_atm_K",
    "T_mirror_K",
    "eps_1sigma_surfaces",
)
"""Columns of a new entry's table: the registry's paint columns and the surfaces term."""


class SlugSettings(BaseModel):
    """How a slug run is reduced. Defaults are production's.

    Attributes:
        min_delta_k: A row is valid when the slug is this far above its background, K.
        blocks: Blocks the 1 sigma is evaluated in.
        sigma_t_mirr_k: 1 sigma of the mirror temperature, K.
        sigma_t_atm_k: 1 sigma of the air temperature, K.
        sigma_rh_percent: 1 sigma of the humidity, %.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_delta_k: float = em.MIN_DELTA_T_K
    blocks: int = em.SIGMA_BLOCKS
    sigma_t_mirr_k: float = em.SIGMA_T_MIRR_K
    sigma_t_atm_k: float = em.SIGMA_T_ATM_K
    sigma_rh_percent: float = em.SIGMA_RH_PERCENT


PRESETS: dict[str, SlugSettings] = {"emissivity_slug": SlugSettings()}


@dataclass(frozen=True, eq=False)
class SlugRows:
    """A slug run's rows.

    Attributes:
        t_s: Time of each row, s.
        t_tc_k: Slug thermocouple, K.
        s_tot: ROI signal, counts.
        s_tot_sem: Its standard error, counts.
        t_amb_eff_k: Effective background, K.
        t_atm_k: Air temperature along the path, K.
        t_mirror_k: Mirror temperature, K.
        sigma_surfaces: The cavity surfaces' share of the 1 sigma, or None.
        source: Where the rows came from.
    """

    t_s: FloatArray
    t_tc_k: FloatArray
    s_tot: FloatArray
    s_tot_sem: FloatArray
    t_amb_eff_k: FloatArray
    t_atm_k: FloatArray
    t_mirror_k: FloatArray
    sigma_surfaces: FloatArray | None
    source: str

    def __len__(self) -> int:
        return int(self.t_s.size)


def rows_from_production(path: Path) -> SlugRows:
    """The rows of production's ``extract_emissivity.csv``, every row (valid or not).

    Raises:
        CapaAnalyzeError: A column is missing.
    """
    df = pl.read_csv(path)
    need = ("t_s", "T_tc_K", "s_tot", "s_tot_sem", "T_amb_eff_K", "T_atm_K", "T_mirror_K")
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise CapaAnalyzeError(f"{path} lacks the columns {', '.join(missing)}")

    def col(name: str) -> FloatArray:
        return np.asarray(df[name].to_numpy(), dtype=np.float64)

    return SlugRows(
        t_s=col("t_s"),
        t_tc_k=col("T_tc_K"),
        s_tot=col("s_tot"),
        s_tot_sem=col("s_tot_sem"),
        t_amb_eff_k=col("T_amb_eff_K"),
        t_atm_k=col("T_atm_K"),
        t_mirror_k=col("T_mirror_K"),
        sigma_surfaces=col("eps_1sigma_surfaces") if "eps_1sigma_surfaces" in df.columns else None,
        source=str(path),
    )


def rows_from_entry(loaded: LoadedEntry) -> tuple[SlugRows, FloatArray]:
    """An emissivity entry's rows and their stored 1 sigma."""
    rows = read_paint_rows(loaded)
    extra = rows.extra
    return (
        SlugRows(
            t_s=extra.get("t_s", np.arange(len(rows), dtype=np.float64)),
            t_tc_k=rows.t_tc_k,
            s_tot=rows.s_tot,
            s_tot_sem=extra.get("s_tot_sem", np.zeros(len(rows))),
            t_amb_eff_k=rows.t_amb_eff_k,
            t_atm_k=rows.t_atm_k,
            t_mirror_k=rows.t_mirror_k,
            sigma_surfaces=extra.get("eps_1sigma_surfaces"),
            source=loaded.id,
        ),
        rows.eps_1sigma,
    )


@dataclass(frozen=True, eq=False)
class SlugExtraction:
    """The rows' emissivity under one camera and mirror entry.

    Attributes:
        rows: The input rows.
        eps: Emissivity of each row.
        tau_half: Half-path transmission of each row.
        sigma_radiometric: The propagated 1 sigma.
        sigma: Total 1 sigma (with the surfaces' term when the rows have it).
        valid: Rows a lookup may use.
        camera: The camera entry used.
        mirror: The mirror entry used.
        rh_percent: Humidity of the run, %.
        distance_m: Total path, m.
    """

    rows: SlugRows
    eps: FloatArray
    tau_half: FloatArray
    sigma_radiometric: FloatArray
    sigma: FloatArray
    valid: NDArray[np.bool_]
    camera: CameraEntry
    mirror: MirrorEntry
    rh_percent: float
    distance_m: float


@one_blas_thread
def extract(
    rows: SlugRows,
    camera: CameraEntry,
    mirror: MirrorEntry,
    *,
    rh_percent: float,
    distance_m: float,
    settings: SlugSettings | None = None,
) -> SlugExtraction:
    """Each row's emissivity and 1 sigma with ``camera``'s response and ``mirror``'s reflectance."""
    settings = settings or SlugSettings()
    response = dict(camera.response)
    eps, tau = em.per_sample(
        rows.s_tot,
        response,
        t_obj_k=rows.t_tc_k,
        t_amb_k=rows.t_amb_eff_k,
        t_atm_k=rows.t_atm_k,
        t_mirr_k=rows.t_mirror_k,
        rho=mirror.rho,
        rh_percent=rh_percent,
        distance_m=distance_m,
    )
    sigma_rad = em.blockwise_sigma(
        rows.s_tot,
        rows.s_tot_sem,
        response,
        t_obj_k=rows.t_tc_k,
        t_amb_k=rows.t_amb_eff_k,
        t_atm_k=rows.t_atm_k,
        t_mirr_k=rows.t_mirror_k,
        rho=mirror.rho,
        rh_percent=rh_percent,
        distance_m=distance_m,
        sigma_rho=mirror.sigma_rho,
        blocks=settings.blocks,
        sigma_t_mirr_k=settings.sigma_t_mirr_k,
        sigma_t_atm_k=settings.sigma_t_atm_k,
        sigma_rh_percent=settings.sigma_rh_percent,
        cal_params=list(camera.fitted),
        cal_covariance=camera.covariance_matrix(),
    )
    sigma = sigma_rad if rows.sigma_surfaces is None else np.hypot(sigma_rad, rows.sigma_surfaces)
    return SlugExtraction(
        rows=rows,
        eps=eps,
        tau_half=tau,
        sigma_radiometric=sigma_rad,
        sigma=np.asarray(sigma, dtype=np.float64),
        valid=em.valid_rows(eps, rows.t_tc_k, rows.t_amb_eff_k, settings.min_delta_k),
        camera=camera,
        mirror=mirror,
        rh_percent=rh_percent,
        distance_m=distance_m,
    )


def surfaces_from(stored_sigma: FloatArray, radiometric: FloatArray) -> FloatArray:
    """The surfaces' term of a stored 1 sigma, given its radiometric part."""
    return np.asarray(np.sqrt(np.clip(stored_sigma**2 - radiometric**2, 0.0, None)))


def table_csv(x: SlugExtraction) -> str:
    """The valid rows as an emissivity entry's table, values written in full (``repr``)."""
    r = x.rows
    keep = x.valid
    surfaces = r.sigma_surfaces if r.sigma_surfaces is not None else np.zeros(len(r))
    columns: dict[str, FloatArray] = {
        "t_s": r.t_s,
        "T_tc_K": r.t_tc_k,
        "s_tot": r.s_tot,
        "s_tot_sem": r.s_tot_sem,
        "eps": x.eps,
        "eps_1sigma": x.sigma,
        "T_amb_eff_K": r.t_amb_eff_k,
        "T_atm_K": r.t_atm_k,
        "T_mirror_K": r.t_mirror_k,
        "eps_1sigma_surfaces": surfaces,
    }
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(TABLE_COLUMNS)
    for i in np.flatnonzero(keep):
        values = [float(columns[c][i]) for c in TABLE_COLUMNS]
        if not all(np.isfinite(values)):
            raise CapaAnalyzeError(f"row {i} is valid but holds a value that is not finite")
        w.writerow([repr(v) for v in values])
    return buf.getvalue()


def entry_data(
    x: SlugExtraction,
    *,
    entry_id: str,
    table: str,
    measured_on: str,
    applies_from: str,
    description: str,
    source: dict[str, str],
) -> dict[str, object]:
    """The fields of an emissivity entry for an extraction."""
    data: dict[str, object] = {
        "id": entry_id,
        "kind": "emissivity",
        "measured_on": measured_on,
        "applies_from": applies_from,
        "description": description,
        "source": source,
        "table": table,
        "calibration": x.camera.id,
        "rho": x.mirror.rho,
        "rh_percent": x.rh_percent,
        "distance_m": x.distance_m,
        "rows": int(x.valid.sum()),
    }
    EmissivityEntry.model_validate(data)
    return data


__all__ = [
    "PRESETS",
    "TABLE_COLUMNS",
    "SlugExtraction",
    "SlugRows",
    "SlugSettings",
    "entry_data",
    "extract",
    "rows_from_entry",
    "rows_from_production",
    "surfaces_from",
    "table_csv",
]
