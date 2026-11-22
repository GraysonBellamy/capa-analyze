"""Wall thermocouples, the heater reading and the room sensors.

The wall and heater columns of the 1 s product follow production: the inner
wall's samples between the first and last balance samples of the exposure
window, on seconds from the first (microsecond stamps), interpolated to the
grid; the outer wall on the inner wall's times; the heater controller's
reading interpolated to the inner wall's times. The NI 9214 corrections are
then applied to the two walls by the run's timing mode (never to the heater).

The room air (temperature, humidity, pressure) is the median of the room
sensors over a method window (``baseline`` by default).

Production: ``scripts/capa_bundle.py`` (``wall_temperatures``, ``ambient``)
and ``scripts/capa_ir_uncertainty/write_processed.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from capa_analyze.bundle import Run
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.core.quality import QaCode, QaItem, Severity
from capa_analyze.core.series import Series
from capa_analyze.instrument import ThermocoupleEntry
from capa_analyze.methods.thermocouples import ni9214

STAGE = "thermocouples"
US = 1_000_000

Array = NDArray[np.float64]


def to_kelvin(series: Series) -> Array:
    """Values of a temperature channel in kelvin (``degC`` gets ``+ 273.15``).

    Raises:
        CapaAnalyzeError: The channel is not a temperature.
    """
    unit = series.unit
    if unit == "degC":
        return np.asarray(series.values + 273.15, dtype=np.float64)
    if unit == "K":
        return np.asarray(series.values, dtype=np.float64)
    if unit == "degF":
        return np.asarray((series.values - 32.0) / 1.8 + 273.15, dtype=np.float64)
    raise CapaAnalyzeError(f"channel {series.name} is in {unit!r}, not a temperature")


@dataclass(frozen=True, eq=False)
class WallRecord:
    """The inner wall over the exposure window, production's way.

    Attributes:
        t_s: Seconds from the first exposure sample (microsecond stamps).
        inner_k: Inner wall, as recorded, K.
        outer_k: Outer wall on the inner wall's times, as recorded, K.
        heater_k: Heater controller on the inner wall's times, K.
        mode: NI timing mode, or None when the bundle does not say.
    """

    t_s: Array
    inner_k: Array
    outer_k: Array | None
    heater_k: Array | None
    mode: str | None
    qa: list[QaItem] = field(default_factory=list)


def wall_record(run: Run, span_us: tuple[int, int], anchor_us: int) -> WallRecord:
    """The wall and heater channels over the exposure window.

    Raises:
        CapaAnalyzeError: The run has no inner-wall channel.
    """
    try:
        inner = run.role("inner_wall")
    except KeyError as exc:
        raise CapaAnalyzeError(f"No inner-wall thermocouple: {exc}") from exc
    vi = to_kelvin(inner)
    ti = inner.t_ns
    qa: list[QaItem] = []
    outer_k = None
    try:
        outer = run.role("outer_wall")
        vo = to_kelvin(outer)
        if not np.array_equal(ti, outer.t_ns):
            vo = np.interp(ti, outer.t_ns, vo)
        outer_k = vo
    except KeyError:
        qa.append(_missing("outer wall"))
    heater_all = None
    th = None
    try:
        heater = run.role("heater")
        heater_all = to_kelvin(heater)
        th = heater.t_ns
    except KeyError:
        qa.append(_missing("heater"))
    dt_us = anchor_us + ti // 1000
    m = (dt_us >= span_us[0]) & (dt_us <= span_us[1])
    t_rel = (dt_us[m] - span_us[0]).astype(np.float64) / US
    heater_k = None
    if heater_all is not None and th is not None:
        heater_k = np.interp(ti[m], th, heater_all)
    mode = run.thermocouple_timing_mode
    if mode is None:
        qa.append(
            QaItem(
                QaCode.TC_TIMING_MODE_UNKNOWN,
                Severity.WARNING,
                "The bundle does not say which timing mode the NI thermocouples used; only "
                "the cold-junction correction is applied to the walls.",
                stage=STAGE,
            )
        )
    return WallRecord(
        t_s=t_rel,
        inner_k=vi[m],
        outer_k=None if outer_k is None else outer_k[m],
        heater_k=heater_k,
        mode=mode,
        qa=qa,
    )


def _missing(what: str) -> QaItem:
    return QaItem(
        QaCode.BUNDLE_FILE_MISSING,
        Severity.WARNING,
        f"The run has no {what} channel; its column is empty.",
        stage=STAGE,
    )


def correct(values: Array, role: str, mode: str | None, entry: ThermocoupleEntry) -> Array:
    """NI 9214 correction of one wall role (``inner_wall`` or ``outer_wall``)."""
    tc = entry.roles.get(role)
    tc_type = tc.type if tc is not None else entry.default_type
    hs = tc.high_speed_uv if tc is not None else None
    if hs is None and tc_type == "K":
        hs = entry.default_k_uv
    return ni9214.correct(
        values,
        tc_type,
        mode or "high-resolution",
        cold_junction_error_k=entry.cold_junction_error_k,
        cold_junction_ref_c=entry.cold_junction_ref_c,
        high_speed_uv=hs,
        apply_modes=entry.apply_modes,
    )


def grid_columns(record: WallRecord, grid_s: Array, entry: ThermocoupleEntry) -> dict[str, Array]:
    """``inner_wall_k``, ``outer_wall_k`` and ``heater_k`` on the 1 s grid."""
    nan = np.full(grid_s.shape, np.nan)
    if record.t_s.size == 0:
        return {"inner_wall_k": nan, "outer_wall_k": nan.copy(), "heater_k": nan.copy()}
    inner = correct(np.interp(grid_s, record.t_s, record.inner_k), "inner_wall", record.mode, entry)
    outer = (
        nan.copy()
        if record.outer_k is None
        else correct(
            np.interp(grid_s, record.t_s, record.outer_k), "outer_wall", record.mode, entry
        )
    )
    heater = (
        nan.copy() if record.heater_k is None else np.interp(grid_s, record.t_s, record.heater_k)
    )
    return {"inner_wall_k": inner, "outer_wall_k": outer, "heater_k": heater}


@dataclass(frozen=True, slots=True)
class RoomAir:
    """The room air over a window: medians of the sensors."""

    t_k: float
    rh_percent: float
    p_pa: float
    window: str


def room_air(run: Run, window: str) -> RoomAir | None:
    """Medians of the room sensors over a method window, or None when the run
    lacks the window or the temperature and humidity sensors."""
    if window not in run.windows:
        return None
    w = run.windows[window]
    if w.start_ns is None or w.end_ns is None:
        return None
    t0, t1 = w.start_ns / 1e9, w.end_ns / 1e9
    out: dict[str, float] = {}
    for key, role in (
        ("t", "ambient_temperature"),
        ("rh", "ambient_humidity"),
        ("p", "ambient_pressure"),
    ):
        try:
            s = run.role(role)
        except KeyError:
            if key == "p":
                out[key] = float("nan")
                continue
            return None
        v = to_kelvin(s) if key == "t" else np.asarray(s.values, dtype=np.float64)
        sel = (s.t_ns / 1e9 >= t0) & (s.t_ns / 1e9 <= t1)
        out[key] = float(np.median(v[sel])) if sel.any() else float("nan")
    if not (np.isfinite(out["t"]) and np.isfinite(out["rh"])):
        return None
    return RoomAir(out["t"], out["rh"], out["p"], window)


def facts(record: WallRecord, entry: ThermocoupleEntry) -> dict[str, Any]:
    """Provenance of the wall columns."""
    return {
        "timing_mode": record.mode,
        "inner_wall_offset_uv": ni9214.total_offset_uv(
            "K",
            record.mode or "high-resolution",
            cold_junction_error_k=entry.cold_junction_error_k,
            cold_junction_ref_c=entry.cold_junction_ref_c,
            high_speed_uv=entry.roles["inner_wall"].high_speed_uv
            if "inner_wall" in entry.roles
            else entry.default_k_uv,
            apply_modes=entry.apply_modes,
        ),
        "samples": int(record.t_s.size),
    }


__all__ = [
    "STAGE",
    "RoomAir",
    "WallRecord",
    "correct",
    "facts",
    "grid_columns",
    "room_air",
    "to_kelvin",
    "wall_record",
]
