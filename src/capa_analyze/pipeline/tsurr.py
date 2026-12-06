"""The back boundary's surroundings temperature for an inverse model, per run.

```
camera-band table, cavity table, back face ─► drive per row ─► wall model (three versions)
          ─► each tied to the camera's one-level wall, every 10 s ─► G and T_surr, two receivers
          ─► 1 s rows, the range                                    keyed: wall_model
```

- **Runs:** coupon runs whose cavity bands stage ran (the inverse model is a
  coupon's); the stage's camera-band table and cavity table, and the exported
  back face (``tc_back_1_k``).
- **The drive** (:class:`~capa_analyze.methods.cavity.wall.Drive`) at each row:
  the foil at the back face's temperature; the face's radiosity from the
  paint's exchange emissivity (all wavelengths) and the run's emissivity curve
  (the camera's band) with the camera bands' background; the holder bore from
  the camera; the cavity below from the band table's cooled tube and open end
  as the region sees them; the cup at the holder bore's mean, the room at the
  cup before heating.
- **The wall** (:mod:`~capa_analyze.methods.cavity.wall`): its nominal, and two
  versions whose shapes differ under the tie (the ring's outer side free of the
  cup; the cup heated from its flange, 1.6 times its rise). Every 10 s each is
  shifted over its whole depth until its in-band mean equals the camera's
  one-level wall (the tie).
- **T_surr** over the receiver's first-hit view factors
  (:mod:`~capa_analyze.methods.cavity.tsurr`): the exported back face's pixels,
  and beside it the whole bore disc.
- **The range**, provisional until thermocouples on the bore wall measure its
  shape: low the least of the versions and of the nominal tied to the camera's
  wall less its geometry's one standard uncertainty; high the most of the
  versions and of the nominal tied to the camera's wall raised by the wood wall's
  reading doubt (:data:`~capa_analyze.pipeline.cavity.WOOD_WALL_LOW_K`: on wood
  the one-level wall reads low).
- **The check:** the ring underside's inner edge, the camera's against the
  model's like for like (a straight line in radius over the model's underside),
  reported as information (``CAVITY_UNDERSIDE_GAP``).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from capa_analyze.core.quality import QaCode, QaItem, Severity
from capa_analyze.methods.cavity import tsurr as ts_mod
from capa_analyze.methods.cavity import wall as wall_mod
from capa_analyze.methods.cavity.viewfactors import cavity_bands, receiver_rows, region_weights
from capa_analyze.methods.radiometry import planck
from capa_analyze.methods.radiometry.background import BandTable
from capa_analyze.pipeline.cavity import SHIFT_INPUTS, WOOD_WALL_LOW_K, CavityResult
from capa_analyze.pipeline.products import WALL_MODEL, ProductStore, array_digest, product_key

Array = NDArray[np.float64]

TSURR_VERSION = 2
"""Code version in the wall model's key; raise it when a change moves its numbers."""
PAINT_EXCHANGE_EPS = 0.917
"""The paint's total emissivity in its exchange with the cavity (the research's)."""
OUTPUT_EVERY_S = 10.0
"""The model's outputs and ties, s."""
DISC_RINGS = 200
"""Equal-area rings of the bore disc receiver."""
VERSIONS: dict[str, dict[str, float | None]] = {
    "nominal": {},
    "outer side free": {"h_outer": 0.0},
    "cup heated 1.6": {"cup_top_rise": 1.6},
}
"""The wall model's versions: the nominal, and the two whose shapes under the tie
bound the others' (the ring's outer contact, the cup's heating)."""
COLUMNS = (
    "time_s",
    "t_surr_k",
    "t_surr_low_k",
    "t_surr_high_k",
    "g_w_m2",
    "t_surr_bore_disc_k",
    "g_bore_disc_w_m2",
    "t_back_k",
    "t_wall_camera_k",
    "t_wall_shift_k",
    "t_holder_bore_top_k",
    "t_holder_bore_bottom_k",
    "t_tube_k",
    "t_open_k",
    "covered",
)
"""The T_surr table's columns, one row per second from the exposure's start."""
RANGE = (
    "provisional: the bore wall's shape is the wall model's, tied to the camera's one-level "
    "wall; low is the least of the model's versions (the ring's outer side free; the cup "
    "heated from its flange) and of the nominal tied to the camera's wall less its geometry's "
    "one standard uncertainty; high is the most of the versions and of the nominal tied to the "
    f"camera's wall raised {WOOD_WALL_LOW_K:g} K (on wood the one-level wall reads up to that "
    "much below the drawn wall average in synthetic wood images; the same allowance is provisional for other coupons)"
)


@dataclass
class TsurrResult:
    """The back boundary's T_surr for one run.

    Attributes:
        ran: Whether it was made.
        why_not: Why not, in words.
        table: One row per second (:data:`COLUMNS`), or None.
        facts: The receivers' view factors, the range's definition, the versions,
            the check and the key.
        qa: Findings.
        reused: Whether the model's outputs came from the store.
    """

    ran: bool
    why_not: str | None = None
    table: pl.DataFrame | None = None
    facts: dict[str, Any] = field(default_factory=dict)
    qa: list[QaItem] = field(default_factory=list)
    reused: bool = False


def disc_weights(cavity: CavityResult, names: tuple[str, ...]) -> Array:
    """The whole bore disc's view factors of the bands, in the order of ``names``."""
    geo = cavity.geometry
    assert geo is not None
    bore = 2.0 * geo.bore_radius
    bands = cavity_bands(geo.setup.dims, geo.z_face, bore, anchor=geo.r_anchor is not None)
    rows = receiver_rows(bands, 0.5 * bore)
    radius = 0.5 * bore * np.sqrt((np.arange(DISC_RINGS) + 0.5) / DISC_RINGS)
    weights, _ = region_weights(rows, radius)
    at = {n: i for i, n in enumerate(rows.names)}
    return np.array([weights[at[n]] for n in names])


def _group(names: tuple[str, ...], prefixes: tuple[str, ...]) -> NDArray[np.intp]:
    return np.array([i for i, n in enumerate(names) if n.startswith(prefixes)], dtype=np.intp)


def recorded_board(insulation: str) -> wall_mod.Board | None:
    """The Kaowool grade named in the specimen's insulation record."""
    match = re.search(r"\bkaowool[ -]+(pm|m)\b", insulation, re.IGNORECASE)
    if match is None:
        return None
    return "M" if match[1].upper() == "M" else "PM"


def run_tsurr(
    cavity: CavityResult,
    cavity_table: pl.DataFrame,
    camera_table: BandTable,
    region_w: Array,
    grid_s: Array,
    t_back_k: Array,
    eps_curve: tuple[Array, Array],
    response: dict[str, float],
    products: ProductStore | None,
    *,
    insulation: str = "",
    threads: int = 1,
    cancelled: Callable[[], bool] | None = None,
) -> TsurrResult:
    """The run's T_surr (see the module's description).

    Args:
        cavity: The cavity bands stage's result.
        cavity_table: Its surfaces per row (``temperature_table``).
        camera_table: Its camera-band table.
        region_w: The exported back face's pixels' view factors of the bands.
        grid_s: The 1 s rows, s from the exposure's start.
        t_back_k: The exported back face at those rows, K.
        eps_curve: The run's emissivity curve, temperatures (K) and ε.
        response: The camera's response constants.
        products: The run's keyed products, or None.
        insulation: The specimen record’s description of the insulation rings.
        threads: Threads for the model's versions.
        cancelled: Polled while the model runs.
    """
    geo = cavity.geometry
    assert geo is not None and cavity.setup is not None
    names = camera_table.band_names
    t = camera_table.t_s

    def band(x: Array) -> Array:
        return np.asarray(planck.signal(np.asarray(x, dtype=float), response), dtype=float)

    def band_inv(s: Array) -> Array:
        return np.asarray(planck.temperature(np.asarray(s, dtype=float), response), dtype=float)

    tj = camera_table.t_band_k
    w = np.asarray(camera_table.weights, dtype=float)
    tube, aperture = _group(names, ("cooledwall", "gap_mouth")), _group(names, ("aperture",))
    wt, wa = float(w[tube].sum()), float(w[aperture].sum())
    sb = wall_mod.SIGMA_SB
    tube_j = (w[tube] * sb * tj[:, tube] ** 4).sum(axis=1) / wt
    tube_b = (w[tube] * band(tj[:, tube])).sum(axis=1) / wt
    open_j, open_b = sb * tj[:, aperture[0]] ** 4, band(tj[:, aperture[0]])
    j_deep = (wt * tube_j + wa * open_j) / (wt + wa)
    j_deep_b = (wt * tube_b + wa * open_b) / (wt + wa)
    t_eff = ((w * tj**4).sum(axis=1) / w.sum()) ** 0.25
    t_eff_b = band_inv((w * band(tj)).sum(axis=1) / w.sum())
    t_top = np.interp(t, grid_s, t_back_k, left=np.nan, right=np.nan)
    eps = np.interp(t_top, *eps_curve)
    j_face = PAINT_EXCHANGE_EPS * sb * t_top**4 + (1 - PAINT_EXCHANGE_EPS) * sb * t_eff**4
    j_face_b = eps * band(t_top) + (1 - eps) * band(t_eff_b)

    def col(label: str) -> Array:
        return cavity_table[f"{label}_k"].to_numpy().astype(float)

    hb_top, hb_bottom = col("holder_bore_top"), col("holder_bore_bottom")
    t_cup = 0.5 * (hb_top + hb_bottom)
    series = {
        "t_top": t_top,
        "j_face": j_face,
        "j_face_band": j_face_b,
        "hb_top": hb_top,
        "hb_bottom": hb_bottom,
        "j_deep": j_deep,
        "j_deep_band": j_deep_b,
        "t_cup": t_cup,
    }
    wall_cam = col("wall_one_level")
    sig = [
        cavity_table[c].to_numpy().astype(float)
        for c in cavity_table.columns
        if c.startswith("wall_one_level_d_")
        and SHIFT_INPUTS.get(c[len("wall_one_level_d_") : -2]) == "normal"
    ]
    sigma_geo = np.sqrt(np.sum(np.square(sig), axis=0)) if sig else np.zeros(t.size)
    good = camera_table.covered & np.isfinite(wall_cam) & np.isfinite(sigma_geo)
    good &= np.all([np.isfinite(v) for v in series.values()], axis=0)
    if good.sum() < 10:
        return TsurrResult(
            False,
            "the back face and the cavity bands overlap on fewer than 10 rows, so the wall "
            "model has nothing to run on",
        )
    tg = t[good]
    sg = {k: v[good] for k, v in series.items()}
    cold = camera_table.covered & (t < 0) & np.isfinite(t_cup)
    t_room = (
        float(np.median(t_cup[cold])) if cold.any() else float(np.median(tj[good, aperture[0]]))
    )

    def drive_at(x: float) -> wall_mod.Drive:
        v = {k: float(np.interp(x, tg, s)) for k, s in sg.items()}
        return wall_mod.Drive(t_room=t_room, **v)

    high = WOOD_WALL_LOW_K

    def target(values: Array) -> Callable[[float], float]:
        signal = band(values[good])

        def at(x: float) -> float:
            if not tg[0] <= x <= tg[-1]:
                return math.nan
            return float(np.interp(x, tg, signal))

        return at

    board = recorded_board(insulation)
    settings = wall_mod.WallSettings(board=board or "PM")
    inputs = {
        "series": cavity.keys.get("cavity_series"),
        "band_table": array_digest(t, tj, w, camera_table.covered),
        "bands": list(names),
        "geometry": asdict(geo),
        "wall_targets": array_digest(wall_cam, sigma_geo),
        "drive": array_digest(tg, *sg.values()),
        "room_k": t_room,
        "back_face": array_digest(np.asarray(grid_s, float), np.asarray(t_back_k, float)),
        "receiver": array_digest(np.asarray(region_w, float)),
        "eps_curve": array_digest(*(np.asarray(a, float) for a in eps_curve)),
        "response": response,
        "settings": {k: v for k, v in vars(settings).items()},
        "versions": VERSIONS,
        "wall_high_k": high,
        "version": TSURR_VERSION,
    }
    key = product_key(WALL_MODEL, inputs)
    out = products.get_table(WALL_MODEL, key) if products is not None else None
    reused = out is not None
    disc = disc_weights(cavity, names)
    if out is None:
        z_top = geo.z_bore_top
        model_of = {
            name: wall_mod.WallModel(cavity.setup.dims, geo.bore_radius, z_top, band)
            for name in VERSIONS
        }

        def one(name: str) -> wall_mod.WallRecord:
            s = wall_mod.WallSettings(**{**vars(settings), **VERSIONS[name]})
            targets = {"camera": target(wall_cam)}
            if name == "nominal":
                targets["high"] = target(wall_cam + high)
                targets["low"] = target(wall_cam - sigma_geo)
            return wall_mod.simulate(
                model_of[name], tg, drive_at, s, targets, every=OUTPUT_EVERY_S, cancelled=cancelled
            )

        with ThreadPoolExecutor(max(1, min(threads, len(VERSIONS)))) as ex:
            records = dict(zip(VERSIONS, ex.map(one, VERSIONS), strict=True))
        receiver = np.asarray(region_w, dtype=float)
        out = _outputs(records, tg, tj[good], receiver, disc, names, band_inv)
        if products is not None:
            products.put_table(WALL_MODEL, key, out, {"inputs": inputs})
    # The drive can bridge an interruption for the wall's thermal history. An
    # exported second still needs measured inputs and an available camera tie.
    support = camera_table.coverage_at(grid_s, good)
    table = _rows(
        out,
        np.asarray(grid_s, dtype=float),
        t,
        t_back_k,
        support,
        wall_cam,
        hb_top,
        hb_bottom,
        tj,
        tube,
        aperture,
        w,
    )
    # The ring underside's inner edge like for like: the camera's against a straight
    # line in radius over the model's underside.
    at = out["time_s"].to_numpy()
    underside = np.where(good, col("ring_underside_inner"), np.nan)
    gap = (
        np.interp(at, t, underside, left=np.nan, right=np.nan) - out["underside_model_k"].to_numpy()
    )
    facts: dict[str, Any] = {
        "receiver": "the exported back face's pixels (the run's region after its filter)",
        "view_factors": dict(zip(names, (float(x) for x in region_w), strict=True)),
        "bore_disc_view_factors": dict(zip(names, (float(x) for x in disc), strict=True)),
        "range": RANGE,
        "versions": {k: v for k, v in VERSIONS.items()},
        "paint_exchange_eps": PAINT_EXCHANGE_EPS,
        "room_k": t_room,
        "ring_board": settings.board,
        "ring_board_source": insulation if board is not None else "PM assumed, grade unidentified",
        "room_source": "holder bore before exposure" if cold.any() else "open end",
        "peak_ring_surface_k": out["peak_ring_surface_k"].max(),
        "underside_gap_k": float(np.nanmean(gap)) if np.isfinite(gap).any() else None,
        "key": key,
    }
    return TsurrResult(True, None, table, facts, _qa(facts), reused)


def _outputs(
    records: dict[str, wall_mod.WallRecord],
    t: Array,
    tj: Array,
    w: Array,
    w_disc: Array,
    names: tuple[str, ...],
    band_inv: Callable[[Array], Array],
) -> pl.DataFrame:
    """The model's 10 s outputs: T_surr of each version and tie (``w``: the exported
    back face's view factors), G of both receivers, the nominal's shift, and the
    model's underside at its inner edge."""
    nominal = records["nominal"]
    at = nominal.t_s
    bands = np.column_stack([np.interp(at, t, col, left=np.nan, right=np.nan) for col in tj.T])
    depth = nominal.depth_fraction

    def g_of(wall: Array, weights: Array) -> Array:
        return ts_mod.irradiation(weights, names, bands, wall, depth)

    cols: dict[str, Array] = {"time_s": at}
    g = g_of(nominal.tied["camera"], w)
    cols["g_w_m2"] = g
    cols["t_surr_k"] = ts_mod.t_surr(g)
    g_disc = g_of(nominal.tied["camera"], w_disc)
    cols["g_bore_disc_w_m2"] = g_disc
    cols["t_surr_bore_disc_k"] = ts_mod.t_surr(g_disc)
    cols["t_surr_model_k"] = ts_mod.t_surr(g_of(nominal.j_total, w))
    lows = [g, g_of(nominal.tied["low"], w)]
    highs = [g, g_of(nominal.tied["high"], w)]
    for name, rec in records.items():
        if name == "nominal":
            continue
        v = g_of(rec.tied["camera"], w)
        cols[f"t_surr_{name.replace(' ', '_').replace('.', '')}_k"] = ts_mod.t_surr(v)
        lows.append(v)
        highs.append(v)
    cols["g_low_w_m2"] = np.minimum.reduce(lows)
    cols["g_high_w_m2"] = np.maximum.reduce(highs)
    cols["peak_ring_surface_k"] = nominal.peak_surface_k
    cols["t_wall_shift_k"] = nominal.shift["camera"]
    cols["underside_model_k"] = band_inv(nominal.underside)
    return pl.DataFrame(cols)


def _rows(
    out: pl.DataFrame,
    grid_s: Array,
    t: Array,
    back: Array,
    support: NDArray[np.bool_],
    wall_cam: Array,
    hb_top: Array,
    hb_bottom: Array,
    tj: Array,
    tube: NDArray[np.intp],
    aperture: NDArray[np.intp],
    w: Array,
) -> pl.DataFrame:
    """The 1 s rows: the model's outputs interpolated, the inputs beside them."""
    at = out["time_s"].to_numpy()

    def model(column: str) -> Array:
        values = np.interp(grid_s, at, out[column].to_numpy(), left=np.nan, right=np.nan)
        return np.where(support, values, np.nan)

    def row(values: Array) -> Array:
        return np.interp(grid_s, t, values, left=np.nan, right=np.nan)

    tube_t = (w[tube] * tj[:, tube] ** 4).sum(axis=1) / w[tube].sum()
    cols: dict[str, Any] = {
        "time_s": grid_s,
        "t_surr_k": ts_mod.t_surr(model("g_w_m2")),
        "t_surr_low_k": ts_mod.t_surr(model("g_low_w_m2")),
        "t_surr_high_k": ts_mod.t_surr(model("g_high_w_m2")),
        "g_w_m2": model("g_w_m2"),
        "t_surr_bore_disc_k": ts_mod.t_surr(model("g_bore_disc_w_m2")),
        "g_bore_disc_w_m2": model("g_bore_disc_w_m2"),
        "t_back_k": back,
        "t_wall_camera_k": row(wall_cam),
        "t_wall_shift_k": model("t_wall_shift_k"),
        "t_holder_bore_top_k": row(hb_top),
        "t_holder_bore_bottom_k": row(hb_bottom),
        "t_tube_k": row(tube_t**0.25),
        "t_open_k": row(tj[:, aperture[0]]),
    }
    finite = np.all([np.isfinite(cols[c]) for c in COLUMNS[1:-1]], axis=0)
    cols["covered"] = finite
    return pl.DataFrame(cols).select(COLUMNS)


UNDERSIDE_GAP_K = 10.0
"""The ring underside's inner edge, the camera's against the model's, beyond which
the check says so (information: the model's wall or the camera's corner is off)."""


def _qa(facts: dict[str, Any]) -> list[QaItem]:
    gap = facts.get("underside_gap_k")
    qa = []
    peak = facts.get("peak_ring_surface_k")
    if peak is not None and peak > wall_mod.EPS_BAND_MAX_MEASURED_K:
        qa.append(
            QaItem(
                code=QaCode.CAVITY_EMISSIVITY_RANGE,
                severity=Severity.INFO,
                stage="ir",
                message=f"The modelled ring surface reaches {peak:.1f} K, above the measured "
                "in-band emissivity range. Treat the tied boundary as provisional there.",
                value=round(peak, 2),
                limit=wall_mod.EPS_BAND_MAX_MEASURED_K,
            )
        )
    if gap is None or abs(gap) <= UNDERSIDE_GAP_K:
        return qa
    qa.append(
        QaItem(
            code=QaCode.CAVITY_UNDERSIDE_GAP,
            severity=Severity.INFO,
            stage="ir",
            message=(
                f"The ring underside's inner edge reads {gap:+.1f} K from the wall model's, "
                f"like for like (limit {UNDERSIDE_GAP_K:g} K, the run's mean): the model's wall "
                "or the camera's reading of the underside is off, and thermocouples there would "
                "say which. T_surr is labelled provisional; nothing stops."
            ),
            value=round(gap, 2),
            limit=UNDERSIDE_GAP_K,
        )
    )
    return qa


__all__ = ["COLUMNS", "RANGE", "TSURR_VERSION", "TsurrResult", "disc_weights", "run_tsurr"]
