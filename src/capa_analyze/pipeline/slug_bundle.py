"""A slug run that capa recorded: the rows of :mod:`pipeline.slug` from its bundle.

capa's ``slug_holds`` experiment heats a copper slug, both faces painted, in
the sample cup through five heater holds. The camera sees its underside
through the fold mirror; the slug thermocouple (role ``slug_temperature``),
its tip under the centre of the face, is the reference. Every step is tagged
``slug win=<name>``: ``baseline``, ``approach``, ``hold``, ``purge``,
``hold_after_purge``, ``cooldown``.

:func:`rows_from_bundle`:

1. Resolves the registry for the run's date and camera, as a run's
   temperature does, and checks the recording's range block against the
   calibration.
2. The face: the runs' detector (``methods.roi.detect``) on the variance
   image of every ``overview_stride``-th frame.
3. The region: the pixels within ``radius_mm`` of the thermocouple tip (the
   face's centre unless given), less those that do not heat as the paint
   does. A pixel whose rise from the cold baseline to the hottest window of
   the table differs from the face's median rise by more than
   ``uniform_tolerance`` is left out, with every pixel within
   ``exclude_margin_px`` row and column steps of it: the retainer plates
   that hold the thermocouple in.
4. Every timed frame's mean raw signal over the region (the runs' frame
   pass), frames with a saturated pixel left out.
5. One row per slug thermocouple sample. The frames within half a sample
   interval of it give its signal (their mean) and the signal's standard
   error (their standard deviation over √n). A row with fewer than
   ``min_frames`` frames, as in the camera's shutter gaps, has no signal.
6. The slug and inner wall thermocouples corrected as the walls are (the
   NI 9214 entry, the run's timing mode), and the slug thermocouple's lag
   taken off when ``tc_lag_s`` is given. The air and the mirror at the room
   sensor's temperature, per row, as a run takes them; the humidity, the
   median of the room sensor over the rows of the table's windows.
7. The effective background, as ``background`` says. ``fraction_table``: the
   fraction-table model a run uses without a band table
   (``methods.radiometry.background``), at the slug's temperature, the inner
   wall, and the mirror temperature through the open end; the cavity
   surfaces' 1 sigma term is not modelled (``None``). ``camera_bands``: the
   run's own camera bands (the cavity bands stage, ``pipeline.cavity``, run on
   the slug's frames), seen from the region around the tip, the fraction
   table on rows they do not cover; the surfaces' term is half the spread of
   each row's emissivity with the camera-read bands 15 K low and high.
8. Each row labelled with its method window and that window's number, and
   marked excluded when it falls in one of ``exclude_s`` (left out of the
   table, kept in the outputs).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.ndimage import binary_dilation
from scipy.signal import savgol_filter

from capa_analyze.bundle import Run
from capa_analyze.core.errors import CapaAnalyzeError, InstrumentError
from capa_analyze.core.geometry import EllipseRoi
from capa_analyze.core.series import Series
from capa_analyze.instrument import Instruments, Registry
from capa_analyze.ir.sources import FrameSource
from capa_analyze.methods.calibration import emissivity as em
from capa_analyze.methods.cavity.fit import Ties
from capa_analyze.methods.radiometry import background as bg
from capa_analyze.methods.roi import detect as roi_detect
from capa_analyze.methods.roi.ellipse import ellipse_mask
from capa_analyze.methods.stats.frame_pass import PassContext
from capa_analyze.methods.uncertainty.montecarlo import Atmosphere
from capa_analyze.pipeline import ir as ir_mod
from capa_analyze.pipeline import thermocouples as tcs
from capa_analyze.pipeline.cavity import (
    FaceFacts,
    camera_band_table,
    clean_sectors,
    counts_per_k,
    region_view,
    run_cavity,
    temperature_table,
)
from capa_analyze.pipeline.inputs import band_table_arrays
from capa_analyze.pipeline.products import array_digest
from capa_analyze.pipeline.recipe import resolve
from capa_analyze.pipeline.slug import SlugRows
from capa_analyze.pipeline.sources import open_ir

FloatArray = NDArray[np.float64]
Progress = Callable[[int, int, str], None]
"""``progress(done, total, message)``."""
NS = 1_000_000_000
GAP_S = 0.5
"""A frame-clock step longer than this is a gap (the camera's shutter), s."""


@dataclass(frozen=True)
class BundleSettings:
    """How a slug bundle becomes rows.

    Attributes:
        camera: The IR camera.
        radius_mm: Radius of the region around the thermocouple tip, mm.
        tip_px: The tip's ``(x, y)`` in the image, pixels; None for the face's centre.
        uniform_tolerance: A pixel whose rise differs from the face's median
            rise by more than this fraction is left out.
        exclude_margin_px: Pixels within this many row and column steps of
            those left out are left out too.
        overview_stride: Every this many frames make the variance image.
        image_s: Seconds of frames, at the end of a window, in the cold and hot images.
        min_frames: A row needs at least this many frames.
        tc_lag_s: The slug thermocouple's lag, taken off its readings, s (0 for none).
        exclude_s: Spans of the run's clock, ``(start, end)`` in s as the rows' ``t_s``,
            whose rows stay out of the table.
        background: ``fraction_table`` or ``camera_bands`` (step 7 above).
    """

    camera: str = "ir_cam0"
    radius_mm: float = 5.0
    tip_px: tuple[float, float] | None = None
    uniform_tolerance: float = 0.01
    exclude_margin_px: int = 3
    overview_stride: int = 30
    image_s: float = 60.0
    min_frames: int = 2
    tc_lag_s: float = 0.0
    exclude_s: tuple[tuple[float, float], ...] = ()
    background: Literal["fraction_table", "camera_bands"] = "fraction_table"


@dataclass(frozen=True, eq=False)
class TipRegion:
    """The region around the thermocouple tip.

    Attributes:
        mask: Pixels of the region.
        excluded: Pixels left out for heating unlike the paint (margin included).
        face: The detected face.
        tip: The tip ``(x, y)``, pixels.
        radius_px: The circle's radius, pixels.
        mm_per_px: Image scale, mm per pixel.
        cold: Mean image of the cold window, counts.
        hot: Mean image of the hottest table window, counts.
        cold_window: Name of the cold image's window.
        hot_window: Name and number of the hot image's window.
    """

    mask: NDArray[np.bool_]
    excluded: NDArray[np.bool_]
    face: EllipseRoi
    tip: tuple[float, float]
    radius_px: float
    mm_per_px: float
    cold: FloatArray
    hot: FloatArray
    cold_window: str
    hot_window: str

    def facts(self) -> dict[str, Any]:
        """Plain data for JSON."""
        circle = _circle(self.mask.shape, self.tip, self.radius_px)
        return {
            "tip_px": [round(self.tip[0], 2), round(self.tip[1], 2)],
            "radius_px": round(self.radius_px, 3),
            "radius_mm": round(self.radius_px * self.mm_per_px, 3),
            "pixels": int(self.mask.sum()),
            "circle_pixels": int(circle.sum()),
            "excluded_pixels": int((circle & self.excluded).sum()),
            "face": self.face.model_dump(),
            "cold_window": self.cold_window,
            "hot_window": self.hot_window,
        }


@dataclass(frozen=True, eq=False)
class BundleRows:
    """A slug bundle's rows and how they were made.

    Attributes:
        rows: The rows, labelled with their windows.
        rh_percent: Humidity of the run (median over the table's windows), %.
        distance_m: Total path, m (the rig's).
        instruments: The registry entries resolved for the run.
        region: The region around the thermocouple tip.
        frames: Per timed frame: ``frame``, ``t_s``, ``mean_roi``, ``sd_roi``,
            ``saturated``, ``row`` (-1 when no row takes it).
        row_frames: Frames each row averages.
        t_wall_k: Corrected inner wall of each row, K.
        notes: Things the person should know.
        facts: Provenance.
    """

    rows: SlugRows
    rh_percent: float
    distance_m: float
    instruments: Instruments
    region: TipRegion
    frames: pl.DataFrame
    row_frames: NDArray[np.int64]
    t_wall_k: FloatArray
    notes: list[str] = field(default_factory=list)
    facts: dict[str, Any] = field(default_factory=dict)


def _circle(
    shape: tuple[int, ...], centre: tuple[float, float], radius: float
) -> NDArray[np.bool_]:
    y, x = np.ogrid[: shape[0], : shape[1]]
    return np.asarray((x - centre[0]) ** 2 + (y - centre[1]) ** 2 <= radius**2, dtype=np.bool_)


def tip_region_mask(
    cold: FloatArray,
    hot: FloatArray,
    face: NDArray[np.bool_],
    tip: tuple[float, float],
    radius_px: float,
    tolerance: float,
    margin_px: int,
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """The circle around ``tip`` less the pixels that do not heat as the face does.

    Returns:
        The region and the pixels left out (anywhere in the image).

    Raises:
        CapaAnalyzeError: The face does not heat between the two images.
    """
    rise = np.asarray(hot, dtype=np.float64) - np.asarray(cold, dtype=np.float64)
    median = float(np.median(rise[face]))
    if not median > 0:
        raise CapaAnalyzeError(
            "the face does not heat between the cold and hot images; check the windows"
        )
    off = np.abs(rise / median - 1.0) > tolerance
    if margin_px > 0:
        off = binary_dilation(off, iterations=margin_px)
    excluded = np.asarray(off, dtype=np.bool_)
    region = _circle(cold.shape, tip, radius_px) & ~excluded
    return region, excluded


def _mean_image(source: FrameSource, frames: NDArray[np.int64]) -> FloatArray:
    acc = np.zeros(source.shape, dtype=np.float64)
    n = 0
    for block in source.blocks(frames, 64):
        for f in block:
            acc += f
            n += 1
    if n == 0:
        raise CapaAnalyzeError("no frames to average for the region's images")
    return acc / n


def _role(run: Run, role: str) -> Series:
    try:
        return run.role(role)
    except KeyError as exc:
        raise CapaAnalyzeError(f"{run.run_id}: {exc}") from exc


def window_labels(run: Run, t_ns: NDArray[np.int64]) -> tuple[NDArray[np.str_], NDArray[np.int64]]:
    """The method window of each time (empty outside), and its number from 1."""
    label = np.full(t_ns.size, "", dtype=object)
    number = np.zeros(t_ns.size, dtype=np.int64)
    for w in run.windows:
        if w.start_ns is None or w.end_ns is None or w.end_ns <= w.start_ns:
            continue
        sel = (t_ns >= w.start_ns) & (t_ns < w.end_ns)
        label[sel] = w.name
        number[sel] = w.instance + 1
    return np.asarray(label.astype(str), dtype=np.str_), number


def _image_frames(
    frames: NDArray[np.int64], t_ns: NDArray[np.int64], end_ns: int, seconds: float
) -> NDArray[np.int64]:
    sel = (t_ns > end_ns - seconds * NS) & (t_ns <= end_ns)
    return frames[sel][::2]


def bin_frames(
    t_rows: NDArray[np.int64],
    t_frames: NDArray[np.int64],
    values: FloatArray,
    usable: NDArray[np.bool_],
    min_frames: int,
) -> tuple[FloatArray, FloatArray, NDArray[np.int64], NDArray[np.int64]]:
    """Each row's mean of the frames within half a row interval, and its standard error.

    Returns:
        Mean, standard error (NaN with fewer than ``min_frames`` frames), the
        frame count of each row, and each frame's row (-1 for none).
    """
    n = t_rows.size
    if n == 0:
        empty = np.zeros(0)
        return empty, empty, np.zeros(0, np.int64), np.full(t_frames.size, -1, np.int64)
    half = 0.5 * float(np.median(np.diff(t_rows))) if n > 1 else float(NS)
    j = np.searchsorted(t_rows, t_frames)
    left = np.clip(j - 1, 0, n - 1)
    right = np.clip(j, 0, n - 1)
    nearest = np.where(
        np.abs(t_frames - t_rows[left]) <= np.abs(t_rows[right] - t_frames), left, right
    )
    take = usable & np.isfinite(values) & (np.abs(t_frames - t_rows[nearest]) <= half)
    row_of = np.where(take, nearest, -1).astype(np.int64)
    idx = nearest[take]
    v = values[take]
    count = np.bincount(idx, minlength=n).astype(np.int64)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.bincount(idx, weights=v, minlength=n) / count
        ss = np.bincount(idx, weights=(v - mean[idx]) ** 2, minlength=n)
        sem = np.sqrt(ss / (count - 1)) / np.sqrt(count)
    few = count < max(min_frames, 2)
    mean[few] = np.nan
    sem[few] = np.nan
    return mean, sem, count, row_of


LAG_SLOPE_S = 5.0
"""Span of the quadratic fit that gives the thermocouple's slope for the lag, s."""


def take_off_lag(t_ns: NDArray[np.int64], values: FloatArray, lag_s: float) -> FloatArray:
    """Readings of a first-order lag ``lag_s`` restored: ``T + lag_s · dT/dt``.

    The slope is that of a quadratic fitted over :data:`LAG_SLOPE_S` around
    each sample (Savitzky-Golay), so a sample's noise is not multiplied by
    the lag. Within half that span of the record's ends the readings are
    padded with the end values, so less of the lag is taken off there.
    """
    values = np.asarray(values, dtype=np.float64)
    if lag_s == 0 or values.size < 5:
        return values
    dt = float(np.median(np.diff(t_ns))) / NS
    n = max(5, round(LAG_SLOPE_S / dt) | 1)
    n = min(n, values.size if values.size % 2 else values.size - 1)
    slope = savgol_filter(values, n, 2, deriv=1, delta=dt, mode="nearest")
    return np.asarray(values + lag_s * slope, dtype=np.float64)


def _windows_present(run: Run, windows: tuple[str, ...]) -> list[tuple[str, int, int, int]]:
    """``(name, number, start_ns, end_ns)`` of the run's windows that ``windows`` names."""
    out = []
    for w in run.windows:
        if w.start_ns is None or w.end_ns is None or w.end_ns <= w.start_ns:
            continue
        for spec in windows:
            name, _, n = spec.partition("#")
            if w.name == name and (not n or int(n) == w.instance + 1):
                out.append((w.name, w.instance + 1, w.start_ns, w.end_ns))
                break
    return out


def rows_from_bundle(
    run: Run,
    registry: Registry,
    *,
    windows: tuple[str, ...] = ("hold",),
    settings: BundleSettings | None = None,
    pins: dict[str, str] | None = None,
    cache_dir: Any = None,
    threads: int = 1,
    progress: Progress | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> BundleRows:
    """The rows of a slug run's bundle.

    Args:
        run: The slug run (tagged ``emissivity`` or ``slug``).
        registry: Where the camera, mirror, rig and thermocouple entries come from.
        windows: The windows the table takes rows from (for the hot image and
            the humidity); see :attr:`pipeline.slug.SlugSettings.windows`.
        settings: How the bundle becomes rows.
        pins: ``{kind: entry id}`` to use instead of the entries for the run's date.
        cache_dir: Folder for the frame index cache.
        threads: Threads of the frame pass.
        progress: Called as the frames are read.
        cancelled: Polled between blocks of frames.

    Raises:
        CapaAnalyzeError: Not a slug run, a channel or window missing, the
            registry cannot serve it, or the range block differs.
    """
    settings = settings or BundleSettings()

    def say(done: int, total: int, message: str) -> None:
        if progress is not None:
            progress(done, total, message)

    if run.kind != "emissivity_slug":
        raise CapaAnalyzeError(
            f"{run.run_id} is a {run.kind.replace('_', ' ')} run, not a slug run (its tags lack "
            "'emissivity' and 'slug')"
        )
    slug = _role(run, "slug_temperature")
    inner = _role(run, "inner_wall")
    table_windows = _windows_present(run, windows)
    if not table_windows:
        raise CapaAnalyzeError(
            f"{run.run_id} has no window {', '.join(windows)} (it has {', '.join(run.windows.names)})"
        )
    notes: list[str] = []
    with open_ir(run, settings.camera, cache_dir, cancelled=cancelled) as source:
        if not {"counts", "factory_constants"} <= set(source.capabilities):
            raise CapaAnalyzeError(
                f"{run.run_id}: the IR recording profile is not qualified for calibrated reads"
            )
        header = source.header
        assert header is not None
        try:
            instruments = registry.resolve(
                run.clock.started_utc.date(), camera_serial=header.serial or None, pins=pins
            )
        except InstrumentError as exc:
            raise CapaAnalyzeError(
                f"the instrument registry cannot serve {run.run_id}: {exc}"
            ) from exc
        camera = instruments.camera
        bad = camera.matches_factory(header.factory_constants)
        if bad:
            raise CapaAnalyzeError(
                f"the IR file's factory constants ({', '.join(bad)}) differ from those of "
                f"{camera.id}: it was recorded on another range block"
            )
        frames = np.asarray(source.index.timed, dtype=np.int64)
        t_ns = np.asarray(source.index.t_ns[frames], dtype=np.int64)

        # The face, the cold and hot images, and the region.
        seg = ir_mod.segmentation(instruments)
        images = ir_mod.overview(
            source, frames[:: settings.overview_stride], seg, say=say, cancelled=cancelled
        )
        try:
            face = roi_detect.detect(images["variance"]).roi
        except ValueError as exc:
            raise CapaAnalyzeError(f"the slug's face was not found: {exc}") from exc
        face_mask = ellipse_mask(source.shape, face)
        if "baseline" in run.windows and run.windows["baseline"].end_ns is not None:
            cold_end, cold_name = int(run.windows["baseline"].end_ns), "baseline"
        else:
            cold_end, cold_name = int(t_ns[0] + settings.image_s * NS), "first frames"
        t_slug_raw = tcs.to_kelvin(slug)
        hottest = max(
            table_windows,
            key=lambda w: float(
                np.nanmedian(t_slug_raw[(slug.t_ns >= w[2]) & (slug.t_ns < w[3])])
                if ((slug.t_ns >= w[2]) & (slug.t_ns < w[3])).any()
                else -np.inf
            ),
        )
        say(0, 2, "Region images")
        cold = _mean_image(source, _image_frames(frames, t_ns, cold_end, settings.image_s))
        hot = _mean_image(source, _image_frames(frames, t_ns, hottest[3], settings.image_s))
        say(2, 2, "Region images")
        mm_per_px, _ = ir_mod.face_scale(run, instruments.rig.image_scale, back_layer=False)
        tip = settings.tip_px if settings.tip_px is not None else (face.cx, face.cy)
        radius_px = settings.radius_mm / mm_per_px
        mask, excluded = tip_region_mask(
            cold,
            hot,
            face_mask,
            tip,
            radius_px,
            settings.uniform_tolerance,
            settings.exclude_margin_px,
        )
        if int(mask.sum()) < 10:
            raise CapaAnalyzeError(
                f"the region around the tip at ({tip[0]:.1f}, {tip[1]:.1f}) px keeps "
                f"{int(mask.sum())} pixels once the pixels that heat unlike the paint are left "
                "out; move the tip or widen the radius"
            )
        region = TipRegion(
            mask,
            excluded,
            face,
            (float(tip[0]), float(tip[1])),
            radius_px,
            mm_per_px,
            cold,
            hot,
            cold_name,
            f"{hottest[0]}#{hottest[1]}",
        )

        # Every frame's mean over the region.
        ctx = PassContext(mask, precision="float64", raw_limits=(header.raw_min, header.raw_max))
        stats = ir_mod.frame_counts(
            source, frames, ctx, threads=threads, say=say, cancelled=cancelled
        )
        n_physical = source.index.n_physical
        cavity = (
            _cavity(run, instruments, source, frames, t_ns, face, threads, say, cancelled)
            if settings.background == "camera_bands"
            else None
        )
    mean_roi = np.asarray(stats["mean_roi"], dtype=np.float64)
    saturated = np.asarray(stats["saturated"], dtype=np.int64)

    # Rows: the slug thermocouple's samples over the recording.
    inside = (slug.t_ns >= t_ns[0]) & (slug.t_ns <= t_ns[-1])
    t_rows = np.asarray(slug.t_ns[inside], dtype=np.int64)
    mode = run.thermocouple_timing_mode
    entry = instruments.thermocouples
    t_tc = tcs.correct(t_slug_raw[inside], "slug_temperature", mode, entry)
    if settings.tc_lag_s:
        t_tc = take_off_lag(t_rows, t_tc, settings.tc_lag_s)
        notes.append(
            f"The slug thermocouple's {settings.tc_lag_s:g} s lag is taken off: each reading is "
            "T + lag · dT/dt."
        )
    excluded = np.zeros(t_rows.size, dtype=np.bool_)
    for start, end in settings.exclude_s:
        excluded |= (t_rows >= start * NS) & (t_rows < end * NS)
    if settings.exclude_s:
        spans = ", ".join(f"{a:g}-{b:g}" for a, b in settings.exclude_s)
        notes.append(f"{int(excluded.sum())} rows in {spans} s are left out of the table.")
    s_tot, s_sem, count, row_of = bin_frames(
        t_rows, t_ns, mean_roi, saturated == 0, settings.min_frames
    )
    t_wall = tcs.correct(
        np.interp(t_rows, inner.t_ns, tcs.to_kelvin(inner)), "inner_wall", mode, entry
    )
    rig = instruments.rig.optical_path
    label, number = window_labels(run, t_rows)
    in_table = np.zeros(t_rows.size, dtype=np.bool_)
    for _, _, start, end in table_windows:
        in_table |= (t_rows >= start) & (t_rows < end)
    try:
        room = run.role("ambient_temperature")
        t_room = np.interp(t_rows, room.t_ns, tcs.to_kelvin(room))
        room_source = room.name
    except KeyError:
        t_room = np.full(t_rows.size, rig.t_atm_k_default)
        room_source = "rig default"
        notes.append(
            f"No room temperature sensor: the air and mirror are taken at the rig's "
            f"{rig.t_atm_k_default:.2f} K."
        )
    try:
        hum = run.role("ambient_humidity")
        rh_rows = np.interp(t_rows, hum.t_ns, np.asarray(hum.values, dtype=np.float64))
        pick = in_table if in_table.any() else np.ones(t_rows.size, dtype=np.bool_)
        rh = float(np.median(rh_rows[pick]))
        rh_source = hum.name
    except KeyError:
        rh = float(rig.rh_percent_default)
        rh_source = "rig default"
        notes.append(f"No room humidity sensor: the humidity is the rig's {rh:.1f} %.")
    ft = instruments.rig.fraction_table
    model = bg.FractionTableBackground(
        ft.t_sample_c, ft.insulation, ft.sample_holder, ft.view_factors, int(t_rows.size)
    )
    response = dict(camera.response)
    t_amb = np.asarray(model(t_tc, t_wall, response, t_room), dtype=np.float64)
    sigma_surfaces: FloatArray | None = None
    background_facts: dict[str, Any] = {"provider": "fraction_table"}
    if cavity is not None:
        t_amb, sigma_surfaces, background_facts = _camera_background(
            run,
            instruments,
            cavity,
            region,
            model,
            t_rows,
            t_tc,
            t_wall,
            t_room,
            s_tot,
            rh,
            inner,
            mode,
        )
        notes.append(
            "The background is the run's own camera bands, seen from the region around the "
            f"tip, on {background_facts['rows_covered']} of {t_rows.size} rows (the fraction "
            "table on the rest)."
        )

    rows = SlugRows(
        t_s=t_rows.astype(np.float64) / NS,
        t_tc_k=np.asarray(t_tc, dtype=np.float64),
        s_tot=s_tot,
        s_tot_sem=s_sem,
        t_amb_eff_k=t_amb,
        t_atm_k=np.asarray(t_room, dtype=np.float64),
        t_mirror_k=np.asarray(t_room, dtype=np.float64),
        sigma_surfaces=sigma_surfaces,
        source=run.run_id,
        window=label,
        window_n=number,
        excluded=excluded if settings.exclude_s else None,
    )
    gaps = np.flatnonzero(np.diff(t_ns) > GAP_S * NS)
    no_signal = int((~np.isfinite(s_tot)).sum())
    if no_signal:
        notes.append(
            f"{no_signal} of {t_rows.size} thermocouple samples have fewer than "
            f"{max(settings.min_frames, 2)} frames (the camera's {gaps.size} shutter gaps); "
            "those rows have no signal."
        )
    frames_table = pl.DataFrame(
        {
            "frame": frames,
            "t_s": t_ns.astype(np.float64) / NS,
            "mean_roi": mean_roi,
            "sd_roi": np.asarray(stats["sd_roi"], dtype=np.float64),
            "saturated": saturated,
            "row": row_of,
        }
    )
    facts = {
        "run": run.identity.to_dict(),
        "camera": settings.camera,
        "frames_physical": int(n_physical),
        "frames_timed": int(frames.size),
        "frames_saturated": int((saturated > 0).sum()),
        "frame_gaps": int(gaps.size),
        "region": region.facts(),
        "uniform_tolerance": settings.uniform_tolerance,
        "exclude_margin_px": settings.exclude_margin_px,
        "rows": int(t_rows.size),
        "rows_without_signal": no_signal,
        "thermocouple_lag_s": settings.tc_lag_s,
        "excluded_s": [list(span) for span in settings.exclude_s],
        "rows_excluded": int(excluded.sum()),
        "thermocouple_timing_mode": mode,
        "room_temperature": room_source,
        "humidity": rh_source,
        "background": background_facts,
        "instruments": instruments.to_dict(),
    }
    return BundleRows(
        rows=rows,
        rh_percent=rh,
        distance_m=float(rig.distance_m),
        instruments=instruments,
        region=region,
        frames=frames_table,
        row_frames=count,
        t_wall_k=np.asarray(t_wall, dtype=np.float64),
        notes=notes,
        facts=facts,
    )


__all__ = [
    "BundleRows",
    "BundleSettings",
    "TipRegion",
    "bin_frames",
    "rows_from_bundle",
    "take_off_lag",
    "tip_region_mask",
    "window_labels",
]


SURFACES_SHIFT_K = 15.0
"""The camera-read bands are moved this much low and high for the surfaces' term."""


def _cavity(
    run: Run,
    instruments: Instruments,
    source: FrameSource,
    frames: NDArray[np.int64],
    t_ns: NDArray[np.int64],
    face: EllipseRoi,
    threads: int,
    say: Progress,
    cancelled: Callable[[], bool] | None,
) -> Any:
    """The cavity bands stage on the slug's frames, with the recipe's defaults."""

    _, facts = ir_mod.face_scale(run, instruments.rig.image_scale, back_layer=False)
    depth = facts.get("face_depth_mm")
    anchor = run.clock.started_utc_ns // 1000
    duration = run.duration_ns or int(t_ns[-1])
    span = (anchor, anchor + duration // 1000)
    ts = np.asarray(t_ns, dtype=np.float64) / NS
    cavity = run_cavity(
        run,
        resolve().ir.cavity,
        instruments.rig,
        instruments.digests().get("rig", {}).get("sha256", ""),
        source,
        frames,
        ts,
        span,
        anchor,
        face,
        FaceFacts(None if depth is None else depth * 1e-3, facts),
        {"run": run.identity.to_dict(), "camera": "slug", "frames_sha256": ""},
        None,
        threads=threads,
        say=say,
        cancelled=cancelled,
        ties=Ties(
            counts_per_k=counts_per_k(dict(instruments.camera.response), instruments.mirror.rho)
        ),
    )
    if not cavity.ran or cavity.series is None:
        raise CapaAnalyzeError(f"the slug's cavity bands could not be made: {cavity.why_not}")
    if cavity.blocking:
        raise CapaAnalyzeError(ir_mod.camera_bands_refusal(cavity))
    return cavity


def _camera_background(
    run: Run,
    instruments: Instruments,
    cavity: Any,
    region: TipRegion,
    fallback: bg.FractionTableBackground,
    t_rows: NDArray[np.int64],
    t_tc: FloatArray,
    t_wall: FloatArray,
    t_room: FloatArray,
    s_tot: FloatArray,
    rh: float,
    inner: Series,
    mode: str | None,
) -> tuple[FloatArray, FloatArray, dict[str, Any]]:
    """Each row's background from the run's camera bands (the fraction table where
    they do not cover it), the surfaces' term of the emissivity's 1 sigma, and the
    facts."""

    response = dict(instruments.camera.response)
    room = float(np.median(t_room))
    atmo = Atmosphere(room, room, rh)
    to_k = ir_mod.radiosity_converter(instruments, atmo)
    temps = temperature_table(cavity.series, "one_level", to_k, clean_sectors(cavity.setup))
    weights, names, view = region_view(cavity, region.mask, region.mm_per_px)
    t_cav = temps["time_s"].to_numpy().astype(np.float64)
    wall = tcs.correct(
        np.interp(t_cav * NS, inner.t_ns, tcs.to_kelvin(inner)),
        "inner_wall",
        mode,
        instruments.thermocouples,
    )
    table = camera_band_table(
        temps,
        names,
        weights,
        "one_level",
        wall,
        room,
        {"run": run.run_id, "source": "camera bands"},
    )
    rows_s = t_rows.astype(np.float64) / NS
    provider = bg.BandTableBackground(table, rows_s, fallback)
    t_amb = np.asarray(provider(t_tc, t_wall, response, room), dtype=np.float64)
    rho = instruments.mirror.rho
    distance = float(instruments.rig.optical_path.distance_m)
    eps = []
    for shift in (-SURFACES_SHIFT_K, SURFACES_SHIFT_K):
        t_b = np.asarray(provider(t_tc, t_wall, response, room, d_band_k=shift), dtype=np.float64)
        e, _ = em.per_sample(
            s_tot,
            response,
            t_obj_k=t_tc,
            t_amb_k=t_b,
            t_atm_k=t_room,
            t_mirr_k=t_room,
            rho=rho,
            rh_percent=rh,
            distance_m=distance,
        )
        eps.append(np.asarray(e, dtype=np.float64))
    sigma = np.where(provider.covered, 0.5 * np.abs(eps[1] - eps[0]), np.nan)
    arrays = band_table_arrays(table)
    facts = {
        "provider": "camera_bands",
        "band_table_sha256": array_digest(*(np.asarray(v) for v in arrays.values())),
        "rows_covered": int(provider.covered.sum()),
        "receiver": view,
        "cavity": cavity.facts(),
        "surfaces_sigma": f"half the spread of eps with the camera-read bands "
        f"{SURFACES_SHIFT_K:g} K low and high",
    }
    return t_amb, sigma, facts
