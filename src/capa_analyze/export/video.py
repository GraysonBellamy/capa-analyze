"""The composite video of a run: visible video, back-face IR image and curves.

Layout (1920 × 1080, the research repo's ``capa_video_sync.py``):

```
┌──────────────────────────────────────┬──────────────────┐
│ visible video (1280 × 720)           │ IR image, K      │
│                                      │ (640 × 720)      │
│ run id      test time 123.4 s  phase │ region outline   │
├──────────────────────────────────────┴──────────────────┤
│ mass loss rate                    │ back-face temperature│
│ (curves coloured up to the cursor, values on the title) │
└─────────────────────────────────────────────────────────┘
```

**Time.** Every stream is placed by its own clock rows on the run clock, never
by a nominal frame rate (the visible stream drifts from its nominal rate).
Test time is exposure time: seconds from the revision's exposure origin. The
output is a uniform grid of test times, ``speed / fps`` seconds apart, from
``start_s`` (10 s before the exposure by default) to ``end_s`` (the end of the
visible recording by default); each output frame shows the visible frame
whose clock row is the last at or before its time, and the IR image of the
2 Hz cube (:mod:`capa_analyze.pipeline.ir_cube`) held up to 0.3 s.

**Curves.** The mass loss rate of the revision's 1 s product (exposure only:
the processed record), and the back-face temperature: the 1 s product during
the exposure, the per-frame temperature of the same region after it, as
production's composite showed the cooldown.

Production rendered composites only for TDMS-era runs; for bundles it wrote
the sync record and stopped. Encoded as H.264 (``libx264``, ``yuv420p``) with
PyAV (the ``gui`` extra); ``mpeg4`` when this PyAV has no ``libx264``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from capa_analyze.bundle import Run
from capa_analyze.bundle.video import CameraInfo, VideoReader
from capa_analyze.core.errors import CapaAnalyzeError, JobCancelledError, MissingCapabilityError
from capa_analyze.core.geometry import EllipseRoi
from capa_analyze.core.install import extra_remedy
from capa_analyze.export.files import prepare, project_cache, write_sidecar
from capa_analyze.methods.roi.ellipse import ellipse_outline
from capa_analyze.pipeline.ir_cube import IrCube, load_or_build
from capa_analyze.pipeline.process import PRODUCT, PRODUCT_1S, SUMMARY
from capa_analyze.pipeline.revision import Revision
from capa_analyze.plotting.video_panel import (
    INK,
    INK2,
    MLR,
    SURFACE,
    TEMPERATURE,
    TEMPERATURE_AFTER,
    AxisGeometry,
    Curve,
    CurveAxis,
    colour_lut,
    curves_panel,
    rgb,
)

VIDEO_W, VIDEO_H = 1280, 720
IR_W = 640
PLOT_H = 360
OUT_W, OUT_H = VIDEO_W + IR_W, VIDEO_H + PLOT_H
IR_TOP = 48
IR_HOLD_S = 0.3
LIVE_TOL_S = 2.0
FONT = cv2.FONT_HERSHEY_SIMPLEX
Report = Callable[[int, int, str], None]


@dataclass(frozen=True)
class VideoSettings:
    """What to render.

    Attributes:
        speed: Test seconds per second of video (1: real time).
        fps: Frames per second of the output.
        start_s: First test time (exposure seconds); None for 10 s before the exposure.
        end_s: Last test time; None for the end of the visible recording.
        ir_rate_hz: Rate of the IR image cube.
        crf: H.264 quality (lower is better and larger).
    """

    speed: float = 1.0
    fps: float = 30.0
    start_s: float | None = None
    end_s: float | None = None
    ir_rate_hz: float = 2.0
    crf: int = 23


def _visible(run: Run) -> CameraInfo:
    cams = [c for c in run.cameras if c.kind == "visible" and c.recorded]
    if not cams or not cams[0].container_exists:
        raise CapaAnalyzeError(
            "The run has no visible video on this computer; the composite needs it."
        )
    return cams[0]


def _text(
    img: NDArray[np.uint8],
    text: str,
    org: tuple[int, int],
    scale: float,
    colour: tuple[int, int, int],
    thick: int = 1,
) -> None:
    cv2.putText(img, text, org, FONT, scale, colour, thick, cv2.LINE_AA)


def _right(
    img: NDArray[np.uint8],
    text: str,
    right: int,
    y: int,
    scale: float,
    colour: tuple[int, int, int],
    thick: int = 1,
) -> int:
    (w, _), _ = cv2.getTextSize(text, FONT, scale, thick)
    _text(img, text, (right - w, y), scale, colour, thick)
    return right - w


def ellipse_points(roi: EllipseRoi, scale: float, n: int = 180) -> NDArray[np.int32]:
    """The outline of a region in display pixels (each source pixel ``scale`` wide)."""
    pts = ellipse_outline(roi, n) * scale + scale / 2.0
    return np.asarray(np.rint(pts), dtype=np.int32).reshape(-1, 1, 2)


@dataclass
class IrPanel:
    """The IR image panel: a static part and what each frame draws on it."""

    static: NDArray[np.uint8]
    cube: IrCube | None
    vmin: float
    vmax: float
    lut: NDArray[np.uint8]
    outline: NDArray[np.int32] | None
    curve_t: NDArray[np.float64] | None
    curve_k: NDArray[np.float64] | None


def _ir_panel(
    cube: IrCube | None,
    reason: str | None,
    roi: EllipseRoi | None,
    roi_source: str | None,
    frames_t: NDArray[np.float64] | None,
    frames_k: NDArray[np.float64] | None,
) -> IrPanel:
    img = np.full((VIDEO_H, IR_W, 3), 252, np.uint8)
    ink, ink2 = rgb(INK), rgb(INK2)
    _text(img, "Back-face IR image (through the mirror), K", (16, 30), 0.62, ink)
    lut = colour_lut()
    if cube is None or not len(cube):
        _text(img, "not available:", (16, 90), 0.6, ink2)
        _text(img, (reason or "no IR images")[:60], (16, 120), 0.5, ink2)
        return IrPanel(img, None, 0.0, 1.0, lut, None, frames_t, frames_k)
    vmin, vmax = 290.0, 800.0
    if frames_k is not None and np.isfinite(frames_k).any():
        # Fixed for the run, whatever the window: the region mean's range ± 5 K (production's).
        vmin = float(np.nanmin(frames_k)) - 5.0
        vmax = float(np.nanmax(frames_k)) + 5.0
    y0, y1, x0, x1 = 548, 572, 40, IR_W - 40
    bar = np.linspace(0, 255, x1 - x0).astype(np.uint8)
    img[y0:y1, x0:x1] = lut[bar][None, :, :]
    span = vmax - vmin
    step = 50.0 if span <= 250 else 100.0
    for tick in np.arange(math.ceil(vmin / step) * step, vmax + 1e-6, step):
        x = round(x0 + (x1 - x0) * (tick - vmin) / span)
        cv2.line(img, (x, y1), (x, y1 + 6), ink2, 1, cv2.LINE_AA)
        (w, _), _ = cv2.getTextSize(f"{tick:.0f}", FONT, 0.45, 1)
        _text(img, f"{tick:.0f}", (x - w // 2, y1 + 22), 0.45, ink2)
    _text(img, "colour scale fixed for the run (region-mean range)", (16, 618), 0.45, ink2)
    how = "drawn by hand" if roi_source == "drawn" else "detected"
    region = f"white: region of interest ({how})" if roi is not None else "no region"
    _text(img, region, (16, 642), 0.45, ink2)
    rate = 1.0 / float(np.median(np.diff(cube.time_s))) if len(cube) > 1 else 0.0
    _text(
        img, f"images {rate:.0f} Hz, each placed by the camera's clock row", (16, 666), 0.45, ink2
    )
    outline = None
    if roi is not None:
        outline = ellipse_points(roi, IR_W / (cube.steps.shape[2] * cube.block))
        outline[:, :, 1] += IR_TOP
    return IrPanel(img, cube, vmin, vmax, lut, outline, frames_t, frames_k)


def _draw_ir(panel: IrPanel, t: float) -> NDArray[np.uint8]:
    img = panel.static.copy()
    cube = panel.cube
    if cube is None:
        return img
    i = cube.at(t, IR_HOLD_S)
    outside = i is None or t > float(cube.time_s[-1]) + IR_HOLD_S
    k = cube.kelvin(0 if i is None else i)
    norm = np.clip((k - panel.vmin) / (panel.vmax - panel.vmin), 0.0, 1.0)
    norm = np.nan_to_num(norm, nan=0.0)
    col = panel.lut[(norm * 255).astype(np.uint8)]
    col = cv2.resize(
        col, (IR_W, round(IR_W * k.shape[0] / k.shape[1])), interpolation=cv2.INTER_LINEAR
    ).astype(np.uint8, copy=False)
    if outside:
        col = (col * 0.35).astype(np.uint8)
    img[IR_TOP : IR_TOP + col.shape[0], : col.shape[1]] = col
    if panel.outline is not None:
        cv2.polylines(img, [panel.outline], True, (255, 255, 255), 2, cv2.LINE_AA)
    if outside:
        note = "before the IR recording" if i is None else "IR recording ended"
        _text(img, note, (10, IR_TOP + 30), 0.7, (255, 255, 255), 2)
    elif panel.curve_t is not None and panel.curve_k is not None:
        n = int(np.searchsorted(panel.curve_t, t, side="right"))
        if n >= 1 and t - panel.curve_t[n - 1] <= LIVE_TOL_S and np.isfinite(panel.curve_k[n - 1]):
            _right(
                img,
                f"region mean {panel.curve_k[n - 1]:.0f} K",
                IR_W - 16,
                IR_TOP + 30,
                0.6,
                (255, 255, 255),
                2,
            )
    return img


def _draw_curves(
    panel: NDArray[np.uint8], geometry: list[AxisGeometry], t: float
) -> NDArray[np.uint8]:
    img = panel.copy()
    for g in geometry:
        x0, x1, top, bottom = g.box
        xc = round(g.x(t))
        if x0 <= xc <= x1:
            cv2.line(img, (xc, round(top)), (xc, round(bottom)), (160, 160, 160), 1, cv2.LINE_AA)
        texts: list[tuple[str, tuple[int, int, int]]] = []
        for times, values, pts, colour, fmt, tag in g.curves:
            n = int(np.searchsorted(times, t, side="right"))
            if n >= 2:
                keep = np.isfinite(pts[:n, 1])
                q = np.rint(pts[:n][keep]).astype(np.int32)
                q = q[(q[:, 0] >= x0 - 1) & (q[:, 0] <= x1 + 1)]
                if len(q) >= 2:
                    cv2.polylines(img, [q.reshape(-1, 1, 2)], False, colour, 2, cv2.LINE_AA)
            if n >= 1 and t - times[n - 1] <= LIVE_TOL_S and np.isfinite(values[n - 1]):
                if x0 <= xc <= x1:
                    yc = round(float(pts[n - 1, 1]))
                    cv2.circle(img, (xc, yc), 6, colour, -1, cv2.LINE_AA)
                    cv2.circle(img, (xc, yc), 6, rgb(SURFACE), 1, cv2.LINE_AA)
                texts.append((f"{tag} {values[n - 1]:{fmt}}".strip(), colour))
        x = int(x1)
        for text, colour in reversed(texts):
            x = _right(img, text, x, round(g.y_title), 0.55, colour) - 18
    return img


def _stamp(frame: NDArray[np.uint8], label: str, t: float, phase: str) -> None:
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, h - 46), (w, h), (0, 0, 0), -1)
    _text(frame, label, (14, h - 15), 0.8, (255, 255, 255), 2)
    _right(frame, f"test time {t:7.1f} s   {phase}", w - 14, h - 15, 0.8, (255, 255, 255), 2)


def _frames(
    reader: VideoReader, index: NDArray[np.int64], times: NDArray[np.float64], start: float
) -> Iterator[tuple[float, NDArray[np.uint8]]]:
    """Visible frames from the last one at or before ``start``: ``(test time, RGB)``."""
    by_index = dict(zip(index.tolist(), times.tolist(), strict=True))
    first = int(np.searchsorted(times, start, side="right")) - 1
    first_index = int(index[max(first, 0)])
    for i, image in reader.iterate(first_index):
        t = by_index.get(i)
        if t is not None:
            yield t, image


def _encoder(path: Path, fps: float, crf: int) -> tuple[Any, Any]:
    try:
        import av  # noqa: PLC0415 (the gui extra)
    except ImportError as exc:
        raise MissingCapabilityError("Composite video", extra_remedy("gui")) from exc
    container = av.open(str(path), "w", format="mp4")
    rate = Fraction(fps).limit_denominator(1000)
    if "libx264" in av.codecs_available:
        stream = container.add_stream("libx264", rate=rate)
        stream.options = {"crf": str(crf), "preset": "veryfast", "movflags": "+faststart"}
    else:
        stream = container.add_stream("mpeg4", rate=rate)
        stream.bit_rate = 8_000_000
    stream.width, stream.height, stream.pix_fmt = OUT_W, OUT_H, "yuv420p"
    return container, stream


def render_video(
    run: Run,
    revision: Revision,
    path: Path,
    settings: VideoSettings | None = None,
    *,
    cache_dir: Path | None = None,
    report: Report | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Render the composite video of a run's revision.

    Returns:
        The sync record: origins, window, rates and frame counts.

    Raises:
        CapaAnalyzeError: No mass result, no visible video, or an empty window.
        MissingCapabilityError: PyAV (the ``gui`` extra) is not installed.
        JobCancelledError: ``cancelled`` returned True.
    """
    settings = settings or VideoSettings()
    if PRODUCT_1S not in revision.manifest.get("files", {}):
        raise CapaAnalyzeError(f"Revision {revision.rev_id} has no 1 s product; process the run.")
    origin_ns = revision.manifest.get("exposure_origin_ns")
    if origin_ns is None:
        raise CapaAnalyzeError(f"Revision {revision.rev_id} does not record its exposure origin.")
    cam = _visible(run)
    assert cam.container is not None
    clock = cam.clock()
    v_times = (clock.t_ns - int(origin_ns)) / 1e9
    order = np.argsort(v_times, kind="stable")
    v_index, v_times = clock.frame_idx[order], v_times[order]
    summary = revision.json(SUMMARY) if SUMMARY in revision.manifest["files"] else {}
    exposure_end = summary.get("exposure_duration_s")
    t0 = -10.0 if settings.start_s is None else settings.start_s
    t1 = float(v_times[-1]) if settings.end_s is None else settings.end_s
    step = settings.speed / settings.fps
    if not t1 > t0 or step <= 0:
        raise CapaAnalyzeError(f"Nothing to render between {t0:.1f} s and {t1:.1f} s.")
    taus = np.arange(t0, t1 + 1e-9, step)

    product = revision.table(PRODUCT_1S)
    p_t = product["time_s"].to_numpy()
    frames_t = frames_k = None
    cube, reason = None, None
    region = summary.get("region") or {}
    roi = EllipseRoi(**region["roi"]) if region.get("roi") else None
    if PRODUCT in revision.manifest["files"]:
        table = revision.table(PRODUCT)
        if "t_back_k" in table.columns:
            frames_t = table["time_s"].to_numpy()
            frames_k = table["t_back_k"].to_numpy().astype(float)
            try:
                cube = load_or_build(
                    run,
                    revision,
                    cache_dir if cache_dir is not None else project_cache(revision),
                    rate_hz=settings.ir_rate_hz,
                    report=report,
                    cancelled=cancelled,
                )
            except CapaAnalyzeError as exc:
                reason = str(exc)
        else:
            reason = "this revision has no back-face temperature"
    else:
        reason = "this revision has no IR frames"
    tc = product["tc_back_1_k"].to_numpy().astype(float)
    after_t = after_k = None
    if frames_t is not None and frames_k is not None and exposure_end is not None:
        later = frames_t > float(exposure_end)
        after_t, after_k = frames_t[later], frames_k[later]
    axes = [
        CurveAxis(
            "Mass loss rate (g m$^{-2}$ s$^{-1}$)",
            [
                Curve(
                    p_t, product["mlr"].to_numpy() * 1e3, MLR, "processed record (exposure)", ".2f"
                )
            ],
        ),
        CurveAxis(
            "Back-face temperature (K), region of interest",
            [
                Curve(p_t, tc, TEMPERATURE, "processed record (exposure)", ".0f"),
                Curve(
                    after_t,
                    after_k,
                    TEMPERATURE_AFTER,
                    "after heater off: same region, every IR frame",
                    ".0f",
                ),
            ],
        ),
    ]
    panel, geometry = curves_panel(axes, t0, t1, exposure_end, (OUT_W, PLOT_H))
    ir = _ir_panel(cube, reason, roi, region.get("source"), frames_t, frames_k)

    reader = VideoReader(cam.container)
    container, stream = _encoder(path, settings.fps, settings.crf)
    shown = 0
    try:
        visible = _frames(reader, v_index, v_times, t0)
        current: NDArray[np.uint8] | None = None
        pending = next(visible, None)
        for j, tau in enumerate(taus):
            while pending is not None and pending[0] <= tau:
                current = pending[1]
                pending = next(visible, None)
            video: NDArray[np.uint8]
            if current is None:
                video = np.zeros((VIDEO_H, VIDEO_W, 3), np.uint8)
            else:
                video = np.asarray(
                    cv2.resize(current, (VIDEO_W, VIDEO_H), interpolation=cv2.INTER_AREA),
                    dtype=np.uint8,
                )
                shown += 1
            if exposure_end is None:
                phase = "exposure" if tau >= 0 else "before exposure"
            else:
                phase = (
                    "before exposure"
                    if tau < 0
                    else ("exposure" if tau <= exposure_end else "heater moved off (cooldown)")
                )
            _stamp(video, run.run_id, float(tau), phase)
            top = np.hstack([video, _draw_ir(ir, float(tau))])
            image = np.ascontiguousarray(
                np.vstack([top, _draw_curves(panel, geometry, float(tau))])
            )
            for packet in stream.encode(_frame(image)):
                container.mux(packet)
            if report is not None and (j % 50 == 0 or j == len(taus) - 1):
                report(j + 1, len(taus), "Composite video")
            if cancelled is not None and cancelled():
                raise JobCancelledError("composite video cancelled")
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()
        reader.close()
    return {
        "exposure_origin_ns": int(origin_ns),
        "clock": "run clock: visible video and IR placed by their own clock rows",
        "start_s": t0,
        "end_s": t1,
        "exposure_end_s": exposure_end,
        "settings": asdict(settings),
        "frames": len(taus),
        "frames_with_video": shown,
        "visible_clock_rows": len(clock),
        "ir_images": 0 if cube is None else len(cube),
        "ir_note": reason,
        "codec": stream.codec_context.name,
    }


def _frame(image: NDArray[np.uint8]) -> Any:
    import av  # noqa: PLC0415 (the gui extra)

    return av.VideoFrame.from_ndarray(image, format="rgb24")


def export_video(
    run: Run | None,
    revision: Revision,
    folder: Path,
    settings: VideoSettings | None = None,
    *,
    report: Report | None = None,
) -> list[Path]:
    """Write ``<run_id>_video.mp4`` and its provenance.

    By default the whole visible recording at real time (about 27 min of
    rendering for a 45 min run); ``settings`` chooses a window or a speed.
    ``report`` hears the frames done, the frames in all, and what is being done.
    """
    if run is None:
        raise CapaAnalyzeError("The composite video reads the bundle's video; open the run.")
    common = prepare(run, revision, folder)
    path = folder / f"{revision.run.run_id}_video.mp4"
    tmp = path.with_name(path.name + ".partial.mp4")
    try:
        sync = render_video(run, revision, tmp, settings, report=report)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(path)
    return [path, write_sidecar(path, {**common, "format": "video", "sync": sync})]


__all__ = ["VideoSettings", "ellipse_points", "export_video", "render_video"]
