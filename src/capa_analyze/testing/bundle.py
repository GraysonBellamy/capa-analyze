"""Write small, valid schema version 2 bundles for tests and training.

``make_bundle(path)`` writes a sealed, completed run of about a minute with a
balance, a contact switch, outer and inner wall thermocouples, the heater
controller and room temperature in ``scalars.parquet``, method windows in
``events.sqlite``, the specimen profile ``profiles/capa_pyrolysis.toml``, an IR
camera with a raw ``.csq`` (longer first record included), its frame clock and
sidecar, and a visible camera whose container is placeholder bytes. Options
produce the awkward cases.

Every recorded curve has a closed form, so a test can work out exactly what a
method should return:

- the IR counts follow :func:`field_counts` (a heated disc by default);
- the balance reads :func:`balance_g`: a constant assembly mass, an apparent
  step of :data:`HEATER_STEP_G` while the heater is over the specimen (force,
  not mass), and a specimen loss whose rate is :func:`loss_rate_g_per_s`;
- the outer wall follows :func:`outer_wall_c`: flat, then a sharp rise when the
  heater slides on and a sharp fall when it is removed, as on the real rig.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from capa_analyze.instrument import Registry
from capa_analyze.methods.radiometry import atmosphere, background, emissivity, planck
from capa_analyze.methods.radiometry.path import mirror_total_signal
from capa_analyze.methods.thermocouples import ni9214
from capa_analyze.testing.csq import CAMERA_INFO_VALUES, write_csq

NS = 1_000_000_000


@dataclass(frozen=True)
class BlackbodyScene:
    """A blackbody calibration recording (capa's ``blackbody_cal`` experiment).

    The IR frames show the room at ``background`` counts with the cavity's
    aperture, a disc of ``signal`` counts, plus seeded noise of ``noise``
    counts. The reference thermocouple reads ``reference_c`` and the walls
    ``walls_c``; the manifest carries the tags and sample extras capa writes.

    Attributes:
        view: ``direct`` or ``mirror``.
        setpoint_c: The controller's setpoint, °C.
        reference_c: Reading of the cavity's Type S thermocouple, °C.
        walls_c: Reading of both wall thermocouples, °C.
        rh_percent: Humidity entered by hand, %.
        path_m: Path length entered by hand, m.
        signal: Counts of the aperture.
        background: Counts of the room.
        aperture: ``(cx, cy, r)`` of the aperture, pixels.
        noise: Standard deviation of the per-pixel noise, counts.
        aoi_deg: Angle of incidence on the mirror (mirror view).
    """

    view: str = "direct"
    setpoint_c: float = 300.0
    reference_c: float = 299.0
    walls_c: float = 20.6
    rh_percent: float = 38.0
    path_m: float = 0.515
    signal: float = 24_135.0
    background: float = 9_230.0
    aperture: tuple[float, float, float] = (156.5, 104.5, 17.0)
    noise: float = 2.0
    aoi_deg: float | None = None


@dataclass(frozen=True)
class SlugScene:
    """A short slug-holds recording (capa's ``slug_holds`` experiment).

    The slug thermocouple reads :func:`slug_c`: room temperature over the
    baseline, then an approach and a hold at each of ``holds_c``, then a
    cool-down. The IR frames show the slug's face, a disc of emissivity
    ``eps`` at the slug's (corrected) temperature, with a retainer plate of
    emissivity ``plate_eps`` beside its centre, rendered through the mirror
    path with the registry's response and reflectance, the room air as the
    atmosphere and mirror, and the fraction-table background at the slug,
    the inner wall and the room; around the face, the room. The windows are
    tagged ``slug win=<name>`` and the manifest ``emissivity``.

    Attributes:
        eps: Emissivity of the paint.
        plate_eps: Emissivity of the retainer plate.
        holds_c: Slug thermocouple reading of each hold, °C.
        wall_c: Inner wall reading, °C.
        face_fraction: Radius of the face, as a fraction of the frame height.
        plate: ``(x0, x1, y0, y1)`` of the plate, pixels from the face's centre.
        noise: Standard deviation of the per-pixel noise, counts.
    """

    eps: float = 0.93
    plate_eps: float = 0.80
    holds_c: tuple[float, float, float] = (150.0, 300.0, 450.0)
    wall_c: float = 30.0
    face_fraction: float = 0.34
    plate: tuple[int, int, int, int] = (-10, -4, -7, 7)
    noise: float = 2.0


@dataclass(frozen=True)
class CavityScene:
    """A coupon run's cavity round the face, drawn by the image model.

    The face is the ``disc`` scene's heated disc, rendered through the mirror
    path with its own ε(T); every cavity surface is at room temperature until
    contact and then at a fixed radiosity temperature (emissivity 1), through the
    same mirror and air. The geometry is the
    registry's cavity under the synthetic coupon's face (the profile's 7.04 mm
    and the back layer), with the anchor ring at its measured edge, the camera's
    blur and slant, and the ring 0.8 px off the holder's axis.

    Attributes:
        wall_c: Bore wall at its top and bottom, °C.
        ring_underside_c: Ring underside at its inner and outer edge, °C.
        holder_bore_c: Holder bore at its top and bottom, °C.
        holder_underside_c: Holder underside at its inner and outer edge, °C.
        beyond_c: Past the holder's outer edge, °C.
        anchor_c: The anchor ring's underside, °C.
        bore_mm: The insulation ring's bore.
        holder_centre: ``(x, y)`` of the holder's outer edge, px.
        ring_offset_px: The face centre minus the holder's, px.
        noise: Standard deviation of the per-pixel noise, counts.
        image_scale: The image's scale against the rig entry's: above 1 the
            camera sits a little nearer than the entry says (or is refocused).
    """

    wall_c: tuple[float, float] = (250.0, 250.0)
    ring_underside_c: tuple[float, float] = (190.0, 155.0)
    holder_bore_c: tuple[float, float] = (158.0, 150.0)
    holder_underside_c: tuple[float, float] = (140.0, 120.0)
    beyond_c: float = 60.0
    anchor_c: float = 330.0
    bore_mm: float = 65.6
    holder_centre: tuple[float, float] = (158.6, 121.3)
    ring_offset_px: tuple[float, float] = (1.0, -1.4)
    noise: float = 2.0
    image_scale: float = 1.0


@dataclass(frozen=True)
class BundleSpec:
    """What :func:`make_bundle` writes.

    Attributes:
        run_id: ``run_id`` and folder name.
        started_utc: Run start.
        duration_s: Run length.
        ir_frames: Physical frames written to the ``.csq``.
        ir_rate_hz: Frame rate of the IR clock.
        ir_start_s: Run time of the first IR frame.
        width: Frame width.
        height: Frame height.
        counter_start: The camera counter of the first frame (wraps at 65 536).
        trailing_frame_without_clock: The last physical frame gets no clock row.
        clock_gap: A 1.5 s gap after the middle frame, with a counter jump of 45.
        aborted: The run ends during the ``active`` window (no exit event).
        sealed: Write ``manifest.sha256`` and mark the bundle sealed.
        missing_video: Remove the visible container after sealing.
        pre_run_event: Log a ``camera.connected`` event on another clock origin.
        truncated_tail: Cut the last record short, as a crash would.
        extra_file: Add a photo after sealing.
        balance_spikes: Run times (s) of isolated +344 g balance samples, like the
            glitches of the real balance.
        camera_values: Override camera-info values (see ``CAMERA_INFO_VALUES``).
        sidecar: Override fields of the IR sidecar.
        compressed_ir: Store the counts as JPEG-LS streams (Atlas compression) and
            say so in the sidecar; needs imagecodecs.
        blackbody: Make a blackbody calibration recording instead of a test
            (:class:`BlackbodyScene`): the IR scene, thermocouples, tags and extras.
        slug: Make a slug-holds recording instead of a test (:class:`SlugScene`):
            the IR scene, the slug thermocouple, the windows and the tags.
        dead_contact_switch: The contact switch never closes (reads 0 V throughout).
        wall_channels: Record the outer and inner wall thermocouples and the heater.
        omit_windows: Method windows to leave out of the event log, such as
            ``("baseline",)`` for the tare fallback.
        mass_noise_g: Standard deviation of Gaussian balance noise (seeded); 0 for
            an exact curve.
        sample_id: The manifest's sample id.
        material: The specimen material.
        profile_diameter_mm: Diameter in the specimen profile, or None to write no
            profile file.
        nominal_diameter_mm: Nominal diameter in the manifest's sample block, or None.
        ir_scene: ``disc`` (a heated disc rendered through the mirror model with
            the registry's constants, :func:`disc_counts`), ``cavity`` (the disc
            with the cavity round it drawn by the image model, :class:`CavityScene`,
            :func:`cavity_counts`) or ``pattern`` (a fixed test pattern,
            :func:`pattern_counts`).
        cavity: The ``cavity`` scene's surfaces.
        disc_split_k: In the ``disc`` scene, the right half of the disc runs this
            much hotter and the left half this much colder than
            :func:`disc_temperature_k` (an uneven foil whose mean temperature is
            still that of the uniform disc).
        oxygen_fraction: Nominal oxygen fraction in the manifest, or None to
            leave it out.
        real_video: Write a small decodable MJPEG video for the visible camera
            (needs PyAV) instead of a placeholder file.
        target_flux_kw_m2: Target heat flux in the manifest, or None.
        nominal_thickness_mm: Nominal thickness in the manifest, or None.
        video_frames: Frames of the visible video and its clock.
        video_start_s: Run time of its first clock row, s.
        video_interval_s: Spacing of its clock rows, s.
    """

    run_id: str = "2026-01-05_120000_SYN_RO-01"
    started_utc: datetime = datetime(2026, 1, 5, 12, 0, 0, 250000, tzinfo=UTC)
    duration_s: float = 60.0
    ir_frames: int = 40
    ir_rate_hz: float = 10.0
    ir_start_s: float = 16.0
    width: int = 320
    height: int = 240
    counter_start: int = 2
    trailing_frame_without_clock: bool = False
    clock_gap: bool = False
    aborted: bool = False
    sealed: bool = True
    missing_video: bool = False
    pre_run_event: bool = False
    truncated_tail: bool = False
    extra_file: bool = False
    balance_spikes: tuple[float, ...] = ()
    camera_values: dict[str, float | int | str] = field(default_factory=dict)
    sidecar: dict[str, Any] = field(default_factory=dict)
    compressed_ir: bool = False
    blackbody: BlackbodyScene | None = None
    slug: SlugScene | None = None
    dead_contact_switch: bool = False
    wall_channels: bool = True
    omit_windows: tuple[str, ...] = ()
    mass_noise_g: float = 0.0
    sample_id: str = "SYN_RO-01"
    material: str = "Red Oak"
    profile_diameter_mm: float | None = 69.04
    nominal_diameter_mm: float | None = 70.0
    ir_scene: str = "disc"
    cavity: CavityScene | None = None
    disc_split_k: float = 0.0
    oxygen_fraction: float | None = 0.209
    target_flux_kw_m2: float | None = 25.0
    nominal_thickness_mm: float | None = 7.0
    video_frames: int = 3
    video_start_s: float = 0.08
    video_interval_s: float = 0.03
    real_video: bool = False

    def with_(self, **changes: Any) -> BundleSpec:
        """A copy with some fields changed."""
        return replace(self, **changes)


WINDOWS_S: tuple[tuple[str, float, float], ...] = (
    ("checklist", 1.0, 3.0),
    ("flush", 3.0, 5.0),
    ("baseline", 5.0, 15.0),
    ("move_on", 15.0, 16.0),
    ("active", 16.0, 46.0),
    ("move_off", 46.0, 47.0),
    ("post", 47.0, 58.0),
)
"""Method windows of a synthetic run (name, start s, end s)."""

SLUG_WINDOWS_S: tuple[tuple[str, float, float], ...] = (
    ("checklist", 0.2, 0.4),
    ("baseline", 0.4, 3.0),
    ("approach", 3.0, 5.0),
    ("hold", 5.0, 9.0),
    ("approach", 9.0, 11.0),
    ("hold", 11.0, 15.0),
    ("approach", 15.0, 17.0),
    ("hold", 17.0, 21.0),
    ("cooldown", 21.0, 25.0),
)
"""Method windows of a synthetic slug-holds run (name, start s, end s)."""

SLUG_SPEC: dict[str, Any] = {
    "run_id": "2026-01-05_120000_SYN_SLUG_r1",
    "sample_id": "SYN_SLUG_r1",
    "material": "Copper slug, both faces painted",
    "duration_s": 26.0,
    "ir_frames": 200,
    "ir_rate_hz": 8.0,
    "ir_start_s": 0.1,
    "profile_diameter_mm": None,
}
"""Spec fields of a slug run: ``make_bundle(path, slug=SlugScene(), **SLUG_SPEC)``."""

CONTACT_S = (16.4, 46.2)
"""Contact-switch closure of a synthetic run (s)."""

MASS_START_G = 124.4
"""Balance reading before the heater goes on (the tare level), g."""

MASS_LOSS_G = 8.0
"""Specimen mass lost if the exposure lasted for ever, g."""

MASS_TAU_S = 20.0
"""Time constant of the specimen loss, s."""

HEATER_STEP_G = 0.2
"""Apparent balance step while the heater is over the specimen (force, not mass), g."""

SPECIMEN_DRY_MASS_G = 17.5
"""Dry mass of the synthetic specimen (the manifest's ``mass_g``), g."""

WALL_START_C = 21.0
WALL_RISE_C = 85.0
WALL_TAU_S = 12.0
WALL_LEAD_S = 0.5
"""The wall starts heating this long before the switch closes, as the heater approaches."""
HEATER_PV_C = 560.5


def blackbody_counts(spec: BundleSpec, frame: int) -> NDArray[np.uint16]:
    """One frame of a blackbody scene: the room, the aperture disc and seeded noise."""
    scene = spec.blackbody
    assert scene is not None
    cx, cy, r = scene.aperture
    y, x = np.mgrid[0 : spec.height, 0 : spec.width]
    inside = np.hypot(x - cx, y - cy) <= r
    image = np.where(inside, scene.signal, scene.background)
    rng = np.random.default_rng(1000 + frame)
    image = image + rng.normal(0.0, scene.noise, image.shape)
    return np.asarray(np.rint(image), dtype=np.uint16)


def field_counts(spec: BundleSpec, frame: int) -> NDArray[np.uint16]:
    """The counts of one synthetic frame, by the spec's scene."""
    if spec.blackbody is not None:
        return blackbody_counts(spec, frame)
    if spec.slug is not None:
        return slug_counts(spec, frame)
    if spec.ir_scene == "disc":
        return disc_counts(spec, frame)
    if spec.ir_scene == "cavity":
        return cavity_counts(spec, frame)
    return pattern_counts(spec, frame)


def pattern_counts(spec: BundleSpec, frame: int) -> NDArray[np.uint16]:
    """The counts of one frame of the ``pattern`` scene.

    ``7000 + 3 * frame + (5 * x + 11 * y) % 97`` at column x, row y.
    """
    y, x = np.mgrid[0 : spec.height, 0 : spec.width]
    return np.asarray(7000 + 3 * frame + (5 * x + 11 * y) % 97, dtype=np.uint16)


def ir_clock_s(spec: BundleSpec) -> NDArray[np.float64]:
    """Run time (s) of each physical IR frame, gap included."""
    t = spec.ir_start_s + np.arange(spec.ir_frames) / spec.ir_rate_hz
    if spec.clock_gap:
        t[spec.ir_frames // 2 :] += 1.5
    return t


def ir_counters(spec: BundleSpec) -> list[int]:
    """The camera counter of each physical frame."""
    counters = list(range(spec.counter_start, spec.counter_start + spec.ir_frames))
    if spec.clock_gap:
        counters = [c + 44 if i >= spec.ir_frames // 2 else c for i, c in enumerate(counters)]
    return [c % 65536 for c in counters]


def specimen_loss_g(t_s: NDArray[np.float64]) -> NDArray[np.float64]:
    """Mass the synthetic specimen has lost by each run time, g."""
    on, off = CONTACT_S
    elapsed = np.clip(np.asarray(t_s, dtype=np.float64), on, off) - on
    return MASS_LOSS_G * (1.0 - np.exp(-elapsed / MASS_TAU_S))


def loss_rate_g_per_s(t_s: NDArray[np.float64]) -> NDArray[np.float64]:
    """Rate at which the synthetic specimen loses mass (positive while losing), g/s."""
    on, off = CONTACT_S
    t = np.asarray(t_s, dtype=np.float64)
    rate = MASS_LOSS_G / MASS_TAU_S * np.exp(-(t - on) / MASS_TAU_S)
    return np.where((t > on) & (t < off), rate, 0.0)


def balance_g(t_s: NDArray[np.float64]) -> NDArray[np.float64]:
    """The balance reading without noise or spikes, g."""
    on, off = CONTACT_S
    t = np.asarray(t_s, dtype=np.float64)
    step = np.where((t > on) & (t < off), HEATER_STEP_G, 0.0)
    return MASS_START_G - specimen_loss_g(t) + step


def outer_wall_c(t_s: NDArray[np.float64]) -> NDArray[np.float64]:
    """Outer wall temperature: a sharp rise at contact and a sharp fall at removal, degC."""
    on, off = CONTACT_S[0] - WALL_LEAD_S, CONTACT_S[1]
    t = np.asarray(t_s, dtype=np.float64)
    rise = WALL_RISE_C * (1.0 - np.exp(-(np.clip(t, on, off) - on) / WALL_TAU_S))
    after = np.exp(-(np.maximum(t, off) - off) / WALL_TAU_S)
    return WALL_START_C + rise * after


def inner_wall_c(t_s: NDArray[np.float64]) -> NDArray[np.float64]:
    """Inner wall temperature: a slow drift while the heater is on, degC."""
    on, off = CONTACT_S
    t = np.asarray(t_s, dtype=np.float64)
    return WALL_START_C + 0.5 + 0.02 * (np.clip(t, on, off) - on)


ROOM_C = 22.0
ROOM_RH = 30.0
"""Room air of a synthetic run: temperature (°C, plus 0.01 °C/s) and humidity (%)."""

DISC_FRACTION = 0.27
"""Radius of the heated disc of the ``disc`` scene, as a fraction of the frame height."""


def disc_temperature_k(t_s: NDArray[np.float64]) -> NDArray[np.float64]:
    """Temperature of the heated disc of the ``disc`` scene at run times ``t_s``, K.

    300 K before contact, then a rise toward 680 K (time constant 6 s) while the
    heater is on, and a cooling back toward 300 K after removal.
    """
    on, off = CONTACT_S
    t = np.asarray(t_s, dtype=np.float64)
    rise = 380.0 * (1.0 - np.exp(-(np.clip(t, on, off) - on) / 6.0))
    after = np.exp(-(np.maximum(t, off) - off) / 6.0)
    return 300.0 + rise * after


def disc_mask(spec: BundleSpec) -> NDArray[np.bool_]:
    """Pixels of the heated disc."""
    y, x = np.ogrid[: spec.height, : spec.width]
    r = DISC_FRACTION * spec.height
    return np.asarray(
        (x - (spec.width - 1) / 2) ** 2 + (y - (spec.height - 1) / 2) ** 2 <= r**2, dtype=np.bool_
    )


@lru_cache(maxsize=8)
def _renderer(day: date) -> Callable[[float, float], float]:
    """``render(temperature_k, run_time_s) -> counts`` with the registry of ``day``."""
    ins = Registry.builtin().resolve(day)
    cal = ins.camera.response
    rows = ins.paint_rows
    curve, _ = emissivity.build_curve(rows.t_tc_k, rows.eps, 295.15 + 55.0)
    tc = ins.thermocouples
    rho = ins.mirror.rho

    def render(temp_k: float, t: float) -> float:
        room_k = ROOM_C + 0.01 * t + 273.15
        tau = atmosphere.mirror_segment_transmission(0.3, ROOM_RH, room_k, cal)
        wall_k = float(
            ni9214.correct(
                np.array([inner_wall_c(np.array([t]))[0] + 273.15]),
                "K",
                "high-resolution",
                cold_junction_error_k=tc.cold_junction_error_k,
                cold_junction_ref_c=tc.cold_junction_ref_c,
                high_speed_uv=tc.roles["inner_wall"].high_speed_uv,
                apply_modes=tc.apply_modes,
            )[0]
        )
        s_room = float(planck.signal(room_k, cal))
        return float(
            mirror_total_signal(
                s_room,
                s_room,
                float(planck.signal(wall_k, cal)),
                float(planck.signal(temp_k, cal)),
                rho,
                float(curve.at(temp_k)),
                tau,
            )
        )

    return render


CAVITY_FACE_MM = 7.04 + 0.25
"""Depth of the synthetic coupon's face: the profile's thickness and the back layer."""
CAVITY_SUBPIXELS = 4


@lru_cache(maxsize=4)
def _cavity_basis(
    scene: CavityScene, day: date
) -> tuple[NDArray[np.float64], tuple[tuple[str, str], ...]]:
    """Unit images of every surface term of the scene, over the whole frame."""
    from capa_analyze.methods.cavity.image_model import Geometry, basis  # noqa: PLC0415
    from capa_analyze.pipeline.cavity import cavity_setup  # noqa: PLC0415

    setup = cavity_setup(Registry.builtin().resolve(day).rig)
    assert setup is not None
    setup = setup.scaled(scene.image_scale)
    mm = 1e-3
    z_face = CAVITY_FACE_MM * mm
    probe = Geometry(
        setup, 1.0, (0.0, 0.0), (0.0, 0.0), z_face, setup.camera.blur_sigma_px, r_anchor=1.0
    )
    hx, hy = scene.holder_centre
    geo = Geometry(
        setup,
        setup.camera.image_radius(0.5 * scene.bore_mm * mm, probe.z_bore_top),
        (hx + scene.ring_offset_px[0], hy + scene.ring_offset_px[1]),
        (hx, hy),
        z_face,
        setup.camera.blur_sigma_px,
        slant=setup.camera.slant_px_per_m,
        r_anchor=setup.anchor_px(z_face),
    )
    terms = {
        "face": ("a", "b"),
        "bore": ("a", "b"),
        "ringunder": ("a", "b"),
        "holderbore": ("a", "b"),
        "holderunder": ("a", "b"),
        "beyond": ("c",),
        "anchor": ("c",),
    }
    images, names = basis(geo, (0, 0, 320, 240), [0.0, 360.0], CAVITY_SUBPIXELS, terms)  # type: ignore[arg-type]
    return images, tuple((n, t) for n, _, t in names)


def cavity_counts(spec: BundleSpec, frame: int) -> NDArray[np.uint16]:
    """Counts of one frame of the ``cavity`` scene."""
    scene = spec.cavity
    assert scene is not None
    day = spec.started_utc.date()
    render = _renderer(day)
    black = _radiosity_renderer(day)
    t = float(ir_clock_s(spec)[frame])
    images, names = _cavity_basis(scene, day)
    face = render(float(disc_temperature_k(np.array([t]))[0]), t)
    hot = t >= CONTACT_S[0]

    def radiosity(temp_c: float, t: float) -> float:
        # The cavity is at room temperature until contact, then at its drawn values.
        return black(temp_c if hot else ROOM_C, t)

    levels = {
        ("face", "a"): face,
        ("face", "b"): face,
        ("bore", "a"): radiosity(scene.wall_c[0], t),
        ("bore", "b"): radiosity(scene.wall_c[1], t),
        ("ringunder", "a"): radiosity(scene.ring_underside_c[0], t),
        ("ringunder", "b"): radiosity(scene.ring_underside_c[1], t),
        ("holderbore", "a"): radiosity(scene.holder_bore_c[0], t),
        ("holderbore", "b"): radiosity(scene.holder_bore_c[1], t),
        ("holderunder", "a"): radiosity(scene.holder_underside_c[0], t),
        ("holderunder", "b"): radiosity(scene.holder_underside_c[1], t),
        ("beyond", "c"): radiosity(scene.beyond_c, t),
        ("anchor", "c"): radiosity(scene.anchor_c, t),
    }
    out = np.tensordot(np.array([levels[n] for n in names]), images, axes=1)
    rng = np.random.default_rng(2000 + frame)
    out = out + rng.normal(0.0, scene.noise, out.shape)
    return np.asarray(np.rint(out), dtype=np.uint16)


@lru_cache(maxsize=8)
def _radiosity_renderer(day: date) -> Callable[[float, float], float]:
    """``render(radiosity °C, run_time_s) -> counts``: a black surface through the
    mirror and the room air, as the cavity's surfaces are read."""
    ins = Registry.builtin().resolve(day)
    cal = ins.camera.response
    rho = ins.mirror.rho

    def render(temp_c: float, t: float) -> float:
        room_k = ROOM_C + 0.01 * t + 273.15
        tau = atmosphere.mirror_segment_transmission(0.3, ROOM_RH, room_k, cal)
        s_room = float(planck.signal(room_k, cal))
        s_obj = float(planck.signal(temp_c + 273.15, cal))
        return float(mirror_total_signal(s_room, s_room, 0.0, s_obj, rho, 1.0, tau))

    return render


def disc_counts(spec: BundleSpec, frame: int) -> NDArray[np.uint16]:
    """Counts of one frame of the ``disc`` scene.

    The disc's temperature (:func:`disc_temperature_k`) and a 300 K surround are
    rendered through the mirror path with the UMD CAPA registry's response,
    reflectance and emissivity curve, the room air as the atmosphere and mirror,
    and the corrected inner wall as the background.
    """
    render = _renderer(spec.started_utc.date())
    t = float(ir_clock_s(spec)[frame])
    t_disc = float(disc_temperature_k(np.array([t]))[0])
    cold = render(300.0, t)
    out = np.full((spec.height, spec.width), cold)
    disc = disc_mask(spec)
    if spec.disc_split_k:
        right = np.zeros_like(disc)
        right[:, spec.width // 2 :] = True
        out[disc & right] = render(t_disc + spec.disc_split_k, t)
        out[disc & ~right] = render(t_disc - spec.disc_split_k, t)
    else:
        out[disc] = render(t_disc, t)
    return np.asarray(np.rint(out), dtype=np.uint16)


SLUG_ROOM_READING_C = 22.0
"""Slug thermocouple reading over the baseline and the end of the cool-down, °C."""


def slug_c(t_s: NDArray[np.float64], holds_c: tuple[float, ...]) -> NDArray[np.float64]:
    """The slug thermocouple's reading at run times ``t_s``, °C.

    Room temperature until the first approach; each approach a straight ramp
    to its hold; each hold flat; the cool-down a straight ramp back to 100 °C.
    """
    knots_t = [0.0]
    knots_c = [SLUG_ROOM_READING_C]
    holds = iter(holds_c)
    for name, start, stop in SLUG_WINDOWS_S:
        if name == "approach":
            knots_t.append(start)
            knots_c.append(knots_c[-1])
            knots_t.append(stop)
            knots_c.append(next(holds))
        elif name == "cooldown":
            knots_t += [start, stop]
            knots_c += [knots_c[-1], 100.0]
    return np.interp(np.asarray(t_s, dtype=np.float64), knots_t, knots_c)


def slug_face(spec: BundleSpec) -> tuple[float, float, float]:
    """Centre ``(x, y)`` and radius of the slug's face, pixels."""
    assert spec.slug is not None
    return (spec.width - 1) / 2, (spec.height - 1) / 2, spec.slug.face_fraction * spec.height


def slug_plate_mask(spec: BundleSpec) -> NDArray[np.bool_]:
    """Pixels of the retainer plate beside the face's centre."""
    assert spec.slug is not None
    cx, cy, _ = slug_face(spec)
    x0, x1, y0, y1 = spec.slug.plate
    y, x = np.mgrid[0 : spec.height, 0 : spec.width]
    return np.asarray(
        (x >= cx + x0) & (x <= cx + x1) & (y >= cy + y0) & (y <= cy + y1), dtype=np.bool_
    )


@lru_cache(maxsize=8)
def _slug_renderer(day: date, wall_c: float) -> Callable[[float, float, float], float]:
    """``render(slug_reading_c, emissivity, run_time_s) -> counts`` with the registry of ``day``."""
    ins = Registry.builtin().resolve(day)
    cal = dict(ins.camera.response)
    rho = ins.mirror.rho
    tc = ins.thermocouples
    ft = ins.rig.fraction_table
    model = background.FractionTableBackground(
        ft.t_sample_c, ft.insulation, ft.sample_holder, ft.view_factors, 1
    )

    def corrected(reading_c: float) -> float:
        return float(
            ni9214.correct(
                np.array([reading_c + 273.15]),
                "K",
                "high-resolution",
                cold_junction_error_k=tc.cold_junction_error_k,
                cold_junction_ref_c=tc.cold_junction_ref_c,
                high_speed_uv=None,
                apply_modes=tc.apply_modes,
            )[0]
        )

    t_wall = corrected(wall_c)

    def render(reading_c: float, eps: float, t: float) -> float:
        room_k = ROOM_C + 0.01 * t + 273.15
        t_slug = corrected(reading_c)
        t_amb = float(model(np.array([t_slug]), np.array([t_wall]), cal, room_k)[0])
        tau = atmosphere.mirror_segment_transmission(0.3, ROOM_RH, room_k, cal)
        s_room = float(planck.signal(room_k, cal))
        return float(
            mirror_total_signal(
                s_room,
                s_room,
                float(planck.signal(t_amb, cal)),
                float(planck.signal(t_slug, cal)),
                rho,
                eps,
                tau,
            )
        )

    return render


def slug_counts(spec: BundleSpec, frame: int) -> NDArray[np.uint16]:
    """Counts of one frame of a slug scene: the room, the painted face and the plate."""
    scene = spec.slug
    assert scene is not None
    render = _slug_renderer(spec.started_utc.date(), scene.wall_c)
    t = float(ir_clock_s(spec)[frame])
    reading = float(slug_c(np.array([t]), scene.holds_c)[0])
    cx, cy, r = slug_face(spec)
    y, x = np.mgrid[0 : spec.height, 0 : spec.width]
    face = (x - cx) ** 2 + (y - cy) ** 2 <= r**2
    out = np.full((spec.height, spec.width), render(ROOM_C + 0.01 * t, 1.0, t))
    out[face] = render(reading, scene.eps, t)
    out[slug_plate_mask(spec)] = render(reading, scene.plate_eps, t)
    rng = np.random.default_rng(5000 + frame)
    out = out + rng.normal(0.0, scene.noise, out.shape)
    return np.asarray(np.rint(out), dtype=np.uint16)


def _scalars(spec: BundleSpec, end_s: float) -> pl.DataFrame:
    channels: list[tuple[str, str, float]] = [
        ("balance.mass", "g", 50.0),
        ("contact_switch", "V", 3.0),
        ("ambient.temperature", "degC", 1.0),
        ("ambient.humidity", "percent", 1.0),
        ("ambient.pressure", "Pa", 1.0),
    ]
    if spec.wall_channels:
        channels += [
            ("outer_wall_temperature", "degC", 3.0),
            ("inner_wall_temperature", "degC", 3.0),
            ("heater.pv", "degC", 1.0),
        ]
    bb = spec.blackbody
    if bb is not None:
        channels += [
            ("blackbody_temperature", "degC", 3.0),
            ("spare_temperature", "degC", 3.0),
        ]
    slug = spec.slug
    if slug is not None:
        channels += [("slug_temperature", "degC", 2.0)]
    rng = np.random.default_rng(20261109)
    parts = []
    for channel, unit, rate in channels:
        t_s = np.arange(0.05, end_s, 1.0 / rate)
        status = np.full(t_s.size, "ok")
        if channel == "balance.mass":
            values = balance_g(t_s)
            if spec.mass_noise_g > 0:
                values = values + rng.normal(0.0, spec.mass_noise_g, t_s.size)
            for when in spec.balance_spikes:
                values[int(np.argmin(np.abs(t_s - when)))] += 344.0
            status = np.where(np.arange(t_s.size) % 30 == 0, "ok", "settling")
        elif channel == "contact_switch":
            closed = (t_s >= CONTACT_S[0]) & (t_s <= CONTACT_S[1]) & (not spec.dead_contact_switch)
            values = np.where(closed, 4.98, 0.0)
        elif bb is not None and channel in ("outer_wall_temperature", "inner_wall_temperature"):
            values = np.full(t_s.size, bb.walls_c)
        elif bb is not None and channel == "blackbody_temperature":
            values = bb.reference_c + 0.02 * np.sin(t_s / 7.0)
        elif bb is not None and channel == "spare_temperature":
            values = np.full(t_s.size, bb.walls_c - 0.5)
        elif slug is not None and channel == "slug_temperature":
            values = slug_c(t_s, slug.holds_c)
        elif slug is not None and channel in ("outer_wall_temperature", "inner_wall_temperature"):
            values = np.full(t_s.size, slug.wall_c)
        elif channel == "outer_wall_temperature":
            values = outer_wall_c(t_s)
        elif channel == "inner_wall_temperature":
            values = inner_wall_c(t_s)
        elif channel == "heater.pv":
            values = np.full(t_s.size, HEATER_PV_C)
        elif channel == "ambient.humidity":
            values = np.full(t_s.size, ROOM_RH)
        elif channel == "ambient.pressure":
            values = np.full(t_s.size, 101_325.0)
        else:
            values = ROOM_C + 0.01 * t_s
        parts.append(
            pl.DataFrame(
                {
                    "t_mono_ns": np.rint(t_s * NS).astype(np.int64),
                    "channel": channel,
                    "value": values,
                    "unit": unit,
                    "status": status,
                }
            )
        )
    table = pl.concat(parts).sort("t_mono_ns", maintain_order=True)
    return table.select(
        "t_mono_ns",
        (pl.col("t_mono_ns") / NS).alias("t_mono_s"),
        pl.col("channel").cast(pl.Categorical),
        "value",
        pl.lit("measured").cast(pl.Categorical).alias("value_kind"),
        pl.col("value").alias("raw_value"),
        pl.lit(None, pl.String).alias("raw_text"),
        pl.lit("float").cast(pl.Categorical).alias("raw_kind"),
        pl.col("unit").cast(pl.Categorical),
        pl.lit(None, pl.Float64).alias("uncertainty"),
        pl.col("status").cast(pl.Categorical),
        pl.lit(None, pl.String).alias("source_record_id"),
        pl.lit(None, pl.String).alias("source_field"),
    )


VIDEO_PALETTE: tuple[tuple[int, int, int], ...] = (
    (40, 200, 90),
    (120, 140, 90),
    (200, 80, 90),
    (40, 80, 220),
    (220, 220, 40),
    (150, 40, 200),
    (20, 20, 20),
)


def video_colour(frame: int) -> tuple[int, int, int]:
    """The flat RGB colour of visible frame ``frame`` of a synthetic video (a cycle of 7)."""
    return VIDEO_PALETTE[frame % len(VIDEO_PALETTE)]


def _write_video(path: Path, frames: int) -> None:
    import av  # noqa: PLC0415 (the gui extra; only for real_video)

    with av.open(str(path), "w", format="matroska") as out:
        stream = out.add_stream("mjpeg", rate=30)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuvj420p"
        for i in range(frames):
            image = np.zeros((48, 64, 3), dtype=np.uint8)
            image[:] = video_colour(i)
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


def _config(spec: BundleSpec) -> str:
    """A ``config.toml`` with the NI thermocouple channels in high-resolution mode."""
    if not spec.wall_channels:
        return "[hardware]\n"
    lines = ["[[hardware.devices]]", 'name = "cdaq1"', 'adapter = "capa.devices.nidaq"', ""]
    names = ("TC_outer_wall", "TC_inner_wall") + (("TC_slug",) if spec.slug else ())
    for name in names:
        lines += [
            "[[hardware.devices.params.channels]]",
            'kind = "thermocouple"',
            f'name = "{name}"',
            'thermocouple_type = "K"',
            'adc_timing_mode = "HIGH_RESOLUTION"',
            "",
        ]
    return "\n".join(lines)


def _events(spec: BundleSpec, path: Path, end_s: float) -> None:
    rows: list[tuple[int, datetime, str, str, str, str, dict[str, Any] | None]] = []

    def at(t_s: float) -> tuple[int, datetime]:
        t_ns = round(t_s * NS)
        return t_ns, spec.started_utc + timedelta(microseconds=t_ns // 1000)

    t, wall = at(0.05)
    rows.append((t, wall, "camera.recording_started", "info", "camera:visible_cam0", "", None))
    if spec.pre_run_event:
        t_ns = 6_373_903_800
        wall = spec.started_utc + timedelta(microseconds=t_ns // 1000) - timedelta(seconds=243.508)
        rows.append((t_ns, wall, "camera.connected", "info", "camera:ir_cam0", "", None))
    windows, prefix = (SLUG_WINDOWS_S, "slug") if spec.slug else (WINDOWS_S, "ox")
    for index, (name, start, stop) in enumerate(windows):
        if start >= end_s:
            break
        if name in spec.omit_windows:
            continue
        meta = {"step_index": index, "step_kind": "acquire", "notes": f"{prefix} win={name}"}
        t, wall = at(start)
        msg = f"method.step.entered: idx={index}"
        rows.append((t, wall, "method.step.entered", "info", "method_executor", msg, meta))
        if stop <= end_s:
            t, wall = at(stop)
            msg = f"method.step.exited: idx={index}"
            rows.append((t, wall, "method.step.exited", "info", "method_executor", msg, meta))
    con = sqlite3.connect(path)
    try:
        con.execute(
            "CREATE TABLE events (id INTEGER PRIMARY KEY AUTOINCREMENT, t_mono_ns INTEGER NOT "
            "NULL, t_utc TEXT NOT NULL, kind TEXT NOT NULL, severity TEXT NOT NULL, source TEXT "
            "NOT NULL, message TEXT NOT NULL, metadata_json TEXT)"
        )
        con.execute("CREATE INDEX idx_events_t_mono_ns ON events (t_mono_ns)")
        con.execute("CREATE INDEX idx_events_kind ON events (kind)")
        con.executemany(
            "INSERT INTO events (t_mono_ns, t_utc, kind, severity, source, message, "
            "metadata_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (t, w.isoformat(), k, sev, src, msg, json.dumps(m) if m else None)
                for t, w, k, sev, src, msg, m in rows
            ],
        )
        con.commit()
    finally:
        con.close()


def _frame_clock(spec: BundleSpec, name: str, t_s: NDArray[np.float64]) -> pl.DataFrame:
    t_ns = np.rint(t_s * NS).astype(np.int64)
    start = np.datetime64(spec.started_utc.replace(tzinfo=None), "us")
    return pl.DataFrame(
        {
            "frame_idx": np.arange(t_ns.size, dtype=np.int64),
            "t_mono_ns": t_ns,
            "t_utc": start + (t_ns // 1000).astype("timedelta64[us]"),
            "capture_latency_s": np.zeros(t_ns.size),
            "camera": name,
        }
    ).with_columns(
        pl.col("t_utc").dt.replace_time_zone("UTC"), pl.col("camera").cast(pl.Categorical)
    )


def _manifest(spec: BundleSpec, end_s: float, timed_frames: int) -> dict[str, Any]:
    ended = spec.started_utc + timedelta(seconds=end_s)
    return {
        "run_id": spec.run_id,
        "bundle_schema_version": 2,
        "started_utc": spec.started_utc.isoformat().replace("+00:00", "Z"),
        "ended_utc": ended.isoformat().replace("+00:00", "Z"),
        "started_mono_ns_anchor": 539048158945300,
        "run_status": "aborted" if spec.aborted else "completed",
        "bundle_status": "sealed" if spec.sealed else "open",
        "exit_reason": "operator_abort" if spec.aborted else "procedure_complete",
        "operator": {"id": "tester", "display_name": "Test Operator"},
        "sample": {
            "id": spec.sample_id,
            "material": spec.material,
            "thickness_mm": 7.0,
            "mass_g": SPECIMEN_DRY_MASS_G,
            "extra": {
                **(
                    {}
                    if spec.nominal_diameter_mm is None
                    else {"nominal_diameter_mm": spec.nominal_diameter_mm}
                ),
                **(
                    {}
                    if spec.oxygen_fraction is None
                    else {"o2_mole_fraction_nominal": spec.oxygen_fraction}
                ),
                **(
                    {}
                    if spec.target_flux_kw_m2 is None
                    else {"target_flux_kw_m2": spec.target_flux_kw_m2}
                ),
                **(
                    {}
                    if spec.nominal_thickness_mm is None
                    else {"nominal_thickness_mm": spec.nominal_thickness_mm}
                ),
                **(_blackbody_extra(spec.blackbody) if spec.blackbody else {}),
            },
        },
        "procedure": {
            "id": "capa.builtin.free_run" if spec.blackbody else "capa.builtin.recipe_runner",
            "version": "0.1",
        },
        "domain_profile": {"id": PROFILE_ID, "standard_refs": []},
        "tags": ["synthetic", "calibration", "blackbody"]
        if spec.blackbody
        else ["synthetic", "emissivity", "copper-slug"]
        if spec.slug
        else ["synthetic"],
        "data_shape": {
            "channel_samples": {"path": "scalars.parquet", "layout": "normalized_long"},
            "device_records": [],
        },
        "integrity": {"status": "ok" if spec.sealed else "unknown"},
        "cameras": [
            {
                "name": "visible_cam0",
                "adapter": "capa.devices.camera.webcam",
                "kind": "visible",
                "model": "C930e",
                "output_path": "video/visible_cam0.mkv",
                "frames_path": "video/visible_cam0.frames.parquet",
                "meta_path": None,
                "frame_count": spec.video_frames,
                "recorded": True,
            },
            {
                "name": "ir_cam0",
                "adapter": "capa_flir.flir_ir",
                "kind": "ir",
                "output_path": "video/ir_cam0.csq",
                "frames_path": "video/ir_cam0.frames.parquet",
                "meta_path": "video/ir_cam0.csq.meta.json",
                "frame_count": timed_frames,
                "started_mono_ns_offset": round(spec.ir_start_s * NS),
                "recorded": True,
            },
        ],
        "a_field_from_a_newer_capa": {"kept": True},
    }


def _blackbody_extra(scene: BlackbodyScene) -> dict[str, Any]:
    return {
        "view": scene.view,
        "setpoint_c": scene.setpoint_c,
        "lab_air_temp_c": scene.walls_c + 1.7,
        "lab_rh_percent": scene.rh_percent,
        "path_length_m": scene.path_m,
        "aperture_in": 1.0,
        **({"aoi_deg": scene.aoi_deg} if scene.aoi_deg is not None else {}),
    }


PROFILE_ID = "capa.profiles.capa_pyrolysis"


def _profile(spec: BundleSpec) -> str:
    """The specimen profile as capa writes it (``profiles/capa_pyrolysis.toml``)."""
    return (
        f'id = "{PROFILE_ID}"\n'
        "standard_refs = []\n\n"
        "[specimen]\n"
        f'id = "{spec.sample_id}"\n'
        f'material = "{spec.material}"\n'
        'form = "disk"\n'
        f"diameter_mm = {spec.profile_diameter_mm!r}\n"
        "thickness_mm = 7.04\n"
        f"initial_mass_g = {SPECIMEN_DRY_MASS_G!r}\n"
        "mounted_mass_g = 21.15\n"
        "assembly_mass_g = 124.34\n\n"
        "[program]\n"
        "target_heat_flux_kw_m2 = 25.0\n"
    )


def _seal(root: Path) -> None:
    lines = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix()
        lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {rel}\n")
    (root / "manifest.sha256").write_text("".join(sorted(lines, key=lambda s: s[66:])))


def make_bundle(parent: Path, spec: BundleSpec | None = None, **changes: Any) -> Path:
    """Write a synthetic bundle into ``parent`` and return its folder.

    Args:
        parent: Folder to write into; the bundle is ``parent / spec.run_id``.
        spec: What to write; defaults to :class:`BundleSpec`.
        **changes: Shorthand for ``spec.with_(**changes)``.
    """
    spec = (spec or BundleSpec()).with_(**changes)
    root = parent / spec.run_id
    (root / "video").mkdir(parents=True)
    end_s = 30.0 if spec.aborted else spec.duration_s

    _scalars(spec, end_s).write_parquet(root / "scalars.parquet")
    (root / "config.toml").write_text(_config(spec), encoding="utf-8")
    _events(spec, root / "events.sqlite", end_s)
    if spec.profile_diameter_mm is not None:
        (root / "profiles").mkdir()
        (root / "profiles/capa_pyrolysis.toml").write_text(_profile(spec))

    t_ir = ir_clock_s(spec)
    timed = spec.ir_frames - 1 if spec.trailing_frame_without_clock else spec.ir_frames
    _frame_clock(spec, "ir_cam0", t_ir[:timed]).write_parquet(root / "video/ir_cam0.frames.parquet")
    started = spec.started_utc.timestamp()
    csq = root / "video/ir_cam0.csq"
    write_csq(
        csq,
        spec.ir_frames,
        (lambda i: disc_counts(spec, i))
        if spec.ir_scene == "disc" and spec.blackbody is None and spec.slug is None
        else (lambda i: field_counts(spec, i)),
        ir_counters(spec),
        [started + t - 0.2 for t in t_ir],
        {**CAMERA_INFO_VALUES, **spec.camera_values},
        compressed=spec.compressed_ir,
    )
    if spec.truncated_tail:
        with csq.open("r+b") as fh:
            fh.truncate(csq.stat().st_size - 1000)
    sidecar = {
        "name": "ir_cam0",
        "adapter": "flir_ir",
        "model": "FLIR USB Video",
        "compression": spec.compressed_ir,
        "frame_count": timed,
        "atlas_version": "2.19.0",
        "final": True,
        **spec.sidecar,
    }
    (root / "video/ir_cam0.csq.meta.json").write_text(json.dumps(sidecar, indent=2))
    video_t = spec.video_start_s + spec.video_interval_s * np.arange(spec.video_frames)
    _frame_clock(spec, "visible_cam0", np.round(video_t, 9)).write_parquet(
        root / "video/visible_cam0.frames.parquet"
    )
    if spec.real_video:
        _write_video(root / "video/visible_cam0.mkv", spec.video_frames)
    else:
        (root / "video/visible_cam0.mkv").write_bytes(b"placeholder, not a video\n")

    manifest = _manifest(spec, end_s, timed)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if spec.sealed:
        _seal(root)
    if spec.missing_video:
        (root / "video/visible_cam0.mkv").unlink()
    if spec.extra_file:
        (root / "photos").mkdir()
        (root / "photos/after.jpg").write_bytes(b"\xff\xd8 not really a photo")
    return root
