"""Typed registry entries.

Each entry is one TOML file (an emissivity entry adds a CSV table beside it)
with two dates: ``measured_on``, when the calibration was made, and
``applies_from``, the first run date it applies to. The resolver uses
``applies_from``, because a later calibration is sometimes applied to earlier
runs on purpose.

Temperatures are kelvin unless a field name says otherwise; signal is camera
counts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, field_validator

EntryKind = Literal["camera", "mirror", "emissivity", "thermocouples", "rig", "timeline"]
KINDS: tuple[EntryKind, ...] = (
    "camera",
    "mirror",
    "emissivity",
    "thermocouples",
    "rig",
    "timeline",
)


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Entry(_Model):
    """Fields every entry has.

    Attributes:
        id: Unique name, such as ``E40_49033158/2026-10_blackbody``.
        kind: What the entry describes.
        measured_on: When the measurement was made.
        applies_from: First run date the entry applies to.
        description: One paragraph for people.
        source: Where the values came from (files and their hashes).
    """

    id: str
    kind: EntryKind
    measured_on: date
    applies_from: date
    description: str = ""
    source: dict[str, str] = Field(default_factory=dict)


PLANCK_KEYS = ("R1", "R2", "B", "F", "O", "alpha1", "alpha2", "beta1", "beta2", "X")


class CameraIdentity(_Model):
    """Which camera and lens an entry belongs to."""

    model: str
    serial: str
    lens: str = ""


class CameraEntry(Entry):
    """A camera response fit.

    Attributes:
        camera: The camera and lens.
        range_k: The range block the fit was made on, kelvin.
        factory: Constants stored in the camera for that range block.
        response: The fitted constants (same keys as ``factory``).
        fitted: Names of the fitted constants, in ``covariance`` order.
        covariance: Covariance of the fitted constants.
        rms_kelvin: Fit residual rms, K: the lack-of-fit floor.
    """

    kind: Literal["camera"] = "camera"
    camera: CameraIdentity
    range_k: tuple[float, float]
    factory: dict[str, float]
    response: dict[str, float]
    fitted: tuple[str, ...]
    covariance: tuple[tuple[float, ...], ...]
    rms_kelvin: float

    @field_validator("factory", "response")
    @classmethod
    def _keys(cls, value: dict[str, float]) -> dict[str, float]:
        missing = [k for k in PLANCK_KEYS if k not in value]
        if missing:
            raise ValueError(f"missing Planck constants: {', '.join(missing)}")
        return value

    def covariance_matrix(self) -> NDArray[np.float64]:
        """``covariance`` as an array, rows and columns in ``fitted`` order."""
        cov = np.array(self.covariance, dtype=np.float64)
        if cov.shape != (len(self.fitted), len(self.fitted)):
            raise ValueError(f"covariance {cov.shape} does not match {len(self.fitted)} constants")
        return cov

    def matches_factory(self, constants: dict[str, float], rtol: float = 1e-6) -> list[str]:
        """Names of factory constants a file's header disagrees with.

        Production's rule (``cal_transfer_ok``): R1, R2, B, F and O within
        ``np.isclose(rtol=1e-6, atol=1e-6)``. An empty list means the
        recording is on this fit's range block.
        """
        bad = []
        for key in ("R1", "R2", "B", "F", "O"):
            if key not in constants or not bool(
                np.isclose(constants[key], self.factory[key], rtol=rtol, atol=1e-6)
            ):
                bad.append(key)
        return bad


class MirrorEntry(Entry):
    """Fold-mirror reflectance in the camera's band."""

    kind: Literal["mirror"] = "mirror"
    rho: float = Field(gt=0, le=1)
    sigma_rho: float = Field(ge=0)


class EmissivityEntry(Entry):
    """An emissivity extraction: the rows a lookup is built from.

    Attributes:
        table: CSV file beside the entry with the extraction rows.
        calibration: Camera entry the extraction was made with.
        rho: Mirror reflectance it was made with.
        rh_percent: Relative humidity of the extraction run, %.
        distance_m: Total camera-to-object path of the extraction run, m.
        rows: Number of rows in the table.
    """

    kind: Literal["emissivity"] = "emissivity"
    table: str
    calibration: str
    rho: float
    rh_percent: float
    distance_m: float
    rows: int


class TcRole(_Model):
    """Thermocouple of one channel role."""

    type: Literal["K", "S"] = "K"
    high_speed_uv: float | None = None


class ThermocoupleEntry(Entry):
    """NI 9214 corrections, removed in the emf domain.

    Attributes:
        apply_modes: Timing modes in which the channel offsets apply.
        default_type: Thermocouple type of a role not listed.
        default_k_uv: High-speed offset of an unlisted type-K channel, µV.
        cold_junction_error_k: Module cold-junction error, K (every mode).
        cold_junction_ref_c: Temperature at which that error is turned into emf, °C.
        roles: Per channel role: type and high-speed offset.
    """

    kind: Literal["thermocouples"] = "thermocouples"
    apply_modes: tuple[str, ...]
    default_type: Literal["K", "S"] = "K"
    default_k_uv: float
    cold_junction_error_k: float
    cold_junction_ref_c: float
    roles: dict[str, TcRole] = Field(default_factory=dict)


class OpticalPath(_Model):
    """The rig's optical path.

    Attributes:
        kind: ``mirror`` (folded through the gold mirror at the midpoint) or ``direct``.
        distance_m: Total camera-to-object path, m.
        rh_percent_default: Relative humidity when no sensor reading exists, %.
        t_atm_k_default: Air temperature when no sensor reading exists, K.
        t_amb_k_default: Background temperature of the emissivity lookup floor, K.
    """

    kind: Literal["mirror", "direct"] = "mirror"
    distance_m: float
    rh_percent_default: float
    t_atm_k_default: float
    t_amb_k_default: float


class SegmentationImager(_Model):
    """The direct-view conversion of the image the region is detected on (production's
    segmentation image, whose masks were thresholded on it).

    The direct single-path FLIR model: ``s = ε τ τ_ext s_obj + (1 − ε) τ τ_ext s_refl
    + (1 − τ) s_atm + (1 − τ_ext) τ s_ext``.
    """

    emissivity: float
    atmosphere_k: float
    distance_m: float
    relative_humidity: float
    reflected_k: float
    external_optics_k: float
    external_optics_transmission: float


class FractionTable(_Model):
    """Extension-fraction background (capa-tools ``compute_effective_ambient``).

    Attributes:
        t_sample_c: Sample temperatures of the fraction rows, °C.
        insulation: Fraction of the sample's rise above the wall seen on the insulation ring.
        sample_holder: The same for the sample holder.
        view_factors: View factor of each surface to the receiver.
        receiver: The receiver the view factors were traced for.
    """

    t_sample_c: tuple[float, ...]
    insulation: tuple[float, ...]
    sample_holder: tuple[float, ...]
    view_factors: dict[str, float]
    receiver: str = ""


class ImageScale(_Model):
    """The size of the IR image's pixels on the back face.

    The camera looks up at the painted face, and a sample's top sits flush with
    the cup's top, so the face's height, and with it the scale, follows the
    sample's thickness: a thinner sample puts the face farther from the camera,
    where a pixel covers more.

    Attributes:
        mm_per_px: Size of a displayed (320 × 240) pixel, mm, on a face
            ``reference_depth_mm`` below the cup's top.
        reference_depth_mm: Depth below the cup's top where ``mm_per_px`` was
            measured, mm.
        camera_distance_mm: Distance from the camera's projection point to that
            face along the optical path, mm.
        back_layer_mm: Adhesive and foil between a sample and its painted face, mm.
        source: Where the values come from.
    """

    mm_per_px: float = Field(default=0.4912, gt=0)
    reference_depth_mm: float = Field(default=12.0, ge=0)
    camera_distance_mm: float = Field(default=397.0, gt=0)
    back_layer_mm: float = Field(default=0.25, ge=0)
    source: str = (
        "painted-bar target TARGETA_r1 (2026-12-05): bars 1 to 3 at 65.40 px, 31.95 mm by "
        "photograph, grown 0.55 % at 270.6 C, face 12 mm below the cup's top; camera "
        "distance from the holder's 87.2 mm outer edge (95.6 px, 28.4 mm below the face); "
        "back layer: Resbond 904, 0.19 to 0.29 mm from its mass at 2700 kg/m3, and the foil"
    )

    def at_depth(self, depth_mm: float | None) -> float:
        """mm per displayed pixel on a face ``depth_mm`` below the cup's top.

        None gives the reference face's scale.
        """
        if depth_mm is None:
            return self.mm_per_px
        rise = self.reference_depth_mm - depth_mm
        return self.mm_per_px * (1.0 + rise / self.camera_distance_mm)


class FoilFacts(_Model):
    """The copper foil under the coupons (the bonded-region filter's heater-off step).

    Attributes:
        material: What it is.
        thickness_um: Thickness, µm.
        density_kg_m3: Density, kg/m³.
        cp_j_kgk: Specific heat, J/kg/K.
        k_293_w_mk: Conductivity of the alloy at 293 K, W/m/K (the pure metal's
            table, Ho, Powell and Liley 1972, is scaled to it).
    """

    material: str = "C11000 copper, annealed (110-ANN)"
    thickness_um: float = Field(default=12.7, gt=0)
    density_kg_m3: float = Field(default=8960.0, gt=0)
    cp_j_kgk: float = Field(default=385.0, gt=0)
    k_293_w_mk: float = Field(default=391.0, gt=0)


class RigEntry(Entry):
    """The rig: optical path, segmentation imager, fraction-table background, the IR
    image's scale and the foil under the coupons.

    The scale and the foil take the UMD CAPA values when an older rig file does
    not give them.
    """

    kind: Literal["rig"] = "rig"
    optical_path: OpticalPath
    segmentation_imager: SegmentationImager
    fraction_table: FractionTable
    image_scale: ImageScale = Field(default_factory=ImageScale)
    foil: FoilFacts = Field(default_factory=FoilFacts)


class TimelineFact(_Model):
    """One dated apparatus fact."""

    from_: date = Field(alias="from")
    fact: str
    note: str = ""

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)


class TimelineEntry(Entry):
    """Dated apparatus facts."""

    kind: Literal["timeline"] = "timeline"
    facts: tuple[TimelineFact, ...] = ()


ENTRY_MODELS: dict[str, type[Entry]] = {
    "camera": CameraEntry,
    "mirror": MirrorEntry,
    "emissivity": EmissivityEntry,
    "thermocouples": ThermocoupleEntry,
    "rig": RigEntry,
    "timeline": TimelineEntry,
}


@dataclass(frozen=True, eq=False)
class PaintRows:
    """The rows of an emissivity extraction, as arrays.

    Attributes:
        t_tc_k: Slug thermocouple temperature, K.
        s_tot: Raw ROI signal, counts.
        eps: Extracted emissivity.
        eps_1sigma: Its published 1 sigma.
        t_amb_eff_k: Effective background of each row, K.
        t_atm_k: Air temperature along the path, K.
        t_mirror_k: Mirror temperature, K.
        extra: Any other columns of the table.
    """

    t_tc_k: NDArray[np.float64]
    s_tot: NDArray[np.float64]
    eps: NDArray[np.float64]
    eps_1sigma: NDArray[np.float64]
    t_amb_eff_k: NDArray[np.float64]
    t_atm_k: NDArray[np.float64]
    t_mirror_k: NDArray[np.float64]
    extra: dict[str, NDArray[np.float64]] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.t_tc_k.size)


__all__ = [
    "ENTRY_MODELS",
    "KINDS",
    "PLANCK_KEYS",
    "CameraEntry",
    "CameraIdentity",
    "EmissivityEntry",
    "Entry",
    "EntryKind",
    "FoilFacts",
    "FractionTable",
    "ImageScale",
    "MirrorEntry",
    "OpticalPath",
    "PaintRows",
    "RigEntry",
    "SegmentationImager",
    "TcRole",
    "ThermocoupleEntry",
    "TimelineEntry",
    "TimelineFact",
]
