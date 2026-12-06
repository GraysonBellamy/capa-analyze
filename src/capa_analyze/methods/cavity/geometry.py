"""Where the cavity's edges sit in the IR image.

The camera looks up through the fold mirror at the painted face and the
cavity under it. Every edge of the cavity is a circle of radius ``R`` at a
depth ``z`` below the cup's top (a sample's top is flush with it), and images
at ``r = R / (ifov × (distance − z))`` displayed pixels, ``distance`` being the
camera's projection point to the cup-top plane along the optical path.

Lengths are metres, angles radians, image positions displayed (320 × 240)
pixels.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True, slots=True)
class CavityDims:
    """The cavity's measured dimensions, m. Depths are below the cup's top.

    Attributes:
        cup_depth: Depth of the insulation ring's underside (the cup's depth).
        cup_floor_thickness: The cup floor sheet under the ring.
        cup_floor_bore: Diameter of the cup floor's opening.
        holder_bore: Diameter of the holder's bore.
        holder_bore_depth: Depth of the holder's bore below the cup floor.
        holder_od: The holder's outer diameter.
        holder_outer_chamfer: Chamfer on the holder's outer bottom corner; the
            camera sees the outer edge at its top.
        holder_corner_visible: Radius at which the camera sees the holder bore's
            rounded bottom corner, at the holder's underside.
        ring_bore_nominal: The insulation ring's punched bore (diameter); each
            run's is fitted, this is a starting value.
        tube_bore: Diameter of the cooled tube below the holder.
        tube_length: Length of the cooled tube below the holder.
        anchor_bore: Inner diameter of the copper anchor ring under a coupon.
        anchor_thickness: Its thickness.
    """

    cup_depth: float
    cup_floor_thickness: float
    cup_floor_bore: float
    holder_bore: float
    holder_bore_depth: float
    holder_od: float
    holder_outer_chamfer: float
    holder_corner_visible: float
    ring_bore_nominal: float
    tube_bore: float
    tube_length: float
    anchor_bore: float
    anchor_thickness: float

    @property
    def holder_top(self) -> float:
        """Depth of the holder bore's top, under the cup floor, m."""
        return self.cup_depth + self.cup_floor_thickness

    @property
    def holder_underside(self) -> float:
        """Depth of the holder's underside, m."""
        return self.holder_top + self.holder_bore_depth

    @property
    def holder_edge_depth(self) -> float:
        """Depth at which the camera sees the holder's outer edge (the chamfer's top), m."""
        return self.holder_underside - self.holder_outer_chamfer

    @property
    def holder_centre_depth(self) -> float:
        """Depth the holder's measured centre is taken at: the middle of its outer chamfer, m."""
        return self.holder_underside - 0.5 * self.holder_outer_chamfer


@dataclass(frozen=True, slots=True)
class CameraGeometry:
    """The camera's view of the cavity.

    Attributes:
        distance: Projection point to the cup-top plane along the optical path, m.
        ifov: Angle a displayed pixel subtends, rad.
        blur_sigma_px: The blur, one Gaussian, px.
        slant_px_per_m: Shift of a circle's centre per metre of depth (x, y), px.
        side_sectors_deg: The mirror's clean sectors ``(start, end)``, degrees
            about the face centre, x right and y down; ``start > end`` wraps
            through 0.
    """

    distance: float
    ifov: float
    blur_sigma_px: float
    slant_px_per_m: tuple[float, float]
    side_sectors_deg: tuple[tuple[float, float], ...]

    def scale_at(self, z: float) -> float:
        """Size of a displayed pixel on a plane ``z`` m below the cup's top, m."""
        return self.ifov * (self.distance - z)

    def image_radius(self, radius: float, z: float) -> float:
        """Image radius, px, of a circle of ``radius`` m at depth ``z`` m."""
        return radius / (self.ifov * (self.distance - z))


@dataclass(frozen=True, slots=True)
class CavitySetup:
    """The cavity and the camera together: everything the image model takes
    from the registry."""

    dims: CavityDims
    camera: CameraGeometry

    @property
    def holder_edge_px(self) -> float:
        """Image radius at which the holder's outer edge should sit, px."""
        d = self.dims
        return self.camera.image_radius(0.5 * d.holder_od, d.holder_edge_depth)

    @property
    def corner_px(self) -> float:
        """Image radius of the holder bore's visible bottom corner, px."""
        d = self.dims
        return self.camera.image_radius(d.holder_corner_visible, d.holder_underside)

    def scaled(self, factor: float) -> CavitySetup:
        """The same cavity with every image length ``factor`` times what the camera
        facts give: the camera a little nearer or further, or refocused. Over the
        cavity's few centimetres of depth the two look the same, so the pixel's angle
        takes the whole factor (and the slant, in px, with it)."""
        cam = self.camera
        return dataclasses.replace(
            self,
            camera=dataclasses.replace(
                cam,
                ifov=cam.ifov / factor,
                slant_px_per_m=(cam.slant_px_per_m[0] * factor, cam.slant_px_per_m[1] * factor),
            ),
        )

    def anchor_px(self, face_depth: float) -> float:
        """Image radius, px, of the anchor ring's inner edge under a face at
        ``face_depth`` m.

        The edge is placed at the anchor's lower inner corner, its thickness below
        the face: the copper ring's inner wall between its two corners is seen end-on,
        about 85° from face-on, where even an oxidised wall mirrors the face just
        above it, so the face reaches the lower corner in the image.
        """
        d = self.dims
        return self.camera.image_radius(0.5 * d.anchor_bore, face_depth + d.anchor_thickness)


def in_sectors(azimuth_deg: ArrayLike, sectors: Sequence[tuple[float, float]]) -> NDArray[np.bool_]:
    """Whether each azimuth (degrees) lies in one of ``sectors``, ends included.

    A sector ``(start, end)`` with ``start > end`` wraps through 0.
    """
    az = np.asarray(azimuth_deg, dtype=float) % 360.0
    out = np.zeros(az.shape, dtype=bool)
    for lo, hi in sectors:
        out |= ((az >= lo) & (az <= hi)) if lo <= hi else ((az >= lo) | (az <= hi))
    return out


__all__ = ["CameraGeometry", "CavityDims", "CavitySetup", "in_sectors"]
