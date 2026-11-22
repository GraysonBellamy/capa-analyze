"""Regions of interest in source-pixel coordinates.

Coordinates follow the production pipeline: ``x`` is the column, ``y`` is the
row, pixel centres sit at integer coordinates, and row 0 is the top of the
image. An ellipse's ``theta_rad`` turns its ``a`` axis from the +x direction
towards +y (clockwise as displayed). A pixel is inside when its centre
satisfies

    ((x - cx) cos θ + (y - cy) sin θ)² / a² + ((x - cx) sin θ - (y - cy) cos θ)² / b² <= 1

which is the rule of capa-tools ``make_ellipse_roi``.
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class EllipseRoi(BaseModel):
    """An elliptical region of interest.

    Attributes:
        cx: Centre column, pixels.
        cy: Centre row, pixels.
        a: Semi-axis along ``theta_rad``, pixels.
        b: Semi-axis across it, pixels.
        theta_rad: Rotation of the ``a`` axis from +x towards +y, radians.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["ellipse"] = "ellipse"
    cx: float
    cy: float
    a: float = Field(gt=0)
    b: float = Field(gt=0)
    theta_rad: float = 0.0

    @property
    def theta_deg(self) -> float:
        """Rotation in degrees, for display."""
        return math.degrees(self.theta_rad)

    def describe(self) -> str:
        """One line for people."""
        return (
            f"ellipse at ({self.cx:.1f}, {self.cy:.1f}) px, semi-axes {self.a:.1f} and "
            f"{self.b:.1f} px, rotated {self.theta_deg:.1f}°"
        )


Roi = EllipseRoi
"""Every ROI shape this version knows. Circle, polygon and bitmap come later."""
