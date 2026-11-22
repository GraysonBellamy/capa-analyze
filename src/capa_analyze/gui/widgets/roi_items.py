"""The ellipse region as a draggable item on the image.

Handles: drag the inside to move the centre, the right handle to change the
``a`` semi-axis, the bottom handle to change ``b``, the round handle to
rotate. The image item draws pixel (column i, row j) over the square
[i, i+1) × [j, j+1); a region's pixel centres sit at integers, so item
coordinates are region coordinates plus one half.
"""

from __future__ import annotations

import math
from typing import Any

import pyqtgraph as pg
from PySide6.QtCore import QPointF

from capa_analyze.core.geometry import EllipseRoi

_HALF = 0.5
_DIAG = 0.5 * 2.0**-0.5


def roi_to_state(roi: EllipseRoi) -> dict[str, Any]:
    """pyqtgraph ROI state (origin, size, angle in degrees) for a region."""
    c, s = math.cos(roi.theta_rad), math.sin(roi.theta_rad)
    cx, cy = roi.cx + _HALF, roi.cy + _HALF
    x0 = cx - (c * roi.a - s * roi.b)
    y0 = cy - (s * roi.a + c * roi.b)
    return {"pos": (x0, y0), "size": (2 * roi.a, 2 * roi.b), "angle": math.degrees(roi.theta_rad)}


def state_to_roi(
    pos: tuple[float, float], size: tuple[float, float], angle_deg: float
) -> EllipseRoi:
    """The region a pyqtgraph ROI state describes."""
    a, b = abs(size[0]) / 2, abs(size[1]) / 2
    theta = math.radians(angle_deg)
    c, s = math.cos(theta), math.sin(theta)
    cx = pos[0] + c * a - s * b - _HALF
    cy = pos[1] + s * a + c * b - _HALF
    theta = math.atan2(math.sin(theta), math.cos(theta))
    return EllipseRoi(cx=cx, cy=cy, a=max(a, 0.5), b=max(b, 0.5), theta_rad=theta)


class EllipseRoiItem(pg.EllipseROI):  # type: ignore[misc]
    """An ellipse with handles for centre, both axes and rotation."""

    def __init__(self, roi: EllipseRoi) -> None:
        state = roi_to_state(roi)
        super().__init__(
            state["pos"],
            state["size"],
            angle=state["angle"],
            pen=pg.mkPen("#39d353", width=2),
            hoverPen=pg.mkPen("#ffffff", width=2),
            handlePen=pg.mkPen("#39d353"),
            movable=True,
            rotatable=True,
            resizable=True,
        )

    def _addHandles(self) -> None:
        self.addScaleHandle([1.0, 0.5], [0.5, 0.5])
        self.addScaleHandle([0.5, 1.0], [0.5, 0.5])
        self.addRotateHandle([0.5 + _DIAG, 0.5 - _DIAG], [0.5, 0.5])

    def region(self) -> EllipseRoi:
        """The region the item shows now."""
        pos: QPointF = self.pos()
        size = self.size()
        return state_to_roi((pos.x(), pos.y()), (size[0], size[1]), float(self.angle()))

    def set_region(self, roi: EllipseRoi) -> None:
        """Move the item to a region without emitting change-finished."""
        state = roi_to_state(roi)
        self.setState(state, update=False)
        self.stateChanged(finish=False)
