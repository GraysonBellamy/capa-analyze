"""How a filter is drawn: one colour per test, dimming for trimming, scales for maps.

Shared by the IR image's Filter layer, its legend and the filter panel, so a
step's swatch in the panel is the colour of its pixels on the image.

- **Tests** have a categorical colour each, by kind (never by position, so a
  test keeps its colour in every filter): the first three slots of the
  dataviz reference palette, which pass its colour-vision checks with all
  pairs on screen (worst CVD ΔE 9.2, normal-vision 24.0). The ring
  comparison's two sides share its colour; the hover readout says which.
- **Finishing steps** (edge trim, margin, small pieces) dim the pixels they
  trim rather than colour them: they say "not used", not "found".
- **The kept region** has a two-tone outline (dark outside, light inside), so
  it reads on any part of the image, and its pixels stay unpainted.
- **Step maps** use a diverging blue–grey–red scale around zero for signed
  quantities (heat lost, the difference from the ring) and a one-hue blue
  ramp for the others (a time, a depth).
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from numpy.typing import NDArray
from scipy import ndimage as ndi

TEST_COLOURS = {
    "heater_off_loss": "#2a78d6",
    "sudden_fall": "#eb6834",
    "ring_deviation": "#1baf7a",
}
"""Colour of each test, by kind."""
OTHER_TEST = "#6250d6"
"""A test kind this table does not name yet."""
TEST_ALPHA = 175
DIM = (0, 0, 0, 165)
"""Pixels a finishing step trimmed."""
OUTLINE_DARK = (11, 11, 11, 255)
OUTLINE_LIGHT = (252, 252, 251, 255)

DIVERGING = ("#2a78d6", "#f0efec", "#e34948")
"""Blue, the neutral midpoint and red: a signed map (negative blue)."""
SEQUENTIAL = ("#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b")
"""One blue ramp, light to dark: a magnitude map."""
SIGNED_MAPS = ("heater_off_loss", "ring_deviation")
"""Step kinds whose map is signed (zero is meaningful)."""

MAP_UNITS = {
    "edge_trim": "mm",
    "heater_off_loss": "W/m²",
    "sudden_fall": "s",
    "ring_deviation": "K",
}
MAP_WHAT = {
    "edge_trim": "distance inside the region's edge",
    "heater_off_loss": "change in the heat from above at heater-off (negative: lost)",
    "sudden_fall": "time of the first sudden fall (blank: never fell)",
    "ring_deviation": "difference from the foil at the same radius",
}


def is_test(kind: str) -> bool:
    """A test (coloured), not a finishing step (dimmed)."""
    return kind not in ("edge_trim", "margin", "drop_small_pieces")


def colour(kind: str) -> str:
    """The hex colour of a test kind."""
    return TEST_COLOURS.get(kind, OTHER_TEST)


def rgba(kind: str) -> tuple[int, int, int, int]:
    """The overlay colour of a step kind (a test's colour, or the dimming)."""
    if not is_test(kind):
        return DIM
    c = colour(kind).lstrip("#")
    return (int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16), TEST_ALPHA)


def colour_map(kind: str) -> pg.ColorMap:
    """The scale of a step's map."""
    stops = DIVERGING if kind in SIGNED_MAPS else SEQUENTIAL
    return pg.ColorMap(np.linspace(0.0, 1.0, len(stops)), list(stops))


def outline(mask: NDArray[np.bool_]) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """The two rings just inside a mask's edge: the outer (dark) and the inner (light)."""
    one = ndi.binary_erosion(mask, border_value=0)
    two = ndi.binary_erosion(one, border_value=0)
    return np.asarray(mask & ~one), np.asarray(one & ~two)


__all__ = [
    "DIM",
    "MAP_UNITS",
    "MAP_WHAT",
    "SIGNED_MAPS",
    "TEST_COLOURS",
    "colour",
    "colour_map",
    "is_test",
    "outline",
    "rgba",
]
