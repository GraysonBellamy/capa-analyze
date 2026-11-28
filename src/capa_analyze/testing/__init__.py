"""Test helpers that ship with the package.

The synthetic bundle generator lives here so downstream projects can build
small valid bundles for their own tests. Production code never imports this
package.
"""

from __future__ import annotations

from capa_analyze.testing.bundle import (
    CONTACT_S,
    HEATER_STEP_G,
    MASS_LOSS_G,
    MASS_START_G,
    MASS_TAU_S,
    SLUG_SPEC,
    SLUG_WINDOWS_S,
    SPECIMEN_DRY_MASS_G,
    WINDOWS_S,
    BlackbodyScene,
    BundleSpec,
    SlugScene,
    balance_g,
    blackbody_counts,
    disc_counts,
    disc_mask,
    disc_temperature_k,
    field_counts,
    inner_wall_c,
    ir_clock_s,
    loss_rate_g_per_s,
    make_bundle,
    outer_wall_c,
    pattern_counts,
    slug_c,
    slug_counts,
    slug_face,
    slug_plate_mask,
    specimen_loss_g,
    video_colour,
)

__all__ = [
    "CONTACT_S",
    "HEATER_STEP_G",
    "MASS_LOSS_G",
    "MASS_START_G",
    "MASS_TAU_S",
    "SLUG_SPEC",
    "SLUG_WINDOWS_S",
    "SPECIMEN_DRY_MASS_G",
    "WINDOWS_S",
    "BlackbodyScene",
    "BundleSpec",
    "SlugScene",
    "balance_g",
    "blackbody_counts",
    "disc_counts",
    "disc_mask",
    "disc_temperature_k",
    "field_counts",
    "inner_wall_c",
    "ir_clock_s",
    "loss_rate_g_per_s",
    "make_bundle",
    "outer_wall_c",
    "pattern_counts",
    "slug_c",
    "slug_counts",
    "slug_face",
    "slug_plate_mask",
    "specimen_loss_g",
    "video_colour",
]
