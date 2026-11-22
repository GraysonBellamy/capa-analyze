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
    SPECIMEN_DRY_MASS_G,
    WINDOWS_S,
    BlackbodyScene,
    BundleSpec,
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
    specimen_loss_g,
    video_colour,
)

__all__ = [
    "CONTACT_S",
    "HEATER_STEP_G",
    "MASS_LOSS_G",
    "MASS_START_G",
    "MASS_TAU_S",
    "SPECIMEN_DRY_MASS_G",
    "WINDOWS_S",
    "BlackbodyScene",
    "BundleSpec",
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
    "specimen_loss_g",
    "video_colour",
]
