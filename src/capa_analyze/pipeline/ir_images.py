"""IR images in kelvin from a run's revision: each pixel through the retrieval.

The revision's per-frame table gives each timed frame's reflected background,
its provenance the atmosphere, and the recipe the registry entries; with those
a frame of counts becomes an image of object temperature through the mirror
path, each pixel with its own ε(T) from the emissivity curve, as processing
makes the pixel temperatures whose mean is the back-face temperature.
Processing evaluates the fraction-table background at each
pixel's temperature; an image here uses the frame's background, a difference
of a few hundredths of a kelvin. Used by the IR workspace and the composite
video.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from capa_analyze.bundle import Run
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.instrument import Instruments, Registry
from capa_analyze.methods.radiometry import atmosphere as atmo
from capa_analyze.methods.radiometry import planck
from capa_analyze.methods.radiometry.emissivity import build_curve
from capa_analyze.methods.radiometry.path import mirror_object_signal
from capa_analyze.methods.radiometry.solve import solve_together
from capa_analyze.pipeline.ir import recipe_pins
from capa_analyze.pipeline.recipe import Recipe
from capa_analyze.pipeline.revision import Revision


def run_atmosphere(revision: Revision) -> dict[str, Any] | None:
    """The air and mirror temperature and humidity a revision's temperatures used, or None."""
    try:
        prov = revision.json("provenance.json")
    except (OSError, ValueError):
        return None
    found = prov.get("inputs", {}).get("ir", {}).get("atmosphere")
    return dict(found) if isinstance(found, dict) else None


def run_instruments(run: Run, recipe: Recipe, registry: Registry | None = None) -> Instruments:
    """The registry entries of a run's date, with the recipe's pins.

    Raises:
        CapaAnalyzeError: The registry cannot serve the run.
    """
    registry = registry or Registry.builtin()
    return registry.resolve(run.clock.started_utc.date(), pins=recipe_pins(recipe))


@dataclass(frozen=True)
class PixelRetrieval:
    """What turns counts into object temperature for one run.

    Attributes:
        response: Camera response constants (``R1``, ``R2``, ``B``, ``F``, ``O``).
        tau: Transmission of one air segment of the mirror path.
        s_atm: Signal of the air.
        s_mirror: Signal of the mirror at its temperature.
        rho: Mirror reflectance.
        t_atm_k: Air temperature, K.
        t_mirr_k: Mirror temperature, K.
        curve_t: Emissivity lookup temperatures, K.
        curve_e: Emissivity lookup values.
    """

    response: Mapping[str, float]
    tau: float
    s_atm: float
    s_mirror: float
    rho: float
    t_atm_k: float = float("nan")
    t_mirr_k: float = float("nan")
    curve_t: NDArray[np.float64] | None = None
    curve_e: NDArray[np.float64] | None = None

    @classmethod
    def build(
        cls,
        instruments: Instruments,
        atmosphere: Mapping[str, Any],
        lookup_floor_delta_k: float = 55.0,
    ) -> PixelRetrieval:
        """From the registry entries, the revision's atmosphere and the lookup floor."""
        cal = dict(instruments.camera.response)
        tau = atmo.mirror_segment_transmission(
            instruments.rig.optical_path.distance_m,
            atmosphere["rh_percent"],
            atmosphere["t_atm_k"],
            cal,
        )
        rows = instruments.paint_rows
        floor = instruments.rig.optical_path.t_amb_k_default + lookup_floor_delta_k
        curve = build_curve(rows.t_tc_k, rows.eps, floor)[0]
        return cls(
            cal,
            float(tau),
            float(planck.signal(atmosphere["t_atm_k"], cal)),
            float(planck.signal(atmosphere["t_mirr_k"], cal)),
            float(instruments.mirror.rho),
            float(atmosphere["t_atm_k"]),
            float(atmosphere["t_mirr_k"]),
            np.asarray(curve.t_k, dtype=np.float64),
            np.asarray(curve.eps, dtype=np.float64),
        )

    def own_emissivity(
        self,
        counts: NDArray[Any],
        background_k: float,
        *,
        tol: float = 1e-6,
        max_iter: int = 80,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Object temperature of each pixel with its own ε(T), and that ε.

        Args:
            counts: Raw counts (any shape).
            background_k: The frame's reflected background temperature, K.
            tol: The ε(T) loop stops when the largest change is under this.
            max_iter: Rounds at most.

        Returns:
            Temperature (K, NaN where the inversion has no answer) and emissivity,
            in the shape of ``counts``.
        """
        if self.curve_t is None or self.curve_e is None:
            raise CapaAnalyzeError("This retrieval has no emissivity curve.")
        c = np.asarray(counts, dtype=np.float64)
        t, eps = solve_together(
            c.ravel(),
            np.full(c.size, float(background_k)),
            dict(self.response),
            self.rho,
            self.tau,
            self.curve_t,
            self.curve_e,
            self.t_atm_k,
            self.t_mirr_k,
            None,
            tol=tol,
            max_iter=max_iter,
        )
        return t.reshape(c.shape), eps.reshape(c.shape)

    def temperature(
        self, counts: NDArray[Any], eps: float, background_k: float
    ) -> NDArray[np.float64]:
        """Object temperature of each pixel, K (NaN where the inversion has no answer).

        Args:
            counts: Raw counts (any shape).
            eps: The frame's emissivity.
            background_k: The frame's reflected background temperature, K.
        """
        s_obj = mirror_object_signal(
            np.asarray(counts, dtype=np.float64),
            self.s_atm,
            self.s_mirror,
            float(planck.signal(background_k, self.response)),
            self.rho,
            float(eps),
            self.tau,
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.asarray(planck.temperature(s_obj, self.response), dtype=np.float64)


def revision_instruments(revision: Revision) -> dict[str, Any]:
    """The registry folder and entries a revision's temperatures used (empty if none)."""
    try:
        prov = revision.json("provenance.json")
    except (OSError, ValueError):
        return {}
    found = prov.get("inputs", {}).get("ir", {}).get("instruments")
    return dict(found) if isinstance(found, dict) else {}


def pixel_retrieval(
    run: Run, revision: Revision, registry: Registry | None = None
) -> PixelRetrieval:
    """The pixel retrieval of a run's revision.

    The entries come from the registry the revision was made with (its
    provenance names the folder), and must still have the digests it recorded.

    Raises:
        CapaAnalyzeError: The revision has no temperature (no atmosphere recorded),
            the registry cannot serve the run, or an entry changed since.
    """
    atmosphere = run_atmosphere(revision)
    if atmosphere is None:
        raise CapaAnalyzeError(f"Revision {revision.rev_id} has no back-face temperature.")
    recipe = Recipe.from_toml(revision.text("recipe.resolved.toml"))
    recorded = revision_instruments(revision)
    if registry is None:
        root = recorded.get("registry")
        registry = Registry(Path(root)) if root and Path(root).is_dir() else Registry.builtin()
    instruments = run_instruments(run, recipe, registry)
    want = recorded.get("entries")
    if isinstance(want, dict) and want != instruments.digests():
        raise CapaAnalyzeError(
            f"The instrument registry at {registry.root} no longer gives revision "
            f"{revision.rev_id} the entries it was made with. Process the run again."
        )
    return PixelRetrieval.build(instruments, atmosphere, recipe.ir.radiometry.lookup_floor_delta_k)


__all__ = [
    "PixelRetrieval",
    "pixel_retrieval",
    "revision_instruments",
    "run_atmosphere",
    "run_instruments",
]
