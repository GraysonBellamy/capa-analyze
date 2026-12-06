"""A revision as scripts and the GUI read it: mass, mass loss rate, QA, export.

```python
result = ca.process(run, project="my_project")
result.mlr.to_frame()          # polars: time_s, mlr, mlr_p2_5, mlr_p97_5, mlr_sd, mlr_se
result.mass.to_frame()         # polars: time_s, mass_g, mass_lower_g, mass_upper_g
result.back_temperature.to_frame()  # polars: time_s, tc_back_1_k, tc_back_1_sigma_k, ...
result.back_temperature.sigma  # numpy: the total 1 sigma, K
result.qa.worst                # "info", "warning", "error" or None
result.export("out/")          # results as Excel and CSV
result.export("out/", ["results", "balance"], ["csv"], also=["plots"])
result.cavity().series         # polars: the cavity bands per 1 s row, K
```
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import polars as pl

from capa_analyze.app.cavity import CavityReport, cavity_report
from capa_analyze.bundle import Run
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.export import DEFAULT_DATA, DEFAULT_FORMATS, VideoSettings, export_run
from capa_analyze.pipeline.process import (
    PRODUCT,
    PRODUCT_1S,
    PRODUCT_PIXELS,
    PRODUCT_SAMPLES,
    SUMMARY,
)
from capa_analyze.pipeline.recipe import Recipe
from capa_analyze.pipeline.revision import Revision

MASS_COLUMNS = ("time_s", "mass_g", "mass_lower_g", "mass_upper_g")
MLR_COLUMNS = ("time_s", "mlr", "mlr_p2_5", "mlr_p97_5", "mlr_sd", "mlr_se")
TEMPERATURE_COLUMNS = (
    "time_s",
    "tc_back_1_k",
    "tc_back_1_sigma_k",
    "tc_sigma_shared_k",
    "tc_sigma_emis_ind_k",
    "tc_sigma_spatial_k",
    "tc_sigma_reflected_k",
    "tc_sigma_naive_k",
    "tc_sigma_camera_k",
    "tc_beyond_eps_lookup",
    "tc_ambient_unmeasured",
    "tc_back_1_spread_k",
)
WALL_COLUMNS = ("time_s", "inner_wall_k", "outer_wall_k", "heater_k")
_SEVERITY = {"info": 0, "warning": 1, "error": 2}


@dataclass(frozen=True)
class Table:
    """Some columns of a revision's 1 s product."""

    frame: pl.DataFrame

    def to_frame(self) -> pl.DataFrame:
        """The columns as a polars DataFrame."""
        return self.frame


@dataclass(frozen=True)
class Temperature(Table):
    """The back-face temperature and its budget on the 1 s grid, K."""

    @property
    def values(self) -> Any:
        """``tc_back_1_k`` as a numpy array."""
        return self.frame["tc_back_1_k"].to_numpy()

    @property
    def sigma(self) -> Any:
        """``tc_back_1_sigma_k`` (total 1 sigma) as a numpy array."""
        return self.frame["tc_back_1_sigma_k"].to_numpy()


@dataclass(frozen=True)
class QaReport:
    """The findings of a revision, most severe first."""

    items: tuple[dict[str, Any], ...]

    @property
    def worst(self) -> str | None:
        """The highest severity, or None when there are no findings."""
        if not self.items:
            return None
        return max((str(i["severity"]) for i in self.items), key=lambda s: _SEVERITY.get(s, 0))

    @property
    def codes(self) -> tuple[str, ...]:
        """The codes, in order."""
        return tuple(str(i["code"]) for i in self.items)

    def __len__(self) -> int:
        return len(self.items)


class Result:
    """A published revision.

    Args:
        revision: The revision.
        run: The run it came from, when it is open (some exports read the bundle).
    """

    def __init__(self, revision: Revision, run: Run | None = None) -> None:
        self.revision = revision
        self.run = run

    def __repr__(self) -> str:
        return f"Result({self.revision.run.run_id!r}, {self.rev_id!r})"

    @property
    def rev_id(self) -> str:
        """Revision id."""
        return self.revision.rev_id

    @property
    def path(self) -> Path:
        """Revision folder."""
        return self.revision.path

    def _has(self, name: str) -> bool:
        return name in self.revision.manifest.get("files", {})

    @cached_property
    def product(self) -> pl.DataFrame:
        """The 1 s product on exposure time.

        Raises:
            CapaAnalyzeError: The revision has none (an IR-only revision).
        """
        if not self._has(PRODUCT_1S):
            raise CapaAnalyzeError(f"Revision {self.rev_id} has no mass result.")
        return self.revision.table(PRODUCT_1S)

    @property
    def has_mass(self) -> bool:
        """True when the revision holds a mass result."""
        return self._has(PRODUCT_1S)

    @property
    def mass(self) -> Table:
        """Smoothed mass and its 95 % band, g."""
        return Table(self.product.select(MASS_COLUMNS))

    @property
    def mlr(self) -> Table:
        """Mass loss rate and its uncertainty, kg/m²/s."""
        return Table(self.product.select(MLR_COLUMNS))

    @property
    def back_temperature(self) -> Temperature:
        """Back-face temperature, its σ and budget components, K.

        ``tc_back_1_spread_k`` (the pixel temperatures' standard deviation) is
        missing from results made before it existed.
        """
        return Temperature(
            self.product.select([c for c in TEMPERATURE_COLUMNS if c in self.product.columns])
        )

    @property
    def walls(self) -> Table:
        """Inner and outer wall and heater temperatures, K."""
        return Table(self.product.select(WALL_COLUMNS))

    @cached_property
    def samples(self) -> pl.DataFrame:
        """Every balance sample in the window: mass, smoothed mass, residual, rate."""
        return self.revision.table(PRODUCT_SAMPLES)

    @cached_property
    def frames(self) -> pl.DataFrame | None:
        """One row per timed IR frame (region statistics, temperature, budget), or None without IR."""
        return self.revision.table(PRODUCT) if self._has(PRODUCT) else None

    @cached_property
    def pixels(self) -> pl.DataFrame | None:
        """The region's pixel temperatures at about 2 Hz: their mean (the back-face
        temperature), standard deviation and count per frame; None for a result made
        with ``temperature_of_mean_signal`` or by an earlier version."""
        return self.revision.table(PRODUCT_PIXELS) if self._has(PRODUCT_PIXELS) else None

    @cached_property
    def summary(self) -> dict[str, Any]:
        """Metrics: peak mass loss rate, total loss, closure, sources, exposure."""
        return dict(self.revision.json(SUMMARY)) if self._has(SUMMARY) else {}

    @cached_property
    def qa(self) -> QaReport:
        """The findings."""
        return QaReport(tuple(self.revision.json("qa.json")))

    @cached_property
    def recipe(self) -> Recipe:
        """The fully resolved recipe the revision used."""
        return Recipe.from_toml(self.revision.text("recipe.resolved.toml"))

    def cavity(self) -> CavityReport:
        """The cavity bands: the fitted geometry, the checks and each surface per 1 s row.

        Raises:
            CapaAnalyzeError: The revision was made before the cavity stage existed.
        """
        return cavity_report(self.revision)

    def export(
        self,
        folder: str | Path,
        data: Sequence[str] = DEFAULT_DATA["run"],
        formats: Sequence[str] = DEFAULT_FORMATS,
        also: Sequence[str] = (),
        *,
        video: VideoSettings | None = None,
        report: Callable[[int, int, str], None] | None = None,
    ) -> list[Path]:
        """Write data tables in the chosen formats, and other items, into a folder.

        Args:
            folder: Where to write.
            data: ``results``, ``balance``, ``ir_frames``.
            formats: ``excel``, ``csv``, ``parquet``; every format holds the same columns.
            also: ``plots``, ``report``, ``ir_maps``, ``video`` (the last two need the run).
            video: Window and speed of the video.
            report: Progress of the video: frames done, frames in all, what is being done.

        Raises:
            CapaAnalyzeError: An unknown name, or a table the revision does not have.
        """
        return export_run(
            self.run, self.revision, Path(folder), data, formats, also, video=video, report=report
        )
