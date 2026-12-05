"""What the IR workspace's filter panel shows and changes.

The panel lists the filters (the package's and the project's ``filters/``),
the run's filter with its steps and numbers, and a live preview: the filter
run over the accepted result's pixel temperatures (the region before
filtering, at about 2 Hz) with the numbers on screen, so each step's map, the
pixels it removes and the back-face temperature over the region it leaves
show before anything is applied. Every change is a change to the run's recipe
(``ir.filter.name``, ``ir.filter.judge_at_s``,
``ir.filter.changes.<step>.<setting>``) listed above the tabs with the
others; Apply saves them and processes once.
"""

from __future__ import annotations

import shutil
from dataclasses import asdict
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QObject, Signal

from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.core.geometry import EllipseRoi
from capa_analyze.gui.viewmodels.ir import IrModel
from capa_analyze.gui.viewmodels.run import RunModel
from capa_analyze.methods.filters import FilterResult, FilterSpec, Scene, run_filter
from capa_analyze.pipeline.ir import PIXEL_BLOCK, PixelCube, face_scale, filter_scene
from capa_analyze.pipeline.products import IR_PIXELS
from capa_analyze.pipeline.recipe import Recipe
from capa_analyze.pipeline.region_filter import (
    available_filters,
    effective_filter,
    read_filter,
    settle_filter,
    write_filter,
)

PREFIX = "ir.filter."


class FilterModel(QObject):
    """View-model of the filter panel.

    Signals:
        changed: The filters, the run's filter or the preview changed.
    """

    changed = Signal()

    def __init__(self, review: RunModel, ir: IrModel, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.review = review
        self.ir = ir
        self._cache: dict[Any, Any] = {}
        # The IR model resets on a new run or result first; this one follows it, before
        # the workspace redraws (the workspace connects after it).
        ir.changed.connect(self._reset)
        review.pendingChanged.connect(self._pending)

    def _reset(self) -> None:
        for name in ("filters", "_cube", "_scene", "preview", "_placed"):
            self.__dict__.pop(name, None)
        self._cache.clear()
        self.changed.emit()

    def _pending(self) -> None:
        self.__dict__.pop("preview", None)
        self.__dict__.pop("_placed", None)
        self.changed.emit()

    # The filters

    @property
    def folder(self) -> Path | None:
        """The project's filters folder, or None without a project."""
        project = self.review.session.project
        return None if project is None else project.filters_dir

    @cached_property
    def filters(self) -> dict[str, FilterSpec]:
        """The filters by name (an invalid project file leaves only the package's)."""
        try:
            return available_filters(self.folder)
        except CapaAnalyzeError:
            return available_filters()

    def _recipe(self) -> Recipe | None:
        """The run's recipe with the changes not applied yet."""
        if self.review.session.run is None:
            return None
        try:
            recipe = self.review.session.resolved_recipe()
            return settle_filter(recipe.with_settings(self.review.changes.settings), self.filters)
        except CapaAnalyzeError:
            return None

    @property
    def spec(self) -> FilterSpec | None:
        """The run's filter as it stands: its file's numbers with the run's changes."""
        recipe = self._recipe()
        if recipe is None:
            return None
        try:
            return effective_filter(recipe)
        except CapaAnalyzeError:
            return None

    @property
    def name(self) -> str | None:
        """The run's filter's name."""
        recipe = self._recipe()
        return None if recipe is None else recipe.ir.filter.name

    def file_spec(self) -> FilterSpec | None:
        """The run's filter as its file has it (without the run's changes)."""
        name = self.name
        return None if name is None else self.filters.get(name)

    def changed_settings(self) -> set[tuple[str, str]]:
        """``(step id, setting)`` the run changes from its filter file."""
        spec, base = self.spec, self.file_spec()
        if spec is None or base is None:
            return set()
        out = set()
        for step in spec.steps:
            try:
                original = base.step(step.id)
            except CapaAnalyzeError:
                continue
            a, b = asdict(step.settings), asdict(original.settings)
            out |= {(step.id, k) for k in a if a[k] != b[k]}
            if step.enabled != original.enabled:
                out.add((step.id, "enabled"))
        return out

    # Changes

    def _without(self, path: str) -> Recipe | None:
        """The run's recipe with every change not applied yet but the one at ``path``."""
        try:
            others = {k: v for k, v in self.review.changes.settings.items() if k != path}
            recipe = self.review.session.resolved_recipe().with_settings(others)
            return settle_filter(recipe, self.filters)
        except CapaAnalyzeError:
            return None

    def _set(self, path: str, value: Any, baseline: Any) -> None:
        """Keep a change only where it differs from what the run would use without it."""
        self.review.set_setting(path, None if value == baseline else value)

    def _step_value(self, path: str, step_id: str, attr: str | None) -> Any:
        recipe = self._without(path)
        if recipe is None:
            return None
        try:
            step = effective_filter(recipe).step(step_id)
        except CapaAnalyzeError:
            return None
        return step.enabled if attr is None else getattr(step.settings, attr)

    def set_filter(self, name: str) -> None:
        """Use another filter for this run (its own numbers: the run's changes are dropped)."""
        for path in [p for p in self.review.changes.settings if p.startswith(PREFIX + "changes")]:
            self.review.set_setting(path, None)
        path = PREFIX + "name"
        baseline = self._without(path)
        self._set(path, name, None if baseline is None else baseline.ir.filter.name)

    def set_value(self, step_id: str, setting: str, value: Any) -> None:
        """Change one number of one step for this run."""
        path = f"{PREFIX}changes.{step_id}.{setting}"
        self._set(path, value, self._step_value(path, step_id, setting))

    def set_enabled(self, step_id: str, enabled: bool) -> None:
        """Switch one step on or off for this run."""
        path = f"{PREFIX}changes.{step_id}.enabled"
        self._set(path, enabled, self._step_value(path, step_id, None))

    def set_judge_at(self, seconds: float | None) -> None:
        """Judge the region at an exposure second for this run, or at the filter's own."""
        path = PREFIX + "judge_at_s"
        baseline = self._without(path)
        self._set(path, seconds, None if baseline is None else baseline.ir.filter.judge_at_s)

    def reset(self) -> None:
        """Drop this run's pending filter changes."""
        for path in [p for p in self.review.changes.settings if p.startswith(PREFIX)]:
            self.review.set_setting(path, None)

    def save_as(self, name: str, title: str) -> Path:
        """Save the run's filter, numbers as on screen, as a project filter, and use it.

        Raises:
            CapaAnalyzeError: No project, or no filter to save.
        """
        folder, spec = self.folder, self.spec
        if folder is None:
            raise CapaAnalyzeError("Open a project: filter files are kept in its filters folder.")
        if spec is None:
            raise CapaAnalyzeError("The run has no filter to save.")
        data = {**spec.to_dict(), "name": name, "title": title, "judge_at": spec.judge_at}
        path = write_filter(FilterSpec.from_dict(data), folder / f"{name}.toml")
        self.__dict__.pop("filters", None)
        self.reset()
        self.set_filter(name)
        return path

    def import_file(self, source: Path) -> str:
        """Copy a filter file into the project's filters folder and use it.

        Raises:
            CapaAnalyzeError: No project, or the file is not a valid filter.
        """
        folder = self.folder
        if folder is None:
            raise CapaAnalyzeError("Open a project: filter files are kept in its filters folder.")
        spec = read_filter(source)
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{spec.name}.toml"
        if source.resolve() != target.resolve():
            shutil.copyfile(source, target)
        self.__dict__.pop("filters", None)
        self.set_filter(spec.name)
        return spec.name

    # The preview

    @cached_property
    def _cube(self) -> tuple[PixelCube, EllipseRoi, float] | None:
        """The accepted result's pixel temperatures, its region and its heater-off time."""
        result = self.ir.result
        project = self.review.session.project
        if result is None or project is None or result.frames is None:
            return None
        key = result.revision.manifest.get("products", {}).get(IR_PIXELS)
        region = (result.summary.get("region") or {}).get("roi")
        if key is None or region is None:
            return None
        arrays = project.products(result.revision.run.run_id).get_arrays(IR_PIXELS, key)
        if arrays is None:
            return None
        frames = result.frames
        rows = np.searchsorted(frames["frame"].to_numpy(), arrays["frame"])
        time_s = frames["time_s"].to_numpy()[rows]
        cube = PixelCube(arrays["frame"], time_s, arrays["pixels"], arrays["steps"])
        exposure = result.summary.get("exposure") or {}
        origin = result.summary.get("exposure_origin_run_s")
        off = exposure.get("heater_off_s")
        if off is None or origin is None:
            return None
        return cube, EllipseRoi.model_validate(region), float(off) - float(origin)

    @property
    def can_preview(self) -> bool:
        """The accepted result has the pixel temperatures a preview needs."""
        return self._cube is not None and self.ir.instruments is not None

    @property
    def heater_off_s(self) -> float | None:
        """The exposure second the heater moved away, from the accepted result."""
        found = self._cube
        return None if found is None else found[2]

    def circle(self) -> NDArray[np.bool_] | None:
        """The region before filtering, in native pixels."""
        found = self._cube
        if found is None:
            return None
        cube = found[0]
        shape = self._native_shape()
        out = np.zeros(shape, dtype=np.bool_)
        out[cube.pixels[:, 0], cube.pixels[:, 1]] = True
        return out

    def _native_shape(self) -> tuple[int, int]:
        source = self.review.session.ir
        h, w = source.shape if source is not None else (240, 320)
        return h // PIXEL_BLOCK, w // PIXEL_BLOCK

    def _scene_for(self, spec: FilterSpec) -> tuple[Scene, tuple[int, int]] | None:
        found = self._cube
        ins = self.ir.instruments
        circle = self.circle()
        if found is None or ins is None or circle is None:
            return None
        cube, roi, off = found
        judge = off if spec.judge_at == "heater_off" else float(spec.judge_at)
        key = ("scene", judge)
        if key not in self._cache:
            run = self.review.session.run
            if run is None:
                return None
            mm_per_px, _ = face_scale(run, ins.rig.image_scale)
            self._cache[key] = filter_scene(cube, circle, roi, off, judge, ins, mm_per_px)
        scene: tuple[Scene, tuple[int, int]] = self._cache[key]
        return scene

    @cached_property
    def preview(self) -> tuple[FilterResult, tuple[int, int]] | None:
        """The run's filter, numbers as on screen, over the accepted pixel temperatures."""
        spec = self.spec
        if spec is None:
            return None
        made = self._scene_for(spec)
        if made is None:
            return None
        scene, origin = made
        return run_filter(scene, spec, self._cache), origin

    def region(self) -> NDArray[np.bool_] | None:
        """The previewed region, in native pixels (the whole region with no steps)."""
        found = self.preview
        circle = self.circle()
        if found is None or circle is None:
            return circle
        result, (y0, x0) = found
        out = np.zeros_like(circle)
        out[y0 : y0 + result.region.shape[0], x0 : x0 + result.region.shape[1]] = result.region
        return out

    @cached_property
    def _placed(self) -> dict[str, tuple[NDArray[np.float64] | None, NDArray[np.bool_]]]:
        """Each step's map and removed pixels on the native frame, in the preview."""
        found = self.preview
        circle = self.circle()
        if found is None or circle is None:
            return {}
        result, (y0, x0) = found
        out = {}
        for r in result.steps:
            if r.outcome is None:
                continue
            o = r.outcome
            removed = np.zeros_like(circle)
            h, w = o.removed.shape
            removed[y0 : y0 + h, x0 : x0 + w] = o.removed
            measure = None
            if o.measure is not None:
                measure = np.full(circle.shape, np.nan)
                measure[y0 : y0 + h, x0 : x0 + w] = o.measure
            out[r.spec.id] = (measure, removed)
        return out

    def step_maps(
        self, step_id: str
    ) -> tuple[NDArray[np.float64] | None, NDArray[np.bool_]] | None:
        """One step's map and removed pixels in native pixels, or None."""
        return self._placed.get(step_id)

    @property
    def pending(self) -> bool:
        """The filter on screen has changes not applied yet."""
        return any(p.startswith(PREFIX) for p in self.review.changes.settings)

    def explain(self, row: int, col: int) -> str | None:
        """Why a native pixel counts or not, in the preview; None outside the region."""
        spec, circle, region = self.spec, self.circle(), self.region()
        if spec is None or circle is None or region is None or not spec.steps:
            return None
        inside = 0 <= row < circle.shape[0] and 0 <= col < circle.shape[1]
        if not inside or not circle[row, col]:
            return None
        if region[row, col]:
            return "kept: counts toward the back-face temperature"
        for step in spec.steps:
            found = self._placed.get(step.id)
            if found is None or not found[1][row, col]:
                continue
            measure = found[0]
            value = None if measure is None else float(measure[row, col])
            return _why(step.kind, step.settings, value)
        return "removed"

    def shares(self) -> dict[str, float]:
        """Each step's share of the region removed, in the preview."""
        found = self.preview
        circle = self.circle()
        if found is None or circle is None:
            return {}
        result, _ = found
        return result.removed_share(np.asarray(circle))

    def notes(self) -> dict[str, str]:
        """A short fact about what a step did, for those that ran, in the preview."""
        found = self.preview
        if found is None:
            return {}
        return {
            r.spec.id: r.outcome.note
            for r in found[0].steps
            if r.outcome is not None and r.outcome.note and not r.outcome.skipped
        }

    def skipped(self) -> dict[str, str]:
        """Why each step that did not run on this run was skipped, in the preview."""
        found = self.preview
        if found is None:
            return {}
        return {
            r.spec.id: r.outcome.note
            for r in found[0].steps
            if r.outcome is not None and r.outcome.skipped
        }

    def preview_temperature(self) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
        """Exposure time and mean pixel temperature over the previewed region."""
        found = self._cube
        region = self.region()
        if found is None or region is None or not region.any():
            return None
        cube = found[0]
        table = cube.region_table(region, np.zeros(cube.frame.size, dtype=np.int64))
        return table["time_s"].to_numpy(), table["t_mean_pixel_k"].to_numpy()


def _why(kind: str, s: Any, value: float | None) -> str:
    """One phrase saying why a step removed a pixel, with the pixel's value and the limit."""
    v = value if value is not None and np.isfinite(value) else None
    if kind == "edge_trim":
        return f"trimmed: within {s.edge_mm:g} mm of the region's edge"
    if kind == "heater_off_loss":
        lost = "" if v is None else f" ({-v:.0f} W/m²)"
        return (
            f"removed by heater-off loss: lost more than {s.loss_w_m2:g} W/m² of heat from "
            f"above when the heater moved away{lost}"
        )
    if kind == "sudden_fall":
        when = "" if v is None else f" at {v:.0f} s"
        return (
            f"removed by sudden fall: fell more than {s.fall_k:g} K within {s.window_s:g} s{when}"
        )
    if kind == "ring_deviation":
        if v is None:
            return "removed by ring comparison"
        side, limit = ("colder", s.below_k) if v < 0 else ("hotter", s.above_k)
        return (
            f"removed by ring comparison: {abs(v):.1f} K {side} than the foil at the same "
            f"radius (limit {limit:g} K)"
        )
    if kind == "margin":
        return f"trimmed: within {s.guard_mm:g} mm of removed foil or the interior's edge"
    if kind == "drop_small_pieces":
        return f"trimmed: in a piece smaller than {s.min_area_mm2:g} mm²"
    return f"removed by {kind}"


__all__ = ["FilterModel"]
