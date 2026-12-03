"""A working session: the open project, the selected run and its pending changes.

Plain Python. The GUI wraps it in a view-model; scripts can use it directly.
Results are kept in a project folder. A single bundle can be opened without a
project; one is needed when a result is first saved.

Changes to the run's decisions (a region drawn by hand, an exposure window set
by hand, a recipe setting) collect in :attr:`Session.changes`
until :meth:`Session.apply` saves them together in the run's override file and
processes the run once. :meth:`Session.save_changes` saves them without
processing, for a caller that queues the run itself. :meth:`Session.discard`
drops them.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, fields
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from capa_analyze.app import processing, services, storage
from capa_analyze.app.jobs import JobHandle, JobObserver, JobRunner, JobSpec
from capa_analyze.app.results import Result
from capa_analyze.app.settings import Settings, user_name
from capa_analyze.bundle import Run, RunHealth
from capa_analyze.bundle.addenda import AddendumRecord, Measurement, NewFile, Observation
from capa_analyze.bundle.video import FrameClock, VideoReader
from capa_analyze.core.errors import (
    BundleError,
    BundleFileMissingError,
    CapaAnalyzeError,
    ConflictError,
    ProjectError,
)
from capa_analyze.core.geometry import EllipseRoi
from capa_analyze.export import DEFAULT_DATA, DEFAULT_FORMATS, export_run
from capa_analyze.ir.sources import FrameSource
from capa_analyze.methods.filters.steps import STEPS
from capa_analyze.pipeline.mass import exposure_stage
from capa_analyze.pipeline.recipe import Recipe, resolve
from capa_analyze.pipeline.region_filter import available_filters
from capa_analyze.pipeline.revision import Revision, RevisionStore
from capa_analyze.pipeline.sources import open_ir
from capa_analyze.project import (
    ExposureOverrides,
    Project,
    RoiDecision,
    RunOverrides,
    SettingDecision,
    WindowDecision,
)
from capa_analyze.project.overrides import IrOverrides
from capa_analyze.specimens import SpecimenDatabase


def default_roi(shape: tuple[int, int]) -> EllipseRoi:
    """A starting shape for a region drawn by hand: a centred circle, 30 % of the height."""
    height, width = shape
    radius = 0.3 * min(height, width)
    return EllipseRoi(cx=(width - 1) / 2, cy=(height - 1) / 2, a=radius, b=radius, theta_rad=0.0)


SETTING_LABELS = {
    "mass.smooth.segments": "smoothing segments",
    "mass.smooth.lambda_method": "smoothness chosen by:",
    "mass.smooth.lambda_value": "smoothing λ",
    "mass.smooth.cv_block_s": "cross-validation block (s):",
    "mass.smooth.cv_folds": "cross-validation folds:",
    "mass.smooth.cv_rule": "cross-validation takes:",
    "mass.smooth.grid": "values on whole seconds:",
    "mass.smooth.axis": "time scale of the fit:",
    "mass.heater_step_on": "heater-on step:",
}
"""Short names of the settings the workspaces change, for the list of changes."""
SETTING_VALUES = {
    "interpolate_samples": "interpolated from the samples",
    "evaluate_spline": "from the curve at each second",
    "epoch_microseconds": "microseconds since 1970",
    "exposure_seconds": "seconds from the exposure start",
    "v_curve": "V-curve",
    "blocked_cv": "cross-validation on blocks",
    "fixed": "set by hand",
    "one_se": "smoothest within one standard error",
    "minimum": "best prediction",
    "mean_5_15_s": "mean 5 to 15 s after contact",
    "extrapolated": "line back to contact",
}
"""Plain words for setting values that are names in the recipe."""


@lru_cache(maxsize=1)
def _filter_titles() -> dict[str, str]:
    """The package's filters: name to title."""
    try:
        return {name: spec.title for name, spec in available_filters().items()}
    except CapaAnalyzeError:
        return {}


def _plain(name: str) -> str:
    """``bonded_region`` as ``Bonded region``."""
    return name.replace("_", " ").replace(".", " ").capitalize()


def _value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:g}"
    return SETTING_VALUES.get(str(value), str(value))


@dataclass
class Changes:
    """Changes to the open run's decisions that are not saved yet.

    Attributes:
        roi: A region drawn or edited by hand, or None.
        detected_roi: Forget the saved hand-drawn region; the run's region is
            detected again.
        window: An exposure window set by hand ``(start_s, end_s)``, run
            seconds, or None.
        detected_window: Forget the window set by hand; the window is detected
            again.
        settings: Recipe settings for this run, as dotted paths.
    """

    roi: EllipseRoi | None = None
    detected_roi: bool = False
    window: tuple[float, float] | None = None
    detected_window: bool = False
    settings: dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return bool(
            self.roi is not None
            or self.detected_roi
            or self.window is not None
            or self.detected_window
            or self.settings
        )

    def describe(self) -> list[str]:
        """One short phrase per change, for the list of changes not applied."""
        out = []
        if self.roi is not None:
            out.append("region drawn by hand")
        if self.detected_roi:
            out.append("back to the detected region")
        if self.window is not None:
            out.append(f"exposure window {self.window[0]:.2f} to {self.window[1]:.2f} s")
        if self.detected_window:
            out.append("back to the detected exposure window")
        for path, value in self.settings.items():
            out.append(_describe_setting(path, value))
        return out


def _describe_setting(path: str, value: Any) -> str:
    """One short phrase for a setting change, in the words the tabs use."""
    if path == "ir.filter.name":
        return f"filter: {_filter_titles().get(str(value), _plain(str(value)))}"
    if path == "ir.filter.judge_at_s":
        return f"region judged at {value:g} s"
    if path.startswith("ir.filter.changes."):
        step, _, setting = path.removeprefix("ir.filter.changes.").partition(".")
        kind = STEPS.get(step)
        step_label = kind.label if kind is not None else _plain(step)
        if setting == "enabled":
            return f"filter: {step_label} {'on' if value else 'off'}"
        label, unit = setting.replace("_", " "), ""
        if kind is not None:
            for f in fields(kind.settings):
                if f.name == setting and f.metadata:
                    label, unit = str(f.metadata["label"]).lower(), str(f.metadata["unit"])
        what = step_label if label == step_label.lower() else f"{step_label}, {label}"
        return f"filter: {what} {_value(value)}" + (f" {unit}" if unit else "")
    return f"{SETTING_LABELS.get(path, path)} {_value(value)}"


class AcceptOnFinish:
    """Accepts the new revision when the job finishes, then tells the observer.

    The result passed on carries ``accepted`` and, when another revision was
    accepted meanwhile, ``conflict`` and ``current``; ``run_id`` when one was given.
    """

    def __init__(
        self,
        store: RevisionStore,
        expected: str | None,
        observer: JobObserver,
        run_id: str | None = None,
    ) -> None:
        self.store = store
        self.expected = expected
        self.observer = observer
        self.run_id = run_id

    def job_progress(self, done: int, total: int, message: str) -> None:
        self.observer.job_progress(done, total, message)

    def job_finished(self, result: dict[str, Any]) -> None:
        if self.run_id is not None:
            result = {**result, "run_id": self.run_id}
        try:
            self.store.accept(result["rev_id"], self.expected)
            result = {**result, "accepted": True}
        except ConflictError as exc:
            result = {
                **result,
                "accepted": False,
                "conflict": str(exc),
                "current": self.store.current(),
            }
        self.observer.job_finished(result)

    def job_failed(self, message: str, detail: str) -> None:
        self.observer.job_failed(message, detail)

    def job_cancelled(self) -> None:
        self.observer.job_cancelled()


class Session:
    """The open project and run, and the changes not applied yet."""

    def __init__(self, settings: Settings | None = None, runner: JobRunner | None = None) -> None:
        self.settings = settings or Settings()
        self.runner = runner or JobRunner()
        self.project: Project | None = None
        self.run: Run | None = None
        self.health: RunHealth | None = None
        self.recipe = Recipe()
        self.changes = Changes()
        self.saved: RunOverrides | None = None
        self._ir: FrameSource | None = None
        self._override_token: str | None = None

    # Opening

    def open_bundle(self, path: str | Path) -> Run:
        """Open a run bundle. Reads the manifest and the health report only."""
        run = Run.open(path)
        self.close_run()
        self.run = run
        self.health = run.health()
        self.recipe = Recipe()
        self.changes = Changes()
        self._load_override()
        self.settings.remember(run.path.parent)
        return run

    def open_project(self, path: str | Path) -> Project:
        """Open a project folder; the open run's saved decisions are loaded from it."""
        self.project = Project.open(path)
        self.settings.remember_project(self.project.root)
        self._load_override()
        return self.project

    def create_project(self, path: str | Path, name: str | None = None) -> Project:
        """Create a project folder and use it."""
        self.project = Project.create(path, name)
        self.settings.remember_project(self.project.root)
        self._load_override()
        return self.project

    def recent_project_for_run(self) -> Path | None:
        """The most recent project that already holds the open run, or None."""
        if self.run is None:
            return None
        for folder in self.settings.recent_projects():
            try:
                if self.run.run_id in Project.open(folder).config.runs:
                    return folder
            except CapaAnalyzeError:
                continue
        return None

    def _load_override(self) -> None:
        self._override_token = None
        self.saved = None
        if self.project is None or self.run is None:
            return
        overrides, token = self.project.overrides.load(self.run.run_id)
        self._override_token = token
        self.saved = overrides

    def _require_run(self) -> Run:
        if self.run is None:
            raise CapaAnalyzeError("No run is open.")
        return self.run

    def _require_project(self) -> Project:
        if self.project is None:
            raise ProjectError(
                "Results are kept in a project folder, never in the bundle. Create or open a "
                "project first."
            )
        return self.project

    # IR

    @property
    def cache_dir(self) -> Path:
        """Where frame indexes are cached: the project's cache, or the user's."""
        if self.project is not None:
            return self.project.cache_dir
        return self.settings.cache_dir / "ir-index"

    def open_ir(
        self,
        progress: Callable[[int, int], None] | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> FrameSource:
        """The IR frames of the open run (opened once, then kept)."""
        if self._ir is None:
            self._ir = open_ir(
                self._require_run(), self.recipe.ir.camera, self.cache_dir, progress, cancelled
            )
        return self._ir

    def open_video(self, camera: str | None = None) -> tuple[VideoReader, FrameClock]:
        """The visible video of the open run and its clock.

        Args:
            camera: The camera's name; by default the first visible camera.

        Raises:
            CapaAnalyzeError: No run, no visible camera, or its file is missing or
                unreadable.
            MissingCapabilityError: PyAV is not installed.
        """
        run = self._require_run()
        cams = [
            c for c in run.cameras if c.kind == "visible" and (camera is None or c.name == camera)
        ]
        if not cams:
            raise CapaAnalyzeError("This run has no visible camera.")
        cam = cams[0]
        if not cam.container_exists or cam.container is None:
            raise BundleFileMissingError(f"The video of {cam.name} is not in this copy of the run.")
        return VideoReader(cam.container), cam.clock()

    @property
    def ir(self) -> FrameSource | None:
        """The IR frames if they have been opened."""
        return self._ir

    # Changes not applied yet

    @property
    def saved_roi(self) -> EllipseRoi | None:
        """The hand-drawn region saved for the open run, or None."""
        roi = None if self.saved is None else self.saved.ir.roi
        return None if roi is None else roi.shape

    @property
    def roi(self) -> EllipseRoi | None:
        """The region the next processing uses, or None when it detects one."""
        if self.changes.roi is not None:
            return self.changes.roi
        return None if self.changes.detected_roi else self.saved_roi

    @property
    def roi_source(self) -> str:
        """``edited`` (not applied), ``detect`` (back to detected, not applied),
        ``saved`` (drawn by hand) or ``none`` (detected when processed)."""
        if self.changes.roi is not None:
            return "edited"
        if self.changes.detected_roi:
            return "detect"
        return "saved" if self.saved_roi is not None else "none"

    def set_roi(self, roi: EllipseRoi) -> None:
        """Draw or edit the region by hand (not saved until :meth:`apply`)."""
        self.changes.detected_roi = False
        self.changes.roi = None if roi == self.saved_roi else roi

    def use_detected_roi(self) -> None:
        """Go back to the detected region (forgets a saved one on :meth:`apply`)."""
        self.changes.roi = None
        self.changes.detected_roi = self.saved_roi is not None

    def restore_roi(self, roi: EllipseRoi | None, detected: bool) -> None:
        """Put the region's change back as it was (for undo)."""
        self.changes.roi = roi
        self.changes.detected_roi = detected

    @property
    def saved_window(self) -> tuple[float, float] | None:
        """The exposure window saved as set by hand, run seconds, or None."""
        manual = None if self.saved is None else self.saved.exposure.manual
        return None if manual is None else (manual.start_s, manual.end_s)

    def set_window(self, window: tuple[float, float] | None) -> None:
        """Set the exposure window by hand, run seconds; None drops the change."""
        self.changes.detected_window = False
        self.changes.window = None if window == self.saved_window else window

    def use_detected_window(self) -> None:
        """Go back to the detected exposure window (forgets a saved one on :meth:`apply`)."""
        self.changes.window = None
        self.changes.detected_window = self.saved_window is not None

    def set_setting(self, path: str, value: Any | None) -> None:
        """Change one recipe setting for this run; None drops the change."""
        if value is None:
            self.changes.settings.pop(path, None)
        else:
            self.changes.settings[path] = value

    def discard(self) -> None:
        """Drop every change not applied."""
        self.changes = Changes()

    # Additions after the run

    def add_to_bundle(
        self,
        *,
        reason: str,
        files: Sequence[NewFile] = (),
        adopt: Sequence[str] = (),
        measurements: Sequence[Measurement] = (),
        observations: Sequence[Observation] = (),
    ) -> AddendumRecord:
        """Add files, measurements and observations to the open run's bundle.

        The run is read again afterwards so its health includes the addition.
        """
        run = self._require_run()
        record = services.add_to_bundle(
            run,
            reason=reason,
            files=files,
            adopt=adopt,
            measurements=measurements,
            observations=observations,
        )
        self.run = Run.open(run.path)
        self.health = self.run.health()
        return record

    # Results

    def store(self) -> RevisionStore:
        """The revision store of the open run."""
        return self._require_project().revisions(self._require_run().run_id)

    def current_revision(self) -> Revision | None:
        """The accepted revision of the open run, or None."""
        if self.project is None or self.run is None:
            return None
        store = self.store()
        rev = store.current()
        return store.load(rev) if rev else None

    def apply(
        self, observer: JobObserver, *, reason: str | None = None, block: int = 64
    ) -> JobHandle:
        """Save the changes not applied yet, then process the run once.

        With no changes this processes the run with its saved decisions (the
        detected window and region unless some were set by hand). The job
        computes everything the recipe asks for: mass and mass loss rate, and
        the IR region and temperature. The new revision is accepted when the
        job finishes, unless someone accepted another one meanwhile; the
        observer's result says which.

        Args:
            observer: Receives progress and the result.
            reason: One line of reason kept with the decisions; optional.
            block: Frames per block of the IR pass.

        Raises:
            CapaAnalyzeError: No run or project, a bundle that cannot be
                processed, an invalid setting, or a missing extra.
            ConflictError: The run's override file changed since it was read.
        """
        self.save_changes(reason=reason)
        return self._submit(observer, block=block)

    def save_changes(self, *, reason: str | None = None) -> None:
        """Save the changes not applied yet and make the run ready to process.

        Checks that the run can be processed with its recipe, saves the changes
        in the run's override file, clears them and adds the run to the project.
        :meth:`apply` then processes it; a caller with its own queue submits it
        there instead.

        Raises:
            CapaAnalyzeError: As for :meth:`apply`.
            ConflictError: The run's override file changed since it was read.
        """
        run = self._require_run()
        project = self._require_project()
        if self.health is not None and not self.health.can_process:
            raise BundleError(self.health.qa[0].message)
        c = self.changes
        if c.window is not None and c.window[1] <= c.window[0]:
            raise CapaAnalyzeError("The exposure window must end after it starts.")
        if c:
            text = " ".join((reason or "").split()) or None
            now = datetime.now(UTC).replace(microsecond=0)
            overrides, _ = project.overrides.load(run.run_id)
            base = overrides or RunOverrides(run_id=run.run_id)
            update: dict[str, Any] = {}
            if c.roi is not None:
                update["ir"] = IrOverrides(
                    roi=RoiDecision(author=user_name(), date=now, reason=text, shape=c.roi)
                )
            elif c.detected_roi:
                update["ir"] = IrOverrides()
            if c.window is not None:
                start, end = c.window
                update["exposure"] = ExposureOverrides(
                    manual=WindowDecision(
                        author=user_name(), date=now, reason=text, start_s=start, end_s=end
                    )
                )
            elif c.detected_window:
                update["exposure"] = ExposureOverrides()
            if c.settings:
                decided = dict(base.settings)
                for path, value in c.settings.items():
                    decided[path] = SettingDecision(
                        value=value, author=user_name(), date=now, reason=text
                    )
                update["settings"] = decided
            candidate = base.model_copy(update=update)
            resolve(project.recipe_data(), candidate.recipe_settings())
            self._override_token = project.overrides.save(candidate, self._override_token)
            self.saved = candidate
        recipe, _ = processing.run_recipe(project, run.run_id)
        processing.require_capabilities(recipe)
        self.changes = Changes()
        project.add(run)

    def process(
        self,
        observer: JobObserver,
        *,
        reason: str | None = None,
        window: tuple[float, float] | None = None,
        clear_window: bool = False,
        settings: dict[str, Any] | None = None,
    ) -> JobHandle:
        """Add these changes to the ones not applied yet, then :meth:`apply` them all.

        Args:
            observer: Receives progress and the result.
            reason: One line of reason for the decisions; optional.
            window: An exposure window set by hand (run seconds), or None.
            clear_window: Forget a window set by hand and go back to the sources.
            settings: Recipe settings changed for this run, as dotted paths.

        Raises:
            CapaAnalyzeError: As for :meth:`apply`.
            ConflictError: The run's override file changed since it was read.
        """
        if window is not None:
            self.set_window(window)
        elif clear_window:
            self.use_detected_window()
        for path, value in (settings or {}).items():
            self.set_setting(path, value)
        return self.apply(observer, reason=reason)

    def _submit(self, observer: JobObserver, *, block: int = 64) -> JobHandle:
        run = self._require_run()
        project = self._require_project()
        store = self.store()
        spec = processing.job_spec(run, project, self.specimen_database_path(), block=block)
        return self.runner.submit(
            spec, AcceptOnFinish(store, store.current(), observer, run.run_id)
        )

    def pack_ir(self, observer: JobObserver, camera: str = "ir_cam0") -> JobHandle:
        """Pack the open run's IR file beside the original, as a job (never ``--replace``).

        Raises:
            CapaAnalyzeError: No run is open, or its IR file is already packed or missing.
        """
        run = self._require_run()
        info = storage.ir_info(run.path, camera)
        if info["packed"] is not None:
            raise CapaAnalyzeError(f"The IR file of {run.run_id} is already packed.")
        if not info["original_present"]:
            raise CapaAnalyzeError(
                f"The IR file of {run.run_id} is missing; there is nothing to pack."
            )
        cache = self.project.cache_dir if self.project is not None else None
        params = {
            "bundle": str(run.path),
            "camera": camera,
            "cache_dir": None if cache is None else str(cache),
        }
        return self.runner.submit(
            JobSpec("pack_ir", params, f"Packing the IR file of {run.run_id}"), observer
        )

    def overrides(self) -> RunOverrides | None:
        """The open run's saved decisions, or None."""
        if self.project is None or self.run is None:
            return None
        return self.project.overrides.load(self.run.run_id)[0]

    def resolved_recipe(self) -> Recipe:
        """The recipe the next processing of the open run would use."""
        run = self._require_run()
        recipe, _ = processing.run_recipe(self.project, run.run_id)
        return recipe

    def expected_window(self) -> tuple[float, float, str] | None:
        """The exposure window the next processing would use, before the changes not
        applied: ``(start_s, end_s, source)`` in run seconds, or None when no source
        gives one. Cheap: it reads the contact switch and the wall temperature only."""
        run = self._require_run()
        try:
            facts = exposure_stage(run, self.resolved_recipe()).facts
        except (CapaAnalyzeError, KeyError, ValueError):
            return None
        return float(facts["start_s"]), float(facts["end_s"]), str(facts["source"])

    # Specimens

    def specimen_database_path(self) -> Path | None:
        """The specimen database used: the project's, else the user's default."""
        return processing.specimen_database_path(self.project, self.settings)

    def specimen_database(self) -> SpecimenDatabase | None:
        """The specimen database, opened, or None when none is set."""
        path = self.specimen_database_path()
        return None if path is None else SpecimenDatabase.open(path)

    def accept(self, rev_id: str, expected_current: str | None, run_id: str | None = None) -> None:
        """Accept a revision of the open run, or of ``run_id`` (after resolving a conflict)."""
        store = self.store() if run_id is None else self._require_project().revisions(run_id)
        store.accept(rev_id, expected_current)

    def current_result(self) -> Result | None:
        """The accepted revision of the open run as a :class:`Result`, or None."""
        revision = self.current_revision()
        return None if revision is None else Result(revision, self.run)

    def export_as(
        self,
        folder: Path | None = None,
        data: Sequence[str] = DEFAULT_DATA["run"],
        formats: Sequence[str] = DEFAULT_FORMATS,
        also: Sequence[str] = (),
    ) -> list[Path]:
        """Write exports of the accepted revision (by default the results as Excel and CSV).

        Args:
            folder: Destination; by default ``exports/<run_id>`` in the project.
            data: ``results``, ``balance``, ``ir_frames``.
            formats: ``excel``, ``csv``, ``parquet``.
            also: ``plots``, ``report``, ``ir_maps``, ``video``.

        Raises:
            CapaAnalyzeError: There is no accepted revision, or an export failed.
        """
        run = self._require_run()
        revision = self.current_revision()
        if revision is None:
            raise CapaAnalyzeError("There is no result to export yet. Process the run first.")
        target = folder or self._require_project().exports_dir / run.run_id
        return export_run(run, revision, target, data, formats, also)

    # Closing

    def close_run(self) -> None:
        """Close the run and its IR file."""
        if self._ir is not None:
            self._ir.close()
            self._ir = None
        self.run = None
        self.health = None

    def close(self) -> None:
        """Close everything."""
        self.close_run()
        self.project = None
