"""A filter: built-in steps in order, with their numbers, run over a scene.

A filter is plain data (read from a filter file by the pipeline)::

    name = "bonded_region"
    title = "Bonded region"
    description = "..."
    judge_at = "heater_off"          # or a number of seconds of exposure

    [[step]]
    kind = "edge_trim"
    edge_mm = 2.0

    [[step]]
    kind = "sudden_fall"
    fall_k = 5.0
    ...

Each step has an ``id`` (its kind unless given; unique in the filter), may be
switched off with ``enabled = false``, and takes the settings of its kind
(:data:`capa_analyze.methods.filters.steps.STEPS`); a setting not given takes
its default. A run's own changes are ``{step id: {setting: value}}`` over the
filter (:meth:`FilterSpec.with_changes`). A filter with no steps keeps the
whole region.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.methods.filters.steps import STEPS, Mask, Outcome, Scene, State


@dataclass(frozen=True)
class StepSpec:
    """One step of a filter.

    Attributes:
        id: Its name in the filter (and in a run's changes).
        kind: The built-in step.
        settings: Its settings (the kind's settings dataclass).
        enabled: False to skip it.
    """

    id: str
    kind: str
    settings: Any
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Plain data, as written to a filter file."""
        out: dict[str, Any] = {"kind": self.kind}
        if self.id != self.kind:
            out["id"] = self.id
        if not self.enabled:
            out["enabled"] = False
        out.update(dataclasses.asdict(self.settings))
        return out


@dataclass(frozen=True)
class FilterSpec:
    """A filter.

    Attributes:
        name: Its name (the file's stem).
        title: Its name on screen.
        description: What it is for.
        judge_at: ``"heater_off"``, or the exposure second the region is judged at.
        steps: The steps, in order.
    """

    name: str
    title: str
    description: str = ""
    judge_at: str | float = "heater_off"
    steps: tuple[StepSpec, ...] = ()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], name: str | None = None) -> FilterSpec:
        """A filter from plain data.

        Raises:
            CapaAnalyzeError: An unknown step or setting, a repeated id, or a bad value.
        """
        known = {"name", "title", "description", "judge_at", "step"}
        unknown = set(data) - known
        if unknown:
            raise CapaAnalyzeError(f"Unknown filter keys: {', '.join(sorted(unknown))}.")
        fname = str(data.get("name") or name or "")
        if not fname:
            raise CapaAnalyzeError("A filter needs a name.")
        judge_at = data.get("judge_at", "heater_off")
        if judge_at != "heater_off" and not isinstance(judge_at, int | float):
            raise CapaAnalyzeError(
                f"judge_at is 'heater_off' or a number of seconds, not {judge_at!r}."
            )
        steps: list[StepSpec] = []
        for raw in data.get("step", []):
            steps.append(_step(dict(raw)))
        ids = [s.id for s in steps]
        repeated = {i for i in ids if ids.count(i) > 1}
        if repeated:
            raise CapaAnalyzeError(
                f"Step ids repeat in filter {fname}: {', '.join(sorted(repeated))}. Give each "
                "step of the same kind its own id."
            )
        return cls(
            fname,
            str(data.get("title") or fname),
            str(data.get("description", "")),
            judge_at if judge_at == "heater_off" else float(judge_at),
            tuple(steps),
        )

    def to_dict(self) -> dict[str, Any]:
        """Plain data, as written to a filter file."""
        return {
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "judge_at": self.judge_at,
            "step": [s.to_dict() for s in self.steps],
        }

    def digest(self) -> str:
        """SHA-256 of the filter's canonical JSON."""
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()

    def step(self, step_id: str) -> StepSpec:
        """The step with an id.

        Raises:
            CapaAnalyzeError: No such step.
        """
        for s in self.steps:
            if s.id == step_id:
                return s
        raise CapaAnalyzeError(f"Filter {self.name} has no step {step_id!r}.")

    def with_changes(
        self, changes: Mapping[str, Mapping[str, Any]], judge_at: float | None = None
    ) -> FilterSpec:
        """A copy with a run's changes: ``{step id: {setting or "enabled": value}}``.

        Raises:
            CapaAnalyzeError: An unknown step or setting, or a bad value.
        """
        steps = []
        for s in self.steps:
            change = dict(changes.get(s.id, {}))
            if not change:
                steps.append(s)
                continue
            enabled = bool(change.pop("enabled", s.enabled))
            settings = _settings(s.kind, {**dataclasses.asdict(s.settings), **change})
            steps.append(StepSpec(s.id, s.kind, settings, enabled))
        unknown = set(changes) - {s.id for s in self.steps}
        if unknown:
            raise CapaAnalyzeError(f"Filter {self.name} has no step {', '.join(sorted(unknown))}.")
        return dataclasses.replace(
            self,
            steps=tuple(steps),
            judge_at=self.judge_at if judge_at is None else float(judge_at),
        )


def _step(raw: dict[str, Any]) -> StepSpec:
    kind = raw.pop("kind", None)
    if kind not in STEPS:
        known = ", ".join(sorted(STEPS))
        raise CapaAnalyzeError(f"Unknown filter step {kind!r}. Known steps: {known}.")
    step_id = str(raw.pop("id", kind))
    enabled = bool(raw.pop("enabled", True))
    return StepSpec(step_id, kind, _settings(kind, raw), enabled)


def _settings(kind: str, values: Mapping[str, Any]) -> Any:
    cls = STEPS[kind].settings
    names = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(values) - set(names)
    if unknown:
        raise CapaAnalyzeError(
            f"The {kind} step has no setting {', '.join(sorted(unknown))}. Its settings: "
            f"{', '.join(names)}."
        )
    out: dict[str, Any] = {}
    for key, value in values.items():
        f = names[key]
        meta = f.metadata
        if "choices" in meta:
            if value not in meta["choices"]:
                raise CapaAnalyzeError(
                    f"{kind}.{key} is one of {', '.join(meta['choices'])}, not {value!r}."
                )
            out[key] = value
            continue
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise CapaAnalyzeError(f"{kind}.{key} is a number, not {value!r}.")
        if not np.isfinite(value) or value < 0:
            raise CapaAnalyzeError(f"{kind}.{key} cannot be {value!r}.")
        out[key] = int(value) if isinstance(f.default, int) else float(value)
    return cls(**out)


@dataclass(frozen=True)
class StepRun:
    """One step as it ran.

    Attributes:
        spec: The step.
        outcome: What it did (None when switched off).
        kept: Pixels still in the region after it.
    """

    spec: StepSpec
    outcome: Outcome | None
    kept: Mask


@dataclass(frozen=True)
class FilterResult:
    """What a filter left.

    Attributes:
        region: The pixels of the filtered region.
        interior: The region's interior (after the edge trim).
        steps: Each step as it ran, in order.
    """

    region: Mask
    interior: Mask
    steps: tuple[StepRun, ...]

    def removed_share(self, scene_region: Mask) -> dict[str, float]:
        """Share of the unfiltered region each step removed, by step id."""
        total = max(int(scene_region.sum()), 1)
        return {
            r.spec.id: float(r.outcome.removed.sum()) / total
            for r in self.steps
            if r.outcome is not None
        }


def _state_key(state: State) -> tuple[bytes, bytes, bytes, bool]:
    return (
        hashlib.sha256(np.packbits(state.kept)).digest(),
        hashlib.sha256(np.packbits(state.interior)).digest(),
        hashlib.sha256(np.packbits(state.removed_by_tests)).digest(),
        state.heater_off_read,
    )


def run_filter(scene: Scene, spec: FilterSpec, cache: dict[Any, Any] | None = None) -> FilterResult:
    """Run a filter's steps in order over a scene.

    Args:
        scene: The region's pixel temperatures and geometry.
        spec: The filter.
        cache: A dict kept between runs over the same scene (the IR workspace's
            preview): a step whose settings and input are unchanged is not run
            again.
    """
    region = np.asarray(scene.region, dtype=np.bool_)
    state = State(region.copy(), region.copy(), np.zeros_like(region))
    runs = []
    for step in spec.steps:
        if not step.enabled:
            runs.append(StepRun(step, None, state.kept.copy()))
            continue
        kind = STEPS[step.kind]
        key = (step.kind, step.settings, scene.judge_at_s, _state_key(state))
        if cache is not None and key in cache:
            outcome, after = cache[key]
            state.interior, state.heater_off_read = after
        else:
            outcome = kind.run(scene, state, step.settings)
            if cache is not None:
                cache[key] = (outcome, (state.interior.copy(), state.heater_off_read))
        removed = outcome.removed & state.kept
        state.kept &= ~removed
        if kind.test:
            state.removed_by_tests |= outcome.removed
        runs.append(StepRun(step, dataclasses.replace(outcome, removed=removed), state.kept.copy()))
    return FilterResult(state.kept.copy(), state.interior.copy(), tuple(runs))


__all__ = ["FilterResult", "FilterSpec", "StepRun", "StepSpec", "run_filter"]
