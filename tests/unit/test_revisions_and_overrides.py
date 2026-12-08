from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest

from capa_analyze.app.settings import Settings
from capa_analyze.core.errors import BundleError, ConflictError, ProjectError
from capa_analyze.core.geometry import EllipseRoi
from capa_analyze.core.identity import RunIdentity
from capa_analyze.pipeline.recipe import Recipe
from capa_analyze.pipeline.revision import RevisionStore, new_revision_id
from capa_analyze.project import Project, RoiDecision, RunOverrides
from capa_analyze.project.overrides import IrOverrides

ROI = EllipseRoi(cx=160.5, cy=119.0, a=60.0, b=48.0, theta_rad=0.25)
RUN = RunIdentity("2026-01-05_120000_SYN_RO-01", "ab" * 32)


class TestRecipe:
    def test_toml_round_trip(self) -> None:
        recipe = Recipe().with_roi(ROI)
        text = recipe.to_toml()
        assert text.startswith("schema = 6\n")
        assert "[ir.roi]" in text
        assert Recipe.from_toml(text) == recipe
        assert Recipe.from_toml(text).digest() == recipe.digest()
        assert Recipe().digest() != recipe.digest()
        assert "roi" not in Recipe().to_toml()

    def test_unknown_fields_are_refused(self) -> None:
        with pytest.raises(ValueError, match="mass"):
            Recipe.from_toml("schema = 1\n[mass]\nsegments = 70\n")


def _publish(store: RevisionStore, rows: int = 3) -> str:
    staged = store.stage()
    staged.write_text("recipe.resolved.toml", Recipe().with_roi(ROI).to_toml())
    table = pl.DataFrame({"frame": list(range(rows)), "mean_counts": [1.0] * rows})
    staged.write_table("product_frames.parquet", table, ["frame", "mean_counts"])
    return staged.publish(RUN, "test", {"summary": {"frames": rows}}).rev_id


class TestRevisions:
    def test_publish_and_accept(self, tmp_path: Path) -> None:
        store = RevisionStore(tmp_path / "analysis" / RUN.run_id)
        assert store.current() is None
        rev = _publish(store)
        assert store.ids() == [rev]
        assert store.staging_leftovers() == []
        loaded = store.load(rev)
        assert loaded.run == RUN
        assert loaded.manifest["files"]["product_frames.parquet"]["rows"] == 3
        assert loaded.table("product_frames.parquet").height == 3
        store.accept(rev, expected_current=None)
        assert store.current() == rev

    def test_a_file_held_by_windows_for_a_moment_is_tried_again(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from capa_analyze.pipeline import revision

        store = RevisionStore(tmp_path)
        rev = _publish(store)
        monkeypatch.setattr(revision, "LOCKED_WHILE_REPLACED", True)
        monkeypatch.setattr(revision, "_LOCK_WAIT_S", 0.0)
        real_replace, real_read = os.replace, Path.read_text
        refusals = {"replace": 2, "read": 2}

        def replace(src: str, dst: Path) -> None:
            if refusals["replace"]:
                refusals["replace"] -= 1
                raise PermissionError(13, "Access is denied")
            real_replace(src, dst)

        def read_text(path: Path, *args: object, **kwargs: object) -> str:
            if path.name == "current" and refusals["read"]:
                refusals["read"] -= 1
                raise PermissionError(13, "Access is denied")
            return real_read(path, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(os, "replace", replace)
        monkeypatch.setattr(Path, "read_text", read_text)
        store.accept(rev, expected_current=None)
        assert store.current() == rev
        assert refusals == {"replace": 0, "read": 0}
        # Elsewhere a refusal is real, and is raised at once.
        monkeypatch.setattr(revision, "LOCKED_WHILE_REPLACED", False)
        refusals["read"] = 1
        with pytest.raises(PermissionError):
            store.current()

    def test_accept_detects_someone_else(self, tmp_path: Path) -> None:
        store = RevisionStore(tmp_path)
        first, second = _publish(store), _publish(store)
        store.accept(first, None)
        with pytest.raises(ConflictError, match=first):
            store.accept(second, expected_current=None)
        assert store.current() == first
        store.accept(second, expected_current=first)
        assert store.current() == second

    def test_failure_before_publish_leaves_nothing(self, tmp_path: Path) -> None:
        store = RevisionStore(tmp_path)
        kept = _publish(store)
        store.accept(kept, None)
        staged = store.stage()
        staged.write_text("recipe.resolved.toml", "half written")
        # The job dies here: nothing was renamed into place.
        assert store.ids() == [kept]
        assert store.current() == kept
        assert store.staging_leftovers() == [staged.rev_id]
        staged.discard()
        assert store.staging_leftovers() == []

    def test_validation_refuses_a_changed_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = RevisionStore(tmp_path)
        staged = store.stage()
        target = staged.write_text("recipe.resolved.toml", "schema = 1\n")
        import capa_analyze.pipeline.revision as revision

        real_validate = revision.validate

        def tamper_then_validate(folder: Path) -> dict[str, object]:
            target.write_text("schema = 2\n")
            return real_validate(folder)

        monkeypatch.setattr(revision, "validate", tamper_then_validate)
        with pytest.raises(ProjectError, match="does not match its hash"):
            staged.publish(RUN, "test", {})
        assert store.ids() == []

    def test_revision_ids_sort_by_time(self) -> None:
        a = new_revision_id(datetime(2026, 11, 20, 14, 12, 5, tzinfo=UTC))
        b = new_revision_id(datetime(2026, 11, 20, 14, 12, 6, tzinfo=UTC))
        assert a.startswith("2026-11-20T141205_") and len(a) == 24
        assert a < b


class TestOverrides:
    def _overrides(self, reason: str | None = "aperture edge") -> RunOverrides:
        decision = RoiDecision(
            author="tester", date=datetime(2026, 11, 19, 18, tzinfo=UTC), reason=reason, shape=ROI
        )
        return RunOverrides(run_id=RUN.run_id, ir=IrOverrides(roi=decision))

    def test_save_load_and_conflict(self, tmp_path: Path) -> None:
        project = Project.create(tmp_path / "proj")
        store = project.overrides
        assert store.load(RUN.run_id) == (None, None)
        token = store.save(self._overrides(), None)
        loaded, read_token = store.load(RUN.run_id)
        assert loaded == self._overrides()
        assert read_token == token
        text = store.path(RUN.run_id).read_text()
        assert 'reason = "aperture edge"' in text and "[ir.roi.shape]" in text
        # Someone else saves in the meantime.
        store.save(self._overrides("their reason"), token)
        with pytest.raises(ConflictError, match="changed by someone else"):
            store.save(self._overrides("mine"), token)

    def test_reason_is_optional_and_ids_are_checked(self, tmp_path: Path) -> None:
        store = Project.create(tmp_path / "noreason").overrides
        store.save(self._overrides(reason=None), None)
        loaded, _ = store.load(RUN.run_id)
        assert loaded is not None and loaded.ir.roi is not None
        assert loaded.ir.roi.reason is None
        assert "reason" not in store.path(RUN.run_id).read_text(encoding="utf-8")
        store = Project.create(tmp_path / "proj").overrides
        with pytest.raises(ProjectError):
            store.path("../escape")


class TestProject:
    def test_create_open_and_remember(self, tmp_path: Path) -> None:
        project = Project.create(tmp_path / "my project")
        assert sorted(p.name for p in project.root.iterdir()) == [
            "analysis",
            "cache",
            "capa-project.toml",
            "exports",
            "groups",
            "overrides",
            "recipes",
        ]
        project.remember_run(RUN, tmp_path / "bundles" / RUN.run_id)
        again = Project.open(tmp_path / "my project")
        location = again.location(RUN.run_id)
        assert location is not None and location.seal_digest == RUN.seal_digest
        assert again.name == "my project"

    def test_refusals(self, tmp_path: Path, bundle: Path) -> None:
        with pytest.raises(BundleError, match="inside the run bundle"):
            Project.create(bundle / "analysis")
        (tmp_path / "busy").mkdir()
        (tmp_path / "busy" / "file.txt").write_text("x")
        with pytest.raises(ProjectError, match="not empty"):
            Project.create(tmp_path / "busy")
        with pytest.raises(ProjectError, match="not a capa-analyze project"):
            Project.open(tmp_path / "busy")
        Project.create(tmp_path / "p")
        with pytest.raises(ProjectError, match="already a project"):
            Project.create(tmp_path / "p")
        with pytest.raises(ProjectError, match="inside the project"):
            Project.create(tmp_path / "p" / "capa-analysis")
        with pytest.raises(ProjectError, match="inside the project"):
            Project.create(tmp_path / "p" / "exports" / "deeper")
        assert not (tmp_path / "p" / "capa-analysis").exists()


class TestRecentProjects:
    def test_remembered_newest_first_and_only_while_they_exist(self, tmp_path: Path) -> None:
        settings = Settings(data_dir=tmp_path / "data", cache_dir=tmp_path / "cache")
        assert settings.recent_projects() == []
        first = Project.create(tmp_path / "first").root
        second = Project.create(tmp_path / "second").root
        settings.remember_project(first)
        settings.remember_project(second)
        settings.remember_project(first)
        assert settings.recent_projects() == [first, second]
        assert settings.recent() == []  # bundle folders are a separate list
        for sub in sorted(second.rglob("*"), reverse=True):
            sub.rmdir() if sub.is_dir() else sub.unlink()
        second.rmdir()
        assert settings.recent_projects() == [first]


def test_changes_are_described_in_the_words_of_the_tabs() -> None:
    from capa_analyze.app.session import _describe_setting

    assert _describe_setting("ir.filter.name", "bonded_region") == "filter: Bonded region"
    assert (
        _describe_setting("ir.filter.changes.heater_off_loss.loss_w_m2", 300.0)
        == "filter: Heater-off loss, heat lost 300 W/m²"
    )
    assert _describe_setting("ir.filter.changes.margin.enabled", False) == "filter: Margin off"
    assert "_" not in _describe_setting("mass.smooth.grid", "evaluate_spline")
