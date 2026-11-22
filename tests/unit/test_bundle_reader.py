from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from capa_analyze.bundle import Run, discover
from capa_analyze.bundle.layout import resolve
from capa_analyze.bundle.sqlite import connect_immutable
from capa_analyze.core.errors import BundleError, BundleSchemaError
from capa_analyze.core.quality import QaCode, Severity
from capa_analyze.testing import CONTACT_S, WINDOWS_S, make_bundle
from capa_analyze.testing.snapshot import differences, snapshot
from tests.conftest import BundleFactory


def _codes(run: Run) -> dict[str, Severity]:
    return {str(q.code): q.severity for q in run.health().qa}


class TestOpen:
    def test_identity_clock_and_manifest(self, bundle: Path) -> None:
        run = Run.open(bundle)
        assert run.run_id == bundle.name
        seal = hashlib.sha256((bundle / "manifest.sha256").read_bytes()).hexdigest()
        assert run.identity.seal_digest == seal
        assert run.clock.started_utc == run.manifest.started_utc
        assert run.duration_ns == 60 * 10**9
        assert run.manifest.model_extra == {"a_field_from_a_newer_capa": {"kept": True}}

    def test_a_moved_copy_is_the_same_run(self, bundle: Path, tmp_path: Path) -> None:
        copy = tmp_path / "elsewhere" / "renamed"
        copy.parent.mkdir()
        bundle.rename(copy)
        assert Run.open(copy).identity.seal_digest is not None

    def test_not_a_bundle(self, tmp_path: Path) -> None:
        with pytest.raises(BundleError, match=r"no manifest\.json"):
            Run.open(tmp_path)

    @pytest.mark.parametrize(
        ("version", "message"),
        [(3, "schema version 3.*Install a newer"), (1, "schema version 1.*capa-tools")],
    )
    def test_other_schema_versions_are_refused(
        self, bundle: Path, version: int, message: str
    ) -> None:
        raw = json.loads((bundle / "manifest.json").read_text())
        raw["bundle_schema_version"] = version
        (bundle / "manifest.json").write_text(json.dumps(raw))
        with pytest.raises(BundleSchemaError, match=message):
            Run.open(bundle)

    def test_missing_version_and_bad_fields(self, bundle: Path) -> None:
        raw = json.loads((bundle / "manifest.json").read_text())
        del raw["bundle_schema_version"]
        (bundle / "manifest.json").write_text(json.dumps(raw))
        with pytest.raises(BundleSchemaError, match="no bundle_schema_version"):
            Run.open(bundle)
        raw["bundle_schema_version"] = 2
        del raw["run_id"]
        (bundle / "manifest.json").write_text(json.dumps(raw))
        with pytest.raises(BundleSchemaError, match="run_id"):
            Run.open(bundle)


class TestChannels:
    def test_channels_and_roles(self, bundle: Path) -> None:
        run = Run.open(bundle)
        by_name = {c.name: c for c in run.channels}
        assert set(by_name) == {
            "balance.mass",
            "contact_switch",
            "ambient.humidity",
            "ambient.pressure",
            "ambient.temperature",
            "outer_wall_temperature",
            "inner_wall_temperature",
            "heater.pv",
        }
        mass = by_name["balance.mass"]
        assert mass.unit == "g"
        assert mass.rate_hz == pytest.approx(50.0, rel=1e-3)
        assert mass.statuses == ("ok", "settling")
        series = run.role("mass")
        assert series.name == "balance.mass"
        assert len(series) == mass.rows
        assert bool(np.all(np.diff(series.t_ns) >= 0))
        assert series.status is not None and set(series.status) == {"ok", "settling"}
        contact = run.role("contact")
        closed = contact.t_ns[contact.values > 0.01]
        assert closed[0] / 1e9 == pytest.approx(CONTACT_S[0], abs=0.34)
        assert run.role_channel("contact") == "contact_switch"

    def test_unknown_role_and_channel(self, bundle: Path) -> None:
        run = Run.open(bundle)
        with pytest.raises(KeyError, match="no role 'heat_flux'"):
            run.role("heat_flux")
        with pytest.raises(KeyError, match="no channel"):
            run.channel("purge.flow")


class TestEventsAndWindows:
    def test_windows_are_paired_from_step_events(self, bundle: Path) -> None:
        windows = Run.open(bundle).windows
        assert windows.names == tuple(name for name, _, _ in WINDOWS_S)
        for name, start, end in WINDOWS_S:
            w = windows[name]
            assert (w.start_ns, w.end_ns) == (round(start * 1e9), round(end * 1e9))
            assert w.source == "method_events" and w.instance == 0

    def test_pre_run_events_are_kept_but_not_reported(self, bundle_factory: BundleFactory) -> None:
        # Logged while capa connects to the camera, before the run starts.
        run = Run.open(bundle_factory(pre_run_event=True))
        assert [e.kind for e in run.events.mismatched] == ["camera.connected"]
        assert run.events.clock_offset_ns(run.events.mismatched[0]) == pytest.approx(
            -243.508e9, abs=1e3
        )
        assert _codes(run) == {}

    def test_mismatch_during_the_run_is_a_warning(self, bundle: Path) -> None:
        con = sqlite3.connect(bundle / "events.sqlite")
        con.execute(
            "INSERT INTO events (t_mono_ns, t_utc, kind, severity, source, message) "
            "VALUES (20000000000, '2026-01-05T12:00:30.250000+00:00', 'odd', 'info', 'x', '')"
        )
        con.commit()
        con.close()
        run = Run.open(bundle)
        item = next(q for q in run.health().qa if q.code == QaCode.EVENT_CLOCK_MISMATCH)
        assert item.severity is Severity.WARNING
        assert "10.0 s" in item.message and "odd" in item.message

    def test_clean_run_has_no_event_findings(self, bundle: Path) -> None:
        run = Run.open(bundle)
        assert run.events.mismatched == ()
        assert _codes(run) == {}
        health = run.health()
        assert health.state == "sealed, completed"
        assert health.can_process and health.banner is None


class TestStatus:
    def test_aborted_run(self, bundle_factory: BundleFactory) -> None:
        run = Run.open(bundle_factory(aborted=True))
        codes = _codes(run)
        assert codes["RUN_ABORTED"] is Severity.WARNING
        assert codes["WINDOW_UNMATCHED"] is Severity.WARNING
        assert run.windows["active"].end_ns is None
        health = run.health()
        assert health.can_process
        assert health.banner is not None and "ended early" in health.banner

    def test_unsealed_bundle(self, bundle_factory: BundleFactory) -> None:
        run = Run.open(bundle_factory(sealed=False))
        health = run.health()
        assert not health.can_process
        assert health.qa[0].code == QaCode.BUNDLE_NOT_SEALED
        assert "capa finalize" in health.qa[0].message
        assert not run.identity.sealed
        assert run.verify().checked == ()

    def test_missing_file(self, bundle_factory: BundleFactory) -> None:
        run = Run.open(bundle_factory(missing_video=True))
        assert run.health().seal.missing == ("video/visible_cam0.mkv",)
        assert _codes(run)["BUNDLE_FILE_MISSING"] is Severity.WARNING
        report = run.verify(full=True)
        assert report.missing == ("video/visible_cam0.mkv",)
        assert report.failed == () and report.extra == ()
        assert len(run.role("mass")) > 0

    def test_extra_files(self, bundle_factory: BundleFactory) -> None:
        run = Run.open(bundle_factory(extra_file=True))
        assert run.health().seal.extra == ("photos/after.jpg",)
        assert _codes(run) == {"BUNDLE_EXTRA_FILES": Severity.INFO}

    def test_ir_replaced_by_packed_copy(self, bundle: Path) -> None:
        (bundle / "video/ir_cam0.csq").rename(bundle / "video/ir_cam0.irpack.h5")
        (bundle / "repack.json").write_text(
            json.dumps(
                {
                    "original": {"path": "video/ir_cam0.csq"},
                    "packed": {"path": "video/ir_cam0.irpack.h5"},
                }
            )
        )
        run = Run.open(bundle)
        seal = run.health().seal
        assert seal.replaced == {"video/ir_cam0.csq": "video/ir_cam0.irpack.h5"}
        assert seal.missing == () and seal.extra == ()
        assert _codes(run) == {"BUNDLE_IR_PACKED": Severity.INFO}


class TestVerify:
    def test_quick_skips_the_camera_files(self, bundle: Path) -> None:
        report = Run.open(bundle).verify()
        assert report.ok and not report.full
        assert set(report.not_checked) == {"video/ir_cam0.csq", "video/visible_cam0.mkv"}
        assert "scalars.parquet" in report.checked

    def test_failed_hashes_are_reported_apart(self, bundle: Path) -> None:
        csq = bundle / "video/ir_cam0.csq"
        data = bytearray(csq.read_bytes())
        data[-1] ^= 0xFF
        csq.write_bytes(bytes(data))
        run = Run.open(bundle)
        assert run.verify().failed == ()
        full = run.verify(full=True)
        assert full.failed == ("video/ir_cam0.csq",)
        assert full.missing == () and full.extra == () and full.full

    def test_progress_and_cancel(self, bundle: Path) -> None:
        seen: list[tuple[int, int]] = []
        Run.open(bundle).verify(full=True, progress=lambda d, t, _: seen.append((d, t)))
        assert seen[-1][0] == seen[-1][1] > 0
        from capa_analyze.core.errors import JobCancelledError

        with pytest.raises(JobCancelledError):
            Run.open(bundle).verify(full=True, cancelled=lambda: True)


class TestCameras:
    def test_camera_descriptions(self, bundle: Path) -> None:
        run = Run.open(bundle)
        ir = run.camera("ir_cam0")
        assert ir.kind == "ir" and ir.recorded and ir.container_exists
        clock = ir.clock()
        assert len(clock) == 40 and clock.frame_idx.tolist() == list(range(40))
        meta = ir.meta()
        assert meta is not None and meta["atlas_version"] == "2.19.0"
        assert run.camera("visible_cam0").meta() is None
        with pytest.raises(KeyError):
            run.camera("ir_cam1")


class TestDiscover:
    def test_lists_bundles_oldest_first(self, tmp_path: Path) -> None:
        from datetime import UTC, datetime

        root = tmp_path / "data"
        (root / "red_oak").mkdir(parents=True)
        later = make_bundle(
            root / "red_oak", run_id="b", started_utc=datetime(2026, 2, 1, tzinfo=UTC)
        )
        earlier = make_bundle(root, run_id="a", started_utc=datetime(2026, 1, 1, tzinfo=UTC))
        broken = root / "broken"
        broken.mkdir()
        (broken / "manifest.json").write_text("{not json")
        (root / "not_a_bundle").mkdir()
        found = discover(root)
        assert [f.path for f in found] == [broken, earlier, later]
        assert found[0].error is not None
        assert found[1].run_id == "a" and found[1].schema_version == 2


class TestSqliteAndPaths:
    @pytest.mark.parametrize(
        "name",
        ["plain", "with space", "odd #%& chars", "naïve"]
        + ([] if os.name == "nt" else ["what?"]),  # "?" is not allowed on Windows
    )
    def test_immutable_open_writes_nothing(self, tmp_path: Path, name: str) -> None:
        folder = tmp_path / name
        folder.mkdir()
        db = folder / "events.sqlite"
        con = sqlite3.connect(db)
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("CREATE TABLE t (x)")
        con.execute("INSERT INTO t VALUES (1)")
        con.commit()
        con.close()
        before = snapshot(folder)
        ro = connect_immutable(db)
        assert ro.execute("SELECT x FROM t").fetchall() == [(1,)]
        with pytest.raises(sqlite3.OperationalError):
            ro.execute("INSERT INTO t VALUES (2)")
        ro.close()
        assert differences(before, snapshot(folder)) == []

    def test_manifest_paths_stay_inside(self, tmp_path: Path) -> None:
        assert resolve(tmp_path, "video/a.csq") == tmp_path / "video" / "a.csq"
        for bad in ("../x", "/etc/passwd", "C:/x", "a/../../b"):
            with pytest.raises(BundleError, match="outside"):
                resolve(tmp_path, bad)

    def test_reading_everything_leaves_the_bundle_unchanged(self, bundle: Path) -> None:
        before = snapshot(bundle)
        run = Run.open(bundle)
        run.health()
        run.verify(full=True)
        for c in run.channels:
            run.channel(c.name)
        _ = run.windows, run.events
        assert differences(before, snapshot(bundle)) == []
