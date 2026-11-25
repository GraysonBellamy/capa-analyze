"""Additions to a sealed bundle after the run."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from capa_analyze.app.services import (
    add_to_bundle,
    adoptable_files,
    parse_measurement,
    parse_observation,
)
from capa_analyze.bundle import Run
from capa_analyze.bundle.addenda import NewFile
from capa_analyze.cli import app
from capa_analyze.core.errors import BundleError
from capa_analyze.core.quality import QaCode, Severity
from capa_analyze.testing.snapshot import differences, snapshot
from tests.conftest import BundleFactory

RESIDUE = parse_measurement("residue mass=4.1234±0.0002 g")


def _photo(tmp_path: Path, name: str = "after test.jpg") -> Path:
    path = tmp_path / "phone" / name
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(b"\xff\xd8 a photo " + name.encode())
    return path


def _codes(run: Run) -> dict[str, Severity]:
    return {str(q.code): q.severity for q in run.health().qa}


def test_add_adopt_and_verify(bundle_factory: BundleFactory, tmp_path: Path) -> None:
    bundle = bundle_factory(extra_file=True)
    before = snapshot(bundle)
    run = Run.open(bundle)
    assert adoptable_files(run) == ["photos/after.jpg"]
    record = add_to_bundle(
        run,
        reason="post-test photos and weighing",
        author="tester",
        files=[NewFile(_photo(tmp_path), note="back face")],
        adopt=["photos/after.jpg"],
        measurements=[RESIDUE],
        observations=[parse_observation("312 s: flaming ignition"), parse_observation("cracked")],
    )
    a = record.addendum
    assert a is not None and record.valid
    assert [(f.path, f.kind, f.origin) for f in a.files] == [
        (f"addenda/{a.id}/files/after test.jpg", "photo", "added"),
        ("photos/after.jpg", "photo", "adopted"),
    ]
    assert a.measurements[0].describe() == "residue mass: 4.1234 ± 0.0002 g"
    assert a.observations[0].run_time_s == 312.0 and a.observations[1].run_time_s is None
    assert a.seal_digest == run.identity.seal_digest and a.run_id == run.run_id

    # Only addenda/ is new; everything recorded, the seal and the adopted photo are as they were.
    changes = differences(before, snapshot(bundle))
    assert changes and all(c.startswith("added addenda") for c in changes)

    # The addendum seal checks out the way sha256sum -c would, from the bundle root.
    for line in (record.folder / "addendum.sha256").read_text().splitlines():
        digest, rel = line.split("  ", 1)
        assert hashlib.sha256((bundle / rel).read_bytes()).hexdigest() == digest

    again = Run.open(bundle)
    assert again.identity == run.identity  # results keyed on the run stay valid
    assert _codes(again) == {}
    report = again.verify()
    assert report.ok and report.extra == () and report.addenda_listed == 3
    assert {"photos/after.jpg", f"addenda/{a.id}/addendum.json"} <= set(report.checked)


def test_changed_or_missing_addendum_files_are_found(bundle: Path, tmp_path: Path) -> None:
    run = Run.open(bundle)
    record = add_to_bundle(
        run, reason="photo", files=[NewFile(_photo(tmp_path))], measurements=[RESIDUE]
    )
    photo = next(bundle / k for k in record.seal if "/files/" in k)
    photo.write_bytes(b"edited later")
    report = Run.open(bundle).verify()
    assert report.failed == (photo.relative_to(bundle).as_posix(),)
    photo.unlink()
    assert Run.open(bundle).verify().missing == (photo.relative_to(bundle).as_posix(),)


def test_addendum_from_another_copy_is_not_valid(
    bundle_factory: BundleFactory, tmp_path: Path
) -> None:
    first = bundle_factory()
    other = bundle_factory(run_id="other")
    record = add_to_bundle(Run.open(first), reason="notes", observations=[parse_observation("x")])
    shutil.copytree(record.folder, other / "addenda" / record.id)
    run = Run.open(other)
    assert _codes(run)["BUNDLE_ADDENDUM_INVALID"] is Severity.ERROR
    assert "another copy" in next(
        q.message for q in run.health().qa if q.severity is Severity.ERROR
    )
    assert len(run.health().seal.extra) == 2


def test_refusals(bundle_factory: BundleFactory, tmp_path: Path) -> None:
    unsealed = Run.open(bundle_factory(run_id="u", sealed=False))
    with pytest.raises(BundleError, match="Only a sealed bundle"):
        add_to_bundle(unsealed, reason="x", measurements=[RESIDUE])
    run = Run.open(bundle_factory(extra_file=True))
    with pytest.raises(BundleError, match="nothing to add"):
        add_to_bundle(run, reason="x")
    with pytest.raises(BundleError, match="recording's own seal"):
        add_to_bundle(run, reason="x", adopt=["scalars.parquet"])
    with pytest.raises(BundleError, match="not a file"):
        add_to_bundle(run, reason="x", adopt=["photos/none.jpg"])
    with pytest.raises(BundleError, match="adopt it instead"):
        add_to_bundle(run, reason="x", files=[NewFile(run.path / "photos/after.jpg")])
    (run.path / "events.sqlite-wal").write_bytes(b"")
    with pytest.raises(BundleError, match="SQLite side file"):
        add_to_bundle(run, reason="x", adopt=["events.sqlite-wal"])
    add_to_bundle(run, reason="x", adopt=["photos/after.jpg"])
    with pytest.raises(BundleError, match="already covers"):
        add_to_bundle(Run.open(run.path), reason="x", adopt=["photos/after.jpg"])


def test_failed_write_leaves_no_addendum(
    bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = snapshot(bundle)

    def broken_copy(*_: object, **__: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("capa_analyze.bundle.addenda.shutil.copy2", broken_copy)
    with pytest.raises(OSError, match="disk full"):
        add_to_bundle(Run.open(bundle), reason="x", files=[NewFile(_photo(tmp_path))])
    assert [
        c for c in differences(before, snapshot(bundle)) if "staging" in c or "addenda/2" in c
    ] == []
    assert Run.open(bundle).addenda == ()


def test_sqlite_side_files_are_listed_apart(bundle: Path) -> None:
    (bundle / "events.sqlite-shm").write_bytes(b"\x00" * 32)
    (bundle / "events.sqlite-wal").write_bytes(b"")
    health = Run.open(bundle).health()
    assert health.seal.extra == ()
    assert health.seal.side_files == ("events.sqlite-shm", "events.sqlite-wal")
    item = next(q for q in health.qa if q.code == QaCode.BUNDLE_SQLITE_SIDE_FILES)
    assert item.severity is Severity.INFO and "no run data" in item.message
    (bundle / "events.sqlite-wal").write_bytes(b"pages")
    item = next(
        q for q in Run.open(bundle).health().qa if q.code == QaCode.BUNDLE_SQLITE_SIDE_FILES
    )
    assert item.severity is Severity.WARNING


def test_parsing() -> None:
    m = parse_measurement("dry mass = 17.4769 g")
    assert (m.name, m.value, m.unit, m.uncertainty) == ("dry mass", 17.4769, "g", None)
    assert parse_measurement("thickness=7.04+/-0.02 mm").uncertainty == 0.02
    with pytest.raises(ValueError, match="NAME=VALUE UNIT"):
        parse_measurement("mass 4 g")
    with pytest.raises(ValueError):
        parse_measurement("mass=4")


def test_command_line(bundle_factory: BundleFactory, tmp_path: Path) -> None:
    bundle = bundle_factory(extra_file=True)
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "add",
            str(bundle),
            "--reason",
            "post-test weighing",
            "--file",
            str(_photo(tmp_path)),
            "--adopt-extra",
            "--measure",
            "residue mass=4.1234 g",
            "--observe",
            "31 s: flaming ignition",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    added = json.loads(result.output)
    assert [f["origin"] for f in added["files"]] == ["added", "adopted"]
    shown = runner.invoke(app, ["inspect", str(bundle), "--no-frames"]).output
    assert "Added after the run" in shown and "residue mass: 4.1234 g" in shown
    assert "at 31 s: flaming ignition" in shown
    verified = runner.invoke(app, ["verify", str(bundle)])
    assert verified.exit_code == 0 and "3 in additions after the run" in verified.output
    bad = runner.invoke(app, ["add", str(bundle), "--reason", "x", "--measure", "oops"])
    assert bad.exit_code == 2 and "NAME=VALUE UNIT" in bad.output
    # A time outside the 60 s recording is refused, and --dry-run writes nothing.
    late = runner.invoke(app, ["add", str(bundle), "--observe", "9999 s: smoke"])
    assert late.exit_code == 2 and "outside the recording, which runs from 0 to 60 s" in late.output
    before = sorted(p.name for p in (bundle / "addenda").iterdir())
    dry = runner.invoke(app, ["add", str(bundle), "--observe", "40 s: smoke", "--dry-run"])
    assert (
        dry.exit_code == 0
        and "at 40 s: smoke" in dry.output
        and "Nothing was written" in dry.output
    )
    assert sorted(p.name for p in (bundle / "addenda").iterdir()) == before


def test_reason_is_optional(bundle_factory: BundleFactory) -> None:
    run = Run.open(bundle_factory())
    record = add_to_bundle(run, measurements=[RESIDUE])
    assert record.addendum is not None and record.addendum.reason == ""
    reopened = Run.open(run.path)
    assert reopened.addenda[0].valid and reopened.health().seal.failed == ()
