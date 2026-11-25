"""``ir pack``, ``unpack`` and ``verify`` on synthetic bundles."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest
from typer.testing import CliRunner

from capa_analyze.app import storage
from capa_analyze.app.services import verify_run
from capa_analyze.bundle import Run
from capa_analyze.bundle.integrity import hash_file, read_seal
from capa_analyze.cli.main import app
from capa_analyze.core.errors import (
    BundleError,
    BundleFileMissingError,
    IrFormatError,
    JobCancelledError,
)
from capa_analyze.core.quality import QaCode
from capa_analyze.testing.snapshot import FileState, differences, snapshot
from tests.conftest import BundleFactory

CSQ = "video/ir_cam0.csq"
PACKED = "video/ir_cam0.irpack.h5"


def _file_changes(before: dict[str, FileState], bundle: Path) -> list[str]:
    """Changed files; a folder's own times change whenever a partial file comes and goes."""
    return [d for d in differences(before, snapshot(bundle)) if not d.endswith("/")]


def _sealed(bundle: Path) -> str:
    seal = read_seal(bundle)
    assert seal is not None
    return seal[CSQ]


def test_pack_in_place_then_replace_then_unpack(bundle: Path) -> None:
    before = snapshot(bundle)
    original = (bundle / CSQ).read_bytes()
    out = storage.pack_ir(bundle, operator="tester")
    assert out.packed == bundle / PACKED and not out.replaced
    assert _file_changes(before, bundle) == ["added repack.json", f"added {PACKED}"]
    rec = json.loads((bundle / "repack.json").read_text())
    assert rec["format"] == "capa-analyze repack" and rec["version"] == 1
    (entry,) = rec["entries"]
    assert entry["original"] == {"path": CSQ, "size": len(original), "sha256": _sealed(bundle)}
    assert entry["packed"]["path"] == PACKED
    assert entry["packed"]["sha256"] == hash_file(bundle / PACKED)
    assert entry["operator"] == "tester" and entry["verification"]["result"] == "passed"
    # Both files present: nothing extra, nothing replaced.
    seal = Run.open(bundle).health().seal
    assert seal.extra == () and seal.replaced == {} and seal.ok

    with pytest.raises(BundleError, match="already packed"):
        storage.pack_ir(bundle)
    assert storage.verify_packed(bundle)["ok"]

    replaced = storage.pack_ir(bundle, replace=True)
    assert replaced.replaced and replaced.already_packed
    assert not (bundle / CSQ).exists()
    run = Run.open(bundle)
    health = run.health()
    assert health.seal.replaced == {CSQ: PACKED} and health.seal.missing == ()
    assert any(q.code == QaCode.BUNDLE_IR_PACKED for q in health.qa)
    report = verify_run(bundle, full=True)
    assert report["ok"] and report["replaced_checked"] == {CSQ: True}
    assert json.loads((bundle / "repack.json").read_text())["entries"][0]["replaced"] is True
    info = storage.ir_info(bundle)
    assert not info["original_present"] and info["packed"]["replaced"]

    restored = storage.unpack_ir(bundle)
    assert restored["restored"]
    assert (bundle / CSQ).read_bytes() == original
    assert Run.open(bundle).verify(full=True).ok
    with pytest.raises(BundleError, match="nothing to restore"):
        storage.unpack_ir(bundle)
    storage.unpack_ir(bundle, remove_packed=True)
    # The same bytes in a new file: only its times differ.
    assert _file_changes(before, bundle) == [f"changed {CSQ}"]
    assert snapshot(bundle)[CSQ].sha256 == before[CSQ].sha256


def test_pack_outside_the_bundle_leaves_it_untouched(bundle: Path, tmp_path: Path) -> None:
    before = snapshot(bundle)
    out = storage.pack_ir(bundle, out_dir=tmp_path / "packs")
    run_id = Run.open(bundle).run_id
    assert out.packed == tmp_path / "packs" / run_id / "ir_cam0.irpack.h5"
    assert out.record_path == tmp_path / "packs" / run_id / "repack.json"
    record = json.loads(out.record_path.read_text())["entries"][0]
    assert record["bundle"] == str(bundle) and record["packed"]["path"] == str(out.packed)
    assert _file_changes(before, bundle) == []
    assert storage.verify_packed(bundle, packed=out.packed)["ok"]
    with pytest.raises(BundleError, match="already exists"):
        storage.pack_ir(bundle, out_dir=tmp_path / "packs")
    with pytest.raises(BundleError, match="--replace"):
        storage.pack_ir(bundle, out_dir=tmp_path / "other", replace=True)
    with pytest.raises(BundleError, match="inside the run bundle"):
        storage.pack_ir(bundle, out_dir=bundle / "video")


def test_a_file_that_fails_its_seal_is_never_packed(bundle: Path) -> None:
    with (bundle / CSQ).open("r+b") as fh:
        fh.seek(200_000)
        b = fh.read(1)
        fh.seek(200_000)
        fh.write(bytes([b[0] ^ 1]))
    before = snapshot(bundle)
    with pytest.raises(IrFormatError, match="fails its seal"):
        storage.pack_ir(bundle)
    assert _file_changes(before, bundle) == []


def test_unpack_keeps_the_packed_copy_when_the_original_is_damaged(bundle: Path) -> None:
    storage.pack_ir(bundle)
    with (bundle / CSQ).open("r+b") as fh:
        fh.seek(200_000)
        b = fh.read(1)
        fh.seek(200_000)
        fh.write(bytes([b[0] ^ 1]))
    before = snapshot(bundle)
    with pytest.raises(IrFormatError, match="it was kept"):
        storage.unpack_ir(bundle, remove_packed=True)
    assert _file_changes(before, bundle) == []
    assert storage.verify_packed(bundle)["ok"]


def test_refusals(bundle_factory: BundleFactory) -> None:
    with pytest.raises(BundleError, match="not sealed"):
        storage.pack_ir(bundle_factory(sealed=False))
    missing = bundle_factory(run_id="2026-01-06_120000_SYN_RO-02")
    (missing / CSQ).unlink()
    with pytest.raises(BundleFileMissingError, match="does not hold it"):
        storage.pack_ir(missing)
    with pytest.raises(BundleError, match="not an IR camera"):
        storage.pack_ir(missing, "visible_cam0")
    with pytest.raises(BundleError, match="has not been packed"):
        storage.verify_packed(missing)


def test_cancel_removes_the_partial_file(bundle: Path) -> None:
    before = snapshot(bundle)
    with pytest.raises(JobCancelledError):
        storage.pack_ir(bundle, cancelled=lambda: True)
    assert _file_changes(before, bundle) == []


def test_a_killed_pack_leaves_the_original_and_the_next_pack_cleans_up(bundle: Path) -> None:
    marker = bundle.parent / "started"
    script = textwrap.dedent(
        f"""
        import time
        from pathlib import Path
        from capa_analyze.app import storage

        def progress(step, done, total):
            Path({str(marker)!r}).write_text(step)
            time.sleep(60)

        storage.pack_ir(Path({str(bundle)!r}), progress=progress)
        """
    )
    proc = subprocess.Popen([sys.executable, "-c", script])
    try:
        deadline = time.monotonic() + 60
        while not marker.exists():
            assert proc.poll() is None, "the pack ended before it could be interrupted"
            assert time.monotonic() < deadline
            time.sleep(0.05)
    finally:
        proc.kill()
        proc.wait()
    assert hash_file(bundle / CSQ) == _sealed(bundle)
    assert (bundle / (PACKED + ".partial")).exists()
    assert not (bundle / PACKED).exists() and not (bundle / "repack.json").exists()
    assert storage.ir_info(bundle)["stale_partial"]
    again = storage.pack_ir(bundle)
    assert again.stale_partial and not (bundle / (PACKED + ".partial")).exists()
    assert storage.verify_packed(bundle)["ok"]


def test_a_missing_packed_copy_makes_the_original_missing(bundle: Path) -> None:
    storage.pack_ir(bundle, replace=True)
    (bundle / PACKED).unlink()
    seal = Run.open(bundle).health().seal
    assert seal.missing == (CSQ,) and seal.replaced == {}


def test_the_command_line(bundle: Path, tmp_path: Path) -> None:
    runner = CliRunner()
    r = runner.invoke(app, ["ir", "info", str(bundle)])
    assert r.exit_code == 0 and "Packed    no" in r.output
    r = runner.invoke(app, ["ir", "pack", str(bundle), "--out", str(tmp_path / "p"), "--json"])
    assert r.exit_code == 0, r.output
    packed = json.loads(r.output)["packed"]
    r = runner.invoke(app, ["ir", "info", packed])
    assert r.exit_code == 0 and "Packed file" in r.output
    r = runner.invoke(app, ["ir", "verify", str(bundle), "--packed", packed])
    assert r.exit_code == 0 and "matches the seal" in r.output
    r = runner.invoke(app, ["ir", "pack", str(bundle), "--replace"])
    assert r.exit_code == 0, r.output
    assert "was deleted" in r.output
    r = runner.invoke(app, ["verify", str(bundle), "--full"])
    assert r.exit_code == 0 and "rebuilt from the packed copy: matches the seal" in r.output
    r = runner.invoke(app, ["ir", "unpack", str(bundle)])
    assert r.exit_code == 0 and "matches the seal" in r.output
    r = runner.invoke(app, ["ir", "verify", str(bundle / "nope")])
    assert r.exit_code == 2
