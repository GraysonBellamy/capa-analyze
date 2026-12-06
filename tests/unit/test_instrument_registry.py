"""Instrument registry: loading, resolving by date, pins, consistency, digests."""

from __future__ import annotations

import shutil
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from capa_analyze.app.inputs import init_registry
from capa_analyze.core.errors import InstrumentError
from capa_analyze.instrument import BUILTIN, Registry

RUN_DAY = date(2026, 11, 9)


@pytest.fixture
def copy(tmp_path: Path) -> Path:
    target = tmp_path / "registry"
    shutil.copytree(BUILTIN, target)
    return target


def test_builtin_resolves_consistently() -> None:
    reg = Registry.builtin()
    assert reg.check() == []
    ins = reg.resolve(RUN_DAY, camera_serial="49033158")
    assert ins.problems() == []
    assert ins.camera.fitted == ("R1", "O", "B")
    assert ins.camera.covariance_matrix().shape == (3, 3)
    assert ins.mirror.rho == 0.9783
    assert ins.emissivity.calibration == ins.camera.id
    # Runs from 2026-11-09 take the SLUG_r1 curve; the day before, MDH_5's. Three
    # SLUG_r1 entries share that date: the camera bands' background's id sorts last.
    assert ins.emissivity.id == "emissivity/paint_slug_r1_camera"
    assert len(ins.paint_rows) == ins.emissivity.rows == 21867
    for pin, rows in (("paint_slug_r1", 22333), ("paint_slug_r1_bands", 21931)):
        pinned = reg.resolve(RUN_DAY, pins={"emissivity": f"emissivity/{pin}"})
        assert pinned.problems() == []
        assert len(pinned.paint_rows) == pinned.emissivity.rows == rows
    before = reg.resolve(RUN_DAY - timedelta(days=1), camera_serial="49033158")
    assert before.problems() == []
    assert before.emissivity.id == "emissivity/paint_mdh5"
    assert len(before.paint_rows) == before.emissivity.rows == 6525
    assert set(ins.digests()) == {
        "camera",
        "emissivity",
        "mirror",
        "rig",
        "thermocouples",
        "timeline",
    }


def test_factory_block_check() -> None:
    cam = Registry.builtin().resolve(RUN_DAY).camera
    header = {k: cam.factory[k] for k in ("R1", "R2", "B", "F", "O")}
    assert cam.matches_factory(header) == []
    # RO_70kW_250522_R59 was recorded on the -20 to 120 C block.
    other = dict(header, R1=15161.78, B=1401.6, O=-6103.0)
    assert cam.matches_factory(other) == ["R1", "B", "O"]


def test_resolve_picks_latest_applicable_entry(copy: Path) -> None:
    src = copy / "mirror" / "2026-10-12.toml"
    text = src.read_text()
    newer = text.replace('id = "mirror/2026-10-12"', 'id = "mirror/2027-01-01"')
    newer = newer.replace('applies_from = "2025-01-01"', 'applies_from = "2027-01-01"')
    newer = newer.replace("rho = 0.9783", "rho = 0.97")
    (copy / "mirror" / "2027-01-01.toml").write_text(newer)
    reg = Registry(copy)
    assert reg.resolve(RUN_DAY).mirror.id == "mirror/2026-10-12"
    later = reg.resolve(date(2027, 3, 1))
    assert later.mirror.id == "mirror/2027-01-01"
    # The 2027 mirror does not match the emissivity extraction.
    assert any("reflectance" in p for p in later.problems())
    with pytest.raises(InstrumentError, match="reflectance"):
        later.require_consistent()
    pinned = reg.resolve(date(2027, 3, 1), pins={"mirror": "mirror/2026-10-12"})
    assert pinned.problems() == []


def test_no_entry_applies(copy: Path) -> None:
    with pytest.raises(InstrumentError, match="applies to a run on 2024-12-31"):
        Registry(copy).resolve(date(2024, 12, 31))


def test_pin_of_wrong_kind(copy: Path) -> None:
    with pytest.raises(InstrumentError, match="is a mirror entry, not camera"):
        Registry(copy).resolve(RUN_DAY, pins={"camera": "mirror/2026-10-12"})


def test_unknown_camera_serial(copy: Path) -> None:
    with pytest.raises(InstrumentError, match="camera 12345"):
        Registry(copy).resolve(RUN_DAY, camera_serial="12345")


def test_digest_follows_content(copy: Path) -> None:
    before = Registry(copy).get("emissivity/paint_mdh5").digest
    table = copy / "emissivity" / "paint_mdh5.csv"
    # Line endings do not change the digest.
    table.write_bytes(table.read_bytes().replace(b"\n", b"\r\n"))
    assert Registry(copy).get("emissivity/paint_mdh5").digest == before
    lines = table.read_text().splitlines()
    lines[1] = lines[1].replace(",", ",1", 1)
    table.write_text("\n".join(lines) + "\n")
    assert Registry(copy).get("emissivity/paint_mdh5").digest != before


def test_duplicate_ids_refused(copy: Path) -> None:
    shutil.copy(copy / "mirror" / "2026-10-12.toml", copy / "mirror" / "again.toml")
    with pytest.raises(InstrumentError, match="Two registry entries"):
        Registry(copy)


def test_bad_entries_are_named(copy: Path) -> None:
    (copy / "odd.toml").write_text('id = "x"\nkind = "telescope"\n')
    with pytest.raises(InstrumentError, match="unknown entry kind"):
        Registry(copy)


def test_check_reports_bad_table(copy: Path) -> None:
    table = copy / "emissivity" / "paint_mdh5.csv"
    lines = table.read_text().splitlines()
    table.write_text("\n".join(lines[:-1]) + "\n")
    assert any("rows" in p for p in Registry(copy).check())


def test_paint_rows_parse_exactly(copy: Path) -> None:
    rows = Registry(copy).resolve(RUN_DAY, pins={"emissivity": "emissivity/paint_mdh5"}).paint_rows
    first = (copy / "emissivity" / "paint_mdh5.csv").read_text().splitlines()[1].split(",")
    assert rows.t_tc_k[0] == float(first[1])
    assert np.all(np.isfinite(rows.eps))


def test_missing_folder() -> None:
    with pytest.raises(InstrumentError, match="no instrument registry"):
        Registry(Path("/nonexistent/registry"))


def test_init_copies_the_snapshot(tmp_path: Path) -> None:
    reg = init_registry(tmp_path / "instrument")
    assert {e.id: e.digest for e in reg.entries()} == {
        e.id: e.digest for e in Registry.builtin().entries()
    }
    with pytest.raises(InstrumentError, match="not empty"):
        init_registry(tmp_path / "instrument")
