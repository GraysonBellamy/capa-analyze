"""The synthetic bundle writer writes what the real format holds."""

from __future__ import annotations

import hashlib
from pathlib import Path

import polars as pl

from capa_analyze.testing import make_bundle


def test_seal_is_sha256sum_format_and_correct(bundle: Path) -> None:
    lines = (bundle / "manifest.sha256").read_text().splitlines()
    assert lines == sorted(lines, key=lambda s: s[66:])
    for line in lines:
        digest, rel = line.split("  ", 1)
        assert hashlib.sha256((bundle / rel).read_bytes()).hexdigest() == digest
    assert "manifest.json" in {line[66:] for line in lines}


def test_tables_have_the_real_columns(bundle: Path) -> None:
    scalars = pl.read_parquet(bundle / "scalars.parquet")
    assert scalars.columns == [
        "t_mono_ns",
        "t_mono_s",
        "channel",
        "value",
        "value_kind",
        "raw_value",
        "raw_text",
        "raw_kind",
        "unit",
        "uncertainty",
        "status",
        "source_record_id",
        "source_field",
    ]
    assert scalars.schema["t_mono_ns"] == pl.Int64
    assert scalars.schema["channel"] == pl.Categorical
    frames = pl.read_parquet(bundle / "video/ir_cam0.frames.parquet")
    assert frames.columns == ["frame_idx", "t_mono_ns", "t_utc", "capture_latency_s", "camera"]
    assert frames.schema["t_utc"] == pl.Datetime("us", "UTC")


def test_record_sizes_match_ro70(bundle: Path) -> None:
    # RO-70: the first record is 182 164 bytes and every later one 157 164.
    assert (bundle / "video/ir_cam0.csq").stat().st_size == 182_164 + 39 * 157_164


def test_unsealed_and_damaged_variants(tmp_path: Path) -> None:
    unsealed = make_bundle(tmp_path, run_id="u", sealed=False)
    assert not (unsealed / "manifest.sha256").exists()
    short = make_bundle(tmp_path, run_id="t", truncated_tail=True)
    assert (short / "video/ir_cam0.csq").stat().st_size == 182_164 + 39 * 157_164 - 1000
