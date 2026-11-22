from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import numpy as np
import pytest

from capa_analyze.core.identity import RunIdentity
from capa_analyze.core.time import RunClock

START = datetime(2026, 11, 9, 15, 44, 40, 876657, tzinfo=UTC)


def test_run_seconds_and_back() -> None:
    clock = RunClock(START)
    assert clock.seconds(1_314_596_700) == pytest.approx(1.3145967)
    assert clock.ns(1.3145967) == 1_314_596_700
    arr = np.array([0, 1_500_000_000], dtype=np.int64)
    assert clock.seconds(arr).tolist() == [0.0, 1.5]
    assert clock.ns(np.array([0.0, 1.5])).tolist() == [0, 1_500_000_000]


def test_wall_time_is_start_plus_run_time() -> None:
    # RO-70, IR frame 0: t_mono_ns 1 314 596 700 has t_utc 15:44:42.191254.
    clock = RunClock(START)
    assert clock.to_utc(1_314_596_700) == datetime(2026, 11, 9, 15, 44, 42, 191253, tzinfo=UTC)
    assert clock.from_utc(datetime(2026, 11, 9, 15, 44, 42, 191254, tzinfo=UTC)) == 1_314_597_000
    utc = clock.to_utc_array(np.array([1_314_596_700]))
    assert str(utc[0]) == "2026-11-09T15:44:42.191253700"


def test_start_needs_a_time_zone_and_is_kept_in_utc() -> None:
    with pytest.raises(ValueError, match="time zone"):
        RunClock(datetime(2026, 11, 9, 15, 44, 40))
    eastern = START.astimezone(timezone(timedelta(hours=-5)))
    assert RunClock(eastern).started_utc == START
    assert RunClock(eastern).started_utc.tzinfo is UTC


def test_exposure_seconds_need_an_origin() -> None:
    clock = RunClock(START)
    with pytest.raises(ValueError, match="exposure"):
        clock.exposure_seconds([0])
    shifted = clock.with_exposure_origin(2_000_000_000)
    assert shifted.exposure_seconds([2_000_000_000, 3_000_000_000]).tolist() == [0.0, 1.0]
    assert clock.exposure_origin_ns is None


def test_run_identity_ignores_the_folder() -> None:
    a = RunIdentity("2026-11-09_154440_OX25_RO-70", "ab" * 32)
    b = RunIdentity("2026-11-09_154440_OX25_RO-70", "ab" * 32)
    assert a == b
    assert a.sealed
    assert not RunIdentity("x", None).sealed
    assert "unsealed" in str(RunIdentity("x", None))
    assert a.to_dict() == {"run_id": a.run_id, "seal_digest": a.seal_digest}
