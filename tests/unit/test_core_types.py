"""Series, windows, events, frame index, ROI and QA items."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from pydantic import ValidationError

from capa_analyze.core.errors import UnitMismatchError
from capa_analyze.core.events import Event, EventLog
from capa_analyze.core.frames import NO_CLOCK, FrameIndex
from capa_analyze.core.geometry import EllipseRoi
from capa_analyze.core.quality import QaCode, QaItem, Severity, worst
from capa_analyze.core.series import Series
from capa_analyze.core.time import RunClock
from capa_analyze.core.windows import Window, WindowSet

START = datetime(2026, 11, 9, 15, 44, 40, 876657, tzinfo=UTC)


def _series(values: list[float], unit: str = "g", name: str = "m") -> Series:
    return Series(name, np.arange(len(values), dtype=np.int64) * 10, np.array(values), unit)


class TestSeries:
    def test_same_unit_adds(self) -> None:
        total = _series([1.0, 2.0]) + _series([0.5, 0.5])
        assert total.values.tolist() == [1.5, 2.5]
        assert total.unit == "g"

    def test_different_units_are_refused(self) -> None:
        with pytest.raises(UnitMismatchError, match=r"m \(g\).*v \(V\)"):
            _series([1.0]) - _series([1.0], unit="V", name="v")

    def test_different_time_stamps_are_refused(self) -> None:
        other = Series("m", np.array([0, 11]), np.array([1.0, 1.0]), "g")
        with pytest.raises(ValueError, match="time stamps"):
            _series([1.0, 2.0]) + other

    def test_bare_numbers_only_scale(self) -> None:
        s = _series([1.0, 2.0])
        assert (2 * s).values.tolist() == [2.0, 4.0]
        assert (s / 2).values.tolist() == [0.5, 1.0]
        assert (-s).values.tolist() == [-1.0, -2.0]
        with pytest.raises(TypeError):
            s + 1.0  # type: ignore[operator]
        with pytest.raises(TypeError):
            s * s  # type: ignore[operator]

    def test_arrays_are_read_only_copies(self) -> None:
        values = np.array([1.0, 2.0])
        s = Series("m", np.array([0, 1]), values, "g")
        values[0] = 99.0
        assert s.values[0] == 1.0
        with pytest.raises(ValueError, match="read-only"):
            s.values[0] = 5.0

    def test_between_and_status(self) -> None:
        s = Series("m", np.array([0, 10, 20, 30]), np.arange(4.0), "g", np.array(["ok"] * 4))
        part = s.between(10, 20)
        assert part.t_ns.tolist() == [10, 20]
        assert part.status is not None and part.status.tolist() == ["ok", "ok"]
        assert len(s.between(None, 5)) == 1

    def test_shape_and_order_are_checked(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            Series("m", np.array([0, 1]), np.array([1.0]), "g")
        with pytest.raises(ValueError, match="in order"):
            Series("m", np.array([1, 0]), np.array([1.0, 2.0]), "g")


class TestWindows:
    def test_lookup_repeats_and_missing_ends(self) -> None:
        ws = WindowSet(
            [
                Window("baseline", 10, 20, "method_events"),
                Window("active", 30, None, "method_events"),
                Window("baseline", 40, 50, "method_events", instance=1),
            ]
        )
        assert ws.names == ("baseline", "active")
        assert ws["baseline"].start_ns == 10
        assert ws.get("baseline", 1) == Window("baseline", 40, 50, "method_events", 1)
        assert len(ws.all("baseline")) == 2
        assert ws.incomplete == (ws["active"],)
        assert "active" in ws and "post" not in ws
        assert ws["active"].duration_ns is None
        assert not ws["active"].contains(35)
        assert ws["baseline"].contains(20)
        with pytest.raises(KeyError):
            ws["post"]


class TestEventLog:
    def _event(self, i: int, t_ns: int, wall_offset_s: float) -> Event:
        wall = START + timedelta(microseconds=t_ns // 1000) + timedelta(seconds=wall_offset_s)
        return Event(i, t_ns, wall, "camera.connected", "info", "camera:ir_cam0", "")

    def test_pre_run_offsets_are_flagged_and_drift_is_not(self) -> None:
        log = EventLog(
            [
                self._event(2, 6_373_903_800, -243.508),
                self._event(1, 56_282_900, 0.0),
                self._event(3, 2_881_470_505_300, 0.007),
            ],
            RunClock(START),
        )
        assert [e.id for e in log] == [1, 2, 3]
        assert [e.id for e in log.mismatched] == [2]
        assert abs(log.clock_offset_ns(next(iter(log)))) < 1000  # µs resolution of t_utc

    def test_kind_filters(self) -> None:
        events = [
            Event(1, 0, START, "method.step.entered", "info", "m", ""),
            Event(2, 1, START, "method.prompt.shown", "info", "m", ""),
            Event(3, 2, START, "camera.stream_error", "warning", "c", ""),
        ]
        log = EventLog(events, RunClock(START))
        assert [e.id for e in log.method_steps] == [1]
        assert [e.id for e in log.prompts] == [2]
        assert [e.id for e in log.of_kind("camera.stream_error")] == [3]


class TestFrameIndex:
    def _index(self) -> FrameIndex:
        # Six physical frames; frame 5 has no clock row; a 1.5 s gap after
        # frame 2 across which the counter jumps (wrapping at 2**16).
        t = np.array([0, 33, 66, 1566, 1600, 0]) * 1_000_000
        return FrameIndex(
            offsets=np.arange(6) * 100,
            clock_row=np.array([0, 1, 2, 3, 4, NO_CLOCK]),
            t_ns=t,
            counter=np.array([65533, 65534, 65535, 44, 45, 46]),
            counter_modulus=65536,
        )

    def test_physical_and_timed_are_distinct(self) -> None:
        idx = self._index()
        assert idx.n_physical == 6
        assert idx.n_timed == 5
        assert idx.untimed.tolist() == [5]
        assert idx.time_of(5) is None
        assert idx.time_of(3) == 1_566_000_000

    def test_gaps_are_labelled_by_the_counter(self) -> None:
        (gap,) = self._index().gaps()
        assert (gap.before_frame, gap.after_frame) == (2, 3)
        assert gap.counter_jump == 45
        assert gap.is_shutter and gap.label == "shutter recalibration"
        assert gap.duration_ns == 1_500_000_000

    def test_gap_without_counter_jump_is_a_clock_gap(self) -> None:
        idx = FrameIndex(
            offsets=np.arange(3),
            clock_row=np.arange(3),
            t_ns=np.array([0, 33, 900]) * 1_000_000,
            counter=np.array([1, 2, 3]),
        )
        (gap,) = idx.gaps()
        assert not gap.is_shutter and gap.label == "clock gap"

    def test_nearest_picks_a_timed_frame(self) -> None:
        idx = self._index()
        assert idx.nearest(-5) == 0
        assert idx.nearest(40_000_000) == 1
        assert idx.nearest(10**12) == 4

    def test_shapes_are_checked(self) -> None:
        with pytest.raises(ValueError, match="one entry"):
            FrameIndex(offsets=np.arange(3), clock_row=np.arange(2), t_ns=np.arange(3))


class TestRoi:
    def test_validation_and_toml_friendly_dump(self) -> None:
        roi = EllipseRoi(cx=160.0, cy=120.0, a=60.0, b=50.0, theta_rad=0.5)
        assert roi.model_dump() == {
            "kind": "ellipse",
            "cx": 160.0,
            "cy": 120.0,
            "a": 60.0,
            "b": 50.0,
            "theta_rad": 0.5,
        }
        assert EllipseRoi.model_validate(roi.model_dump()) == roi
        assert "rotated 28.6°" in roi.describe()
        with pytest.raises(ValidationError):
            EllipseRoi(cx=0, cy=0, a=0, b=1)


class TestQa:
    def test_worst_and_dict(self) -> None:
        items = [
            QaItem(QaCode.ROI_MANUAL, Severity.INFO, "manual"),
            QaItem(QaCode.BUNDLE_FILE_MISSING, Severity.WARNING, "missing", value=1),
        ]
        assert worst(items) is Severity.WARNING
        assert worst([]) is None
        assert items[1].to_dict()["severity"] == "warning"
        assert items[1].to_dict()["code"] == "BUNDLE_FILE_MISSING"
