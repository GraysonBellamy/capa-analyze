"""A recorded or derived quantity against run time.

A :class:`Series` is never a bare array: it carries its unit and its time
stamps. Adding or subtracting two series needs the same unit and the same time
stamps; anything else is refused rather than guessed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from capa_analyze.core.errors import UnitMismatchError


def _frozen(array: NDArray[np.generic]) -> NDArray[np.generic]:
    out = np.array(array, copy=True)
    out.setflags(write=False)
    return out


@dataclass(frozen=True, eq=False)
class Series:
    """Values against run time, with a unit.

    Attributes:
        name: What the values are, such as a channel name.
        t_ns: Run time of each value, int64 nanoseconds, non-decreasing.
        values: The values, float64.
        unit: Unit as recorded, such as ``"g"``, ``"V"`` or ``"degC"``.
        status: Per-value status text as recorded (for example ``"ok"`` or
            ``"settling"``), or None when the source has none.
    """

    name: str
    t_ns: NDArray[np.int64]
    values: NDArray[np.float64]
    unit: str
    status: NDArray[np.str_] | None = field(default=None)

    def __post_init__(self) -> None:
        t = np.asarray(self.t_ns, dtype=np.int64)
        v = np.asarray(self.values, dtype=np.float64)
        if t.ndim != 1 or v.ndim != 1 or t.shape != v.shape:
            raise ValueError(
                f"{self.name}: time and values must be 1-D and the same length "
                f"(got {t.shape} and {v.shape})"
            )
        if t.size > 1 and bool(np.any(np.diff(t) < 0)):
            raise ValueError(f"{self.name}: times must be in order")
        object.__setattr__(self, "t_ns", _frozen(t))
        object.__setattr__(self, "values", _frozen(v))
        if self.status is not None:
            s = np.asarray(self.status, dtype=np.str_)
            if s.shape != t.shape:
                raise ValueError(f"{self.name}: status must have one entry per value")
            object.__setattr__(self, "status", _frozen(s))

    def __len__(self) -> int:
        return int(self.t_ns.size)

    def between(self, start_ns: int | None, end_ns: int | None) -> Series:
        """The part of the series with ``start_ns <= t <= end_ns``.

        Args:
            start_ns: Start of the interval, or None for no lower limit.
            end_ns: End of the interval, or None for no upper limit.
        """
        lo = 0 if start_ns is None else int(np.searchsorted(self.t_ns, start_ns, "left"))
        hi = len(self) if end_ns is None else int(np.searchsorted(self.t_ns, end_ns, "right"))
        status = None if self.status is None else self.status[lo:hi]
        return Series(self.name, self.t_ns[lo:hi], self.values[lo:hi], self.unit, status)

    def _check_same_base(self, other: Series) -> None:
        if other.unit != self.unit:
            raise UnitMismatchError(
                f"cannot combine {self.name} ({self.unit}) with {other.name} ({other.unit})"
            )
        if other.t_ns.shape != self.t_ns.shape or not np.array_equal(other.t_ns, self.t_ns):
            raise ValueError(
                f"{self.name} and {other.name} have different time stamps; "
                "put them on one time base first"
            )

    def _derive(self, values: ArrayLike, name: str) -> Series:
        return Series(name, self.t_ns, np.asarray(values, dtype=np.float64), self.unit)

    def __add__(self, other: Series) -> Series:
        if not isinstance(other, Series):
            return NotImplemented
        self._check_same_base(other)
        return self._derive(self.values + other.values, f"{self.name} + {other.name}")

    def __sub__(self, other: Series) -> Series:
        if not isinstance(other, Series):
            return NotImplemented
        self._check_same_base(other)
        return self._derive(self.values - other.values, f"{self.name} - {other.name}")

    def __neg__(self) -> Series:
        return self._derive(-self.values, f"-{self.name}")

    def __mul__(self, factor: float) -> Series:
        if not isinstance(factor, (int, float)):
            return NotImplemented
        return self._derive(self.values * float(factor), f"{factor} * {self.name}")

    __rmul__ = __mul__

    def __truediv__(self, divisor: float) -> Series:
        if not isinstance(divisor, (int, float)):
            return NotImplemented
        return self._derive(self.values / float(divisor), f"{self.name} / {divisor}")
