"""Named intervals of run time.

A window comes from a source, such as the method's step events. Repeated labels
and unmatched endpoints are kept as they were recorded: a label that occurs
twice gives two windows with instance numbers 0 and 1, and an endpoint without
its partner gives a window with that end missing.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Window:
    """One interval of run time.

    Attributes:
        name: Label, such as ``"baseline"``.
        start_ns: Run time of the start, or None when no start was recorded.
        end_ns: Run time of the end, or None when no end was recorded.
        source: Where the window came from, such as ``"method_events"``.
        instance: 0 for the first window with this name, 1 for the second, ...
    """

    name: str
    start_ns: int | None
    end_ns: int | None
    source: str
    instance: int = 0

    @property
    def complete(self) -> bool:
        """True when both ends were recorded."""
        return self.start_ns is not None and self.end_ns is not None

    @property
    def duration_ns(self) -> int | None:
        """Length of the window, or None when an end is missing."""
        if self.start_ns is None or self.end_ns is None:
            return None
        return self.end_ns - self.start_ns

    def contains(self, t_ns: int) -> bool:
        """True when ``t_ns`` lies inside a complete window, ends included."""
        if self.start_ns is None or self.end_ns is None:
            return False
        return self.start_ns <= t_ns <= self.end_ns


class WindowSet:
    """The windows of one run, in the order they were recorded."""

    def __init__(self, windows: Iterable[Window] = ()) -> None:
        self._windows = tuple(windows)

    def __iter__(self) -> Iterator[Window]:
        return iter(self._windows)

    def __len__(self) -> int:
        return len(self._windows)

    def __contains__(self, name: object) -> bool:
        return any(w.name == name for w in self._windows)

    def __getitem__(self, name: str) -> Window:
        """The first window with this name.

        Raises:
            KeyError: No window has this name.
        """
        found = self.get(name)
        if found is None:
            raise KeyError(name)
        return found

    @property
    def names(self) -> tuple[str, ...]:
        """Each name once, in order of first appearance."""
        return tuple(dict.fromkeys(w.name for w in self._windows))

    def get(self, name: str, instance: int = 0) -> Window | None:
        """The window with this name and instance number, or None."""
        for w in self._windows:
            if w.name == name and w.instance == instance:
                return w
        return None

    def all(self, name: str) -> tuple[Window, ...]:
        """Every window with this name."""
        return tuple(w for w in self._windows if w.name == name)

    @property
    def incomplete(self) -> tuple[Window, ...]:
        """Windows with an end missing."""
        return tuple(w for w in self._windows if not w.complete)
