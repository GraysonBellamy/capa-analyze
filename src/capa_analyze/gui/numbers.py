"""Numbers typed into the app's forms: one rule everywhere.

A point is the decimal mark. Readings are separated by spaces, semicolons or a
comma followed by a space. A comma between two digits (``17,47``) could be a
decimal comma or two readings, so it is refused rather than guessed.

A reading is shown with every digit it has (``17.47692``); the mean of repeat
readings with one decimal more than the finest of them (``17.15`` for 17.1 and
17.2).
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from decimal import Decimal

_DECIMAL_COMMA = re.compile(r"\d,\d")
_SEPARATORS = re.compile(r"[\s,;]+")

DECIMAL_COMMA_MESSAGE = "Use a point for decimals (17.47, not 17,47)."


def parse_number(text: str) -> float:
    """One number, with a point for decimals.

    Raises:
        ValueError: The text is not a number, or uses a decimal comma.
    """
    text = text.strip()
    if _DECIMAL_COMMA.search(text):
        raise ValueError(DECIMAL_COMMA_MESSAGE)
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"{text or 'An empty box'} is not a number.") from None
    if not math.isfinite(value):
        raise ValueError(f"{text} is not a number.")
    return value


def parse_readings(text: str) -> tuple[float, ...]:
    """Readings separated by spaces, semicolons or ", ".

    Raises:
        ValueError: Something is not a number, a comma sits between two digits,
            or there is no reading.
    """
    if _DECIMAL_COMMA.search(text):
        raise ValueError(DECIMAL_COMMA_MESSAGE + " Put spaces between readings.")
    parts = [p for p in _SEPARATORS.split(text) if p]
    if not parts:
        raise ValueError("Type at least one reading.")
    return tuple(parse_number(p) for p in parts)


def reading_text(value: float) -> str:
    """A reading with every digit it has, and no ``.0`` on a whole number: ``17.47692``, ``35``."""
    text = repr(float(value))
    return text.removesuffix(".0")


def _decimals(value: float) -> int:
    exponent = Decimal(reading_text(value)).as_tuple().exponent
    return max(-exponent, 0) if isinstance(exponent, int) else 0


def mean_text(readings: Sequence[float]) -> str:
    """The mean of repeat readings, to one decimal more than the finest reading, without
    trailing zeros: ``17.15`` for 17.1 and 17.2, ``69.1`` for 69.0 and 69.2."""
    mean = math.fsum(readings) / len(readings)
    places = max(_decimals(r) for r in readings) + 1
    return f"{mean:.{places}f}".rstrip("0").rstrip(".")


def describe_readings(readings: tuple[float, ...], unit: str = "") -> str:
    """What was understood, in words: ``"2 readings: 17.1, 17.2 g; mean 17.15 g"``."""
    suffix = f" {unit}" if unit else ""
    values = ", ".join(reading_text(v) for v in readings)
    if len(readings) == 1:
        return f"1 reading: {values}{suffix}"
    return f"{len(readings)} readings: {values}{suffix}; mean {mean_text(readings)}{suffix}"


__all__ = [
    "DECIMAL_COMMA_MESSAGE",
    "describe_readings",
    "mean_text",
    "parse_number",
    "parse_readings",
    "reading_text",
]
