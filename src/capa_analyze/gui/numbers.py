"""Numbers typed into the app's forms: one rule everywhere.

A point is the decimal mark. Readings are separated by spaces, semicolons or a
comma followed by a space. A comma between two digits (``17,47``) could be a
decimal comma or two readings, so it is refused rather than guessed.
"""

from __future__ import annotations

import math
import re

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


def describe_readings(readings: tuple[float, ...], unit: str = "") -> str:
    """What was understood, in words: ``"2 readings: 17.1, 17.2 g; mean 17.15 g"``."""
    suffix = f" {unit}" if unit else ""
    values = ", ".join(f"{v:g}" for v in readings)
    if len(readings) == 1:
        return f"1 reading: {values}{suffix}"
    mean = sum(readings) / len(readings)
    return f"{len(readings)} readings: {values}{suffix}; mean {mean:.6g}{suffix}"


__all__ = [
    "DECIMAL_COMMA_MESSAGE",
    "describe_readings",
    "parse_number",
    "parse_readings",
]
