"""Channels from ``scalars.parquet`` (long layout).

One row per sample: ``t_mono_ns``, ``channel``, ``value``, ``unit``,
``status`` and more. A channel must have one unit; a channel with two is
reported rather than guessed. ``status`` is kept as recorded. On the balance,
``settling`` is the usual state (96.6 % of RO-70's rows) and is not an error.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from capa_analyze.bundle.layout import unreadable
from capa_analyze.core.errors import BundleError
from capa_analyze.core.series import Series
from capa_analyze.core.time import NS_PER_S


@dataclass(frozen=True, slots=True)
class ChannelInfo:
    """Summary of one recorded channel.

    Attributes:
        name: Channel name, such as ``"balance.mass"``.
        unit: Unit as recorded.
        rows: Number of samples.
        first_ns: Run time of the first sample.
        last_ns: Run time of the last sample.
        statuses: Distinct status values, sorted.
    """

    name: str
    unit: str
    rows: int
    first_ns: int
    last_ns: int
    statuses: tuple[str, ...]

    @property
    def rate_hz(self) -> float | None:
        """Mean sample rate, or None with fewer than two samples."""
        if self.rows < 2 or self.last_ns <= self.first_ns:
            return None
        return (self.rows - 1) * NS_PER_S / (self.last_ns - self.first_ns)


def list_channels(path: Path) -> tuple[ChannelInfo, ...]:
    """Every channel in a long-layout scalars file, sorted by name.

    Raises:
        BundleError: A channel has more than one unit, or the file cannot be read.
    """
    try:
        summary = (
            pl.scan_parquet(path)
            .select(
                pl.col("channel").cast(pl.String),
                pl.col("unit").cast(pl.String),
                pl.col("status").cast(pl.String).fill_null(""),
                "t_mono_ns",
            )
            .group_by("channel")
            .agg(
                pl.len().alias("rows"),
                pl.col("unit").unique().sort().alias("units"),
                pl.col("status").unique().sort().alias("statuses"),
                pl.col("t_mono_ns").min().alias("first"),
                pl.col("t_mono_ns").max().alias("last"),
            )
            .sort("channel")
            .collect()
        )
    except (pl.exceptions.PolarsError, OSError) as exc:
        raise unreadable(path, exc) from exc
    out = []
    for row in summary.iter_rows(named=True):
        units = [u for u in row["units"] if u is not None]
        if len(units) != 1:
            raise BundleError(f"channel {row['channel']!r} is recorded in units {units}")
        out.append(
            ChannelInfo(
                name=row["channel"],
                unit=units[0],
                rows=int(row["rows"]),
                first_ns=int(row["first"]),
                last_ns=int(row["last"]),
                statuses=tuple(s for s in row["statuses"] if s),
            )
        )
    return tuple(out)


def read_channel(path: Path, name: str) -> Series:
    """One channel as a :class:`Series`, in time order.

    Raises:
        KeyError: The file has no such channel.
        BundleError: The channel has more than one unit, or the file cannot be read.
    """
    try:
        frame = (
            pl.scan_parquet(path)
            .filter(pl.col("channel").cast(pl.String) == name)
            .select(
                "t_mono_ns",
                "value",
                pl.col("unit").cast(pl.String),
                pl.col("status").cast(pl.String).fill_null(""),
            )
            .sort("t_mono_ns", maintain_order=True)
            .collect()
        )
    except (pl.exceptions.PolarsError, OSError) as exc:
        raise unreadable(path, exc) from exc
    if frame.height == 0:
        raise KeyError(name)
    units = frame["unit"].unique().drop_nulls().to_list()
    if len(units) != 1:
        raise BundleError(f"channel {name!r} is recorded in units {units}")
    return Series(
        name=name,
        t_ns=frame["t_mono_ns"].to_numpy().astype(np.int64),
        values=frame["value"].cast(pl.Float64).fill_null(np.nan).to_numpy(),
        unit=units[0],
        status=np.asarray(frame["status"].to_list(), dtype=np.str_),
    )
