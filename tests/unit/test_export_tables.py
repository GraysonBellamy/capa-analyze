"""The exported tables: the old CSV columns stay first and unchanged, and the reference lists every column."""

from __future__ import annotations

from pathlib import Path

from capa_analyze.export.tables import (
    AVERAGE,
    AVERAGED_HEADER,
    BALANCE,
    IR_FRAMES,
    LEGACY_HEADER,
    RESULTS,
)

REFERENCE = Path(__file__).parents[2] / "docs" / "reference" / "uncertainty-fields.md"


def test_the_columns_the_research_code_reads_are_pinned() -> None:
    assert LEGACY_HEADER == (
        "Time (s)",
        "Mass (g)",
        "MLR (kg/m2/s)",
        "MLR SE (kg/m2/s)",
        "TC back 1 (K)",
        "Inner Wall Temperature (K)",
        "Outer Wall Temperature (K)",
        "Heater Temperature (K)",
        "TC back 1 sigma (K)",
        "TC sigma shared (K)",
        "TC sigma emis-ind (K)",
        "TC sigma spatial (K)",
        "TC sigma reflected (K)",
        "TC sigma naive (K)",
        "TC sigma camera (K)",
        "TC beyond eps lookup",
        "TC ambient unmeasured",
        "TC attached fraction",
    )
    assert AVERAGED_HEADER == (
        "Time (s)",
        "Mass (g)",
        "Mass (g) SE",
        "MLR (kg/m2/s)",
        "MLR (kg/m2/s) SE",
        "TC back 1 (K)",
        "TC back 1 (K) SE",
        "TC sigma_T mean (K)",
        "TC back 1 (K) combined SE",
        "TC n replicates",
    )


def test_names_are_unique_and_explained() -> None:
    for table in (RESULTS, BALANCE, IR_FRAMES, AVERAGE):
        names = [c.name for c in table.columns]
        assert len(names) == len(set(names)), table.key
        assert all(c.meaning.endswith(".") for c in table.columns), table.key


def test_reference_lists_every_exported_column() -> None:
    text = REFERENCE.read_text(encoding="utf-8")
    for table in (RESULTS, BALANCE, IR_FRAMES, AVERAGE):
        for column in table.columns:
            assert f"| {column.name} | `{column.source}` |" in text, column.name
