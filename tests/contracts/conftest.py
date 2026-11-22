"""Real bundles for contract tests.

Set ``CAPA_ANALYZE_DATA`` to a folder holding real bundles. Without it every
test here is skipped. Real data never goes in the repository.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

RO70 = "2026-11-09_154440_OX25_RO-70"


def _data() -> Path | None:
    value = os.environ.get("CAPA_ANALYZE_DATA")
    return Path(value) if value else None


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if "tests/contracts" in item.nodeid.replace("\\", "/"):
            item.add_marker(pytest.mark.contracts)
            if _data() is None:
                item.add_marker(pytest.mark.skip(reason="CAPA_ANALYZE_DATA is not set"))


@pytest.fixture(scope="session")
def ro70() -> Path:
    """The RO-70 bundle folder under ``CAPA_ANALYZE_DATA``."""
    data = _data()
    if data is None:
        pytest.skip("CAPA_ANALYZE_DATA is not set")
    found = [p for p in data.rglob(RO70) if (p / "manifest.json").is_file()]
    if not found:
        pytest.skip(f"{RO70} is not under {data}")
    return found[0]
