"""The full-size recovery set of the cavity's image model.

Made-up images with known radiances, at twice the fit's resolution, run through
the extraction as a run's images are, and compared case by case with the values
the image model gave for them when it was validated: the blur, slant, bore and
face cases on the slug and on a wood coupon, and the corner cases, whose wall and
ring underside are the wall model's own. About an hour on 16 cores (longer on a
busy machine), so it runs only with ``CAPA_ANALYZE_RECOVERY=1``;
``CAPA_ANALYZE_RECOVERY_WORKERS`` sets the processes (default 16).
"""

from __future__ import annotations

import os

import pytest


def enabled() -> bool:
    return os.environ.get("CAPA_ANALYZE_RECOVERY") == "1"


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if "tests/recovery" in item.nodeid.replace("\\", "/") and not enabled():
            item.add_marker(pytest.mark.skip(reason="CAPA_ANALYZE_RECOVERY is not 1"))
