"""BLAS runs on one thread in the ellipse fit and in processing, whatever the caller set."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.optimize import minimize
from threadpoolctl import threadpool_info, threadpool_limits

from capa_analyze.methods.roi import detect
from capa_analyze.pipeline import process
from capa_analyze.pipeline.threads import one_blas_thread


def _blas_threads() -> set[int]:
    return {int(i["num_threads"]) for i in threadpool_info() if i["user_api"] == "blas"}


def _need_blas_control() -> None:
    if not _blas_threads():
        pytest.skip("threadpoolctl sees no BLAS it can limit (Accelerate on macOS)")


def _ring(shape: tuple[int, int] = (120, 160)) -> NDArray[np.bool_]:
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot((xx - w / 2) / 50.0, (yy - h / 2) / 40.0)
    ring: NDArray[np.bool_] = np.abs(r - 1.0) < 0.04
    return ring


def test_ellipse_fit_uses_one_blas_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    _need_blas_control()
    seen: list[set[int]] = []

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(_blas_threads())
        return minimize(*args, **kwargs)

    monkeypatch.setattr("capa_analyze.methods.roi.detect.minimize", spy)
    with threadpool_limits(limits=2, user_api="blas"):
        before = _blas_threads()
        detect.fit_inscribed_ellipse(_ring())
        after = _blas_threads()
    assert seen == [{1}]
    assert after == before


def test_one_blas_thread_wraps_processing() -> None:
    _need_blas_control()

    @one_blas_thread
    def probe(x: int) -> tuple[int, set[int]]:
        return x, _blas_threads()

    with threadpool_limits(limits=2, user_api="blas"):
        assert probe(3) == (3, {1})
    assert process.process_run.__wrapped__ is not None  # type: ignore[attr-defined]
