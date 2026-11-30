"""One BLAS thread while a run is processed.

Production ran with ``OPENBLAS_NUM_THREADS=1``, and capa-analyze's worker
processes set the same before numpy loads. Processing in the caller's own
process (``process`` with one job, the Python API, a notebook) would otherwise
use every core for BLAS, and some results depend on the thread count: the
ellipse fit of the region detector moves. With one thread
a run gives the same numbers from every entry point.

On macOS numpy and scipy use Apple's Accelerate, which threadpoolctl can neither
see nor limit. The worker processes set ``VECLIB_MAXIMUM_THREADS=1`` instead;
processing in the caller's own process runs Accelerate with its own thread count.
"""

from __future__ import annotations

import functools
from collections.abc import Callable

from threadpoolctl import threadpool_limits


def one_blas_thread[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    """Run ``fn`` with BLAS limited to one thread, restoring the limit after."""

    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        with threadpool_limits(limits=1, user_api="blas"):
            return fn(*args, **kwargs)

    return wrapper
