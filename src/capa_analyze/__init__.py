"""capa-analyze: analysis of CAPA run bundles.

The top-level package stays thin. It exposes ``__version__`` and imports no
subpackage, so ``import capa_analyze`` is cheap. The supported public surface
is ``capa_analyze.api``.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("capa-analyze")
except PackageNotFoundError:  # a source tree that was never installed
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
