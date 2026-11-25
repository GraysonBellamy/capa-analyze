"""Names fixed by the bundle format, and safe path resolution.

Everything else is found through the manifest. A path from the manifest must
stay inside the bundle; one that points outside is refused.
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath

from capa_analyze.core.errors import BundleError

MANIFEST = "manifest.json"
SEAL = "manifest.sha256"
EVENTS = "events.sqlite"
CONFIG = "config.toml"
REPACK = "repack.json"


def enclosing_bundle(path: Path) -> Path | None:
    """The bundle folder that is or contains ``path``, or None.

    Used to refuse writing anything inside a bundle.
    """
    p = path.expanduser().absolute()
    for candidate in (p, *p.parents):
        manifest = candidate / MANIFEST
        if manifest.is_file():
            try:
                if "bundle_schema_version" in manifest.read_text(encoding="utf-8", errors="ignore"):
                    return candidate
            except OSError:
                return candidate
    return None


def refuse_inside_bundle(path: Path, what: str) -> None:
    """Raise when ``path`` lies inside a bundle.

    Raises:
        BundleError: It does; the message names the bundle.
    """
    bundle = enclosing_bundle(path)
    if bundle is not None:
        raise BundleError(
            f"{what} cannot go inside the run bundle {bundle}. Bundles are sealed records; "
            "choose a folder outside it."
        )


def resolve(root: Path, relative: str) -> Path:
    """The file a bundle-relative POSIX path names.

    Raises:
        BundleError: The path is absolute or leaves the bundle.
    """
    rel = PurePosixPath(relative.replace("\\", "/"))
    if rel.is_absolute() or ".." in rel.parts or (rel.parts and ":" in rel.parts[0]):
        raise BundleError(f"the manifest names a path outside the bundle: {relative!r}")
    return root.joinpath(*rel.parts)


def unreadable(path: Path, exc: Exception) -> BundleError:
    """The error for a data file in a bundle that cannot be read, such as a half-copied one."""
    text = str(exc).strip()
    detail = text.splitlines()[0] if text else type(exc).__name__
    return BundleError(
        f"{path.name} in {path.parent.name} cannot be read ({detail}). The file may be "
        "incomplete, for example from an interrupted copy. Check the run with "
        "capa-analyze verify, and copy it again from the rig if it fails."
    )
