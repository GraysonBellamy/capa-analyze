#!/usr/bin/env bash
# Build the locked set of Windows wheels for the lab-PC install.
#
# Run from the repository root on a machine with uv and internet access:
#
#     tools/installer/build-wheelhouse.sh [OUT_DIR]
#
# OUT_DIR (default dist/lab-install) must be new, empty, or an earlier build;
# any other folder is refused, never deleted. It then holds everything the lab
# PC needs:
#   wheels/                    capa-analyze and every dependency, win_amd64, Python 3.13
#   constraints.txt            the exact versions, from uv.lock
#   SHA256SUMS.txt             hash of every wheel, checked before installing
#   install-capa-analyze.ps1   the per-user install script
#
# The Windows list is resolved with uv for the Windows platform and pinned to
# uv.lock, so platform-only dependencies (colorama on Windows) are included
# even when this runs on Linux.
set -euo pipefail

PY_VERSION="${PY_VERSION:-3.13}"
OUT="${1:-dist/lab-install}"
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
ABI="cp${PY_VERSION/./}"

# Marks a folder this script built, so a later build may replace it.
MARKER=".capa-analyze-lab-install"

cd "$ROOT"
# Replace only a folder this script built before. Anything else (a USB stick,
# the lab share, a folder with other files) is left alone.
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT")" ] && [ ! -f "$OUT/$MARKER" ]; then
    echo "Stopped: $OUT is not empty and is not an earlier build of the install folder." >&2
    echo "Nothing was deleted. Give a new or empty folder, or remove that one yourself." >&2
    exit 1
fi
rm -rf "$OUT"
mkdir -p "$OUT/wheels"
touch "$OUT/$MARKER"

echo "Building the capa-analyze wheel"
uv build --wheel --out-dir "$OUT/wheels"

echo "Resolving the Windows dependency set from uv.lock"
uv export --frozen --no-dev --no-emit-project --extra app --no-hashes \
    --format requirements.txt --quiet >"$OUT/lock.txt"
uv pip compile pyproject.toml --extra app \
    --python-platform x86_64-pc-windows-msvc --python-version "$PY_VERSION" \
    --constraint "$OUT/lock.txt" --generate-hashes --no-header --no-annotate --quiet \
    --output-file "$OUT/requirements-windows.txt"
grep -E '^[A-Za-z0-9._-]+==' "$OUT/requirements-windows.txt" | sed 's/ \\$//' >"$OUT/constraints.txt"

echo "Downloading Windows wheels"
uvx --from "pip>=25" pip download --no-deps --require-hashes --only-binary=:all: \
    --platform win_amd64 --python-version "$PY_VERSION" --implementation cp \
    --abi "$ABI" --abi abi3 --abi none \
    -r "$OUT/requirements-windows.txt" -d "$OUT/wheels"

(cd "$OUT/wheels" && sha256sum -- *.whl >../SHA256SUMS.txt)
cp "$HERE/install-capa-analyze.ps1" "$OUT/"
rm -f "$OUT/lock.txt"

count=$(ls "$OUT/wheels" | wc -l)
size=$(du -sh "$OUT/wheels" | cut -f1)
echo "Done: $count wheels ($size) in $OUT"
echo "Copy the whole folder to the lab PC and run install-capa-analyze.ps1 there."
