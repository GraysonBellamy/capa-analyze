#!/usr/bin/env bash
# Build the install folder for lab PCs: a locked set of Windows wheels and the
# per-user install script.
#
# Run from the repository root, on the release tag, on a machine with uv and
# internet access:
#
#     tools/installer/build-wheelhouse.sh [OUT_DIR]
#
# OUT_DIR defaults to dist/capa-analyze-<version>-lab-install. It must be new,
# empty, or an earlier build; any other folder is refused, never deleted. It
# then holds everything the lab PC needs:
#   Install CAPA Analyzer.cmd  what the lab member double-clicks
#   README.txt                 what the folder is and how to install
#   install-capa-analyze.ps1   the per-user install script
#   wheels/                    capa-analyze and every dependency, win_amd64
#   constraints.txt            the exact versions, from uv.lock
#   SHA256SUMS.txt             hash of every wheel, checked before installing
#   python-version.txt         the Python the wheels are for
#   extras.txt                 the extras the install script installs
#
# EXTRAS (default "app") adds extras, comma-separated: EXTRAS=app,jpegls for a
# folder that also reads Atlas-compressed IR files. PY_VERSION (default 3.13)
# picks the Python.
#
# The Windows list is resolved with uv for the Windows platform and pinned to
# uv.lock, so platform-only dependencies (colorama on Windows) are included
# even when this runs on Linux.
set -euo pipefail

PY_VERSION="${PY_VERSION:-3.13}"
EXTRAS="${EXTRAS:-app}"
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
ABI="cp${PY_VERSION/./}"

# Marks a folder this script built, so a later build may replace it.
MARKER=".capa-analyze-lab-install"

extra_args=()
IFS=',' read -ra extra_list <<<"$EXTRAS"
for extra in "${extra_list[@]}"; do
    extra_args+=(--extra "$extra")
done

cd "$ROOT"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

echo "Building the capa-analyze wheel"
uv build --wheel --out-dir "$STAGE"
WHEEL="$(ls "$STAGE"/capa_analyze-*.whl)"
VERSION="$(basename "$WHEEL" | cut -d- -f2)"
OUT="${1:-dist/capa-analyze-$VERSION-lab-install}"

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
mv "$WHEEL" "$OUT/wheels/"

echo "Resolving the Windows dependency set from uv.lock"
# --output-file, not a redirect: with FORCE_COLOR set, uv colours its stdout.
uv export --frozen --no-dev --no-emit-project "${extra_args[@]}" --no-hashes \
    --format requirements.txt --quiet --output-file "$STAGE/lock.txt"
uv pip compile pyproject.toml "${extra_args[@]}" \
    --python-platform x86_64-pc-windows-msvc --python-version "$PY_VERSION" \
    --constraint "$STAGE/lock.txt" --generate-hashes --no-header --no-annotate --quiet \
    --output-file "$OUT/requirements-windows.txt"
grep -E '^[A-Za-z0-9._-]+==' "$OUT/requirements-windows.txt" | sed 's/ \\$//' >"$OUT/constraints.txt"

echo "Downloading Windows wheels"
uvx --from "pip>=25" pip download --no-deps --require-hashes --only-binary=:all: \
    --platform win_amd64 --python-version "$PY_VERSION" --implementation cp \
    --abi "$ABI" --abi abi3 --abi none \
    -r "$OUT/requirements-windows.txt" -d "$OUT/wheels"

(cd "$OUT/wheels" && sha256sum -- *.whl >../SHA256SUMS.txt)
cp "$HERE/install-capa-analyze.ps1" "$OUT/"
echo "$PY_VERSION" >"$OUT/python-version.txt"
echo "$EXTRAS" >"$OUT/extras.txt"

# Windows files get Windows line endings, so Notepad and cmd.exe read them as meant.
sed -e "s/@VERSION@/$VERSION/" -e "s/@PYTHON@/$PY_VERSION/" -e 's/$/\r/' \
    "$HERE/lab-install-readme.txt" >"$OUT/README.txt"
printf '%s\r\n' \
    '@echo off' \
    'rem Install CAPA Analyzer for the person signed in. No administrator rights are needed.' \
    'powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install-capa-analyze.ps1"' \
    'echo.' \
    'pause' >"$OUT/Install CAPA Analyzer.cmd"

count=$(ls "$OUT/wheels" | wc -l)
size=$(du -sh "$OUT/wheels" | cut -f1)
echo "Done: $count wheels ($size) in $OUT"
echo "Copy the whole folder to the lab PC, or to the lab share. There, double-click Install CAPA Analyzer.cmd."
