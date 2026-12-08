---
description: Developer guide for capa-analyze. Setup, the five checks, where code goes, the layer rules, tests and releases.
---

# Developer guide

This page is the working manual: how to set up, what must pass, and where a piece of code belongs.

## The ideas the design rests on

1. Sealed bundle content is never changed. Results live in a separate project
   folder.
2. A recipe file describes the processing. The application edits it and the
   command line runs it.
3. Every accepted result is a complete, immutable revision that keeps the
   exact settings that made it.
4. Only the expensive products are cached: the mass fit, the per-frame IR
   signal table, the IR solution, and the cavity bands' fit and series.
5. Numerical methods are pure functions with no file access.
6. Apparatus facts such as calibrations are dated data, not code defaults.
7. IR frames are read straight from the recorded file, with no vendor SDK.

Defaults reproduce the current production pipeline. A change of method is
always a separate, named option.

## Install from a checkout

Requires [uv](https://docs.astral.sh/uv/). uv fetches a suitable Python
(3.12 or 3.13) if the machine has none. It runs on Windows, Linux and macOS 15
or newer (the locked OpenCV is built for no older macOS). The install
script that adds the shortcuts is for Windows only.

```sh
git clone https://github.com/GraysonBellamy/capa-analyze
cd capa-analyze
uv sync --group dev --extra gui
uv run pre-commit install
uv run capa-analyze doctor
uv run capa-analyze gui
```

The development groups include the GUI, video and Excel packages, so every
test runs. The hook runs on every commit: formatting, lint, the layer rules
and mypy, the same as CI. Only the tests are left for you to run.

`doctor` prints the version, the Python in use and which optional features
are installed. `gui` opens the CAPA Analyzer window; `gui <bundle>` opens it on
a run. In a checkout every command of the [command line](../command-line/index.md)
starts with `uv run`.

Add `--group docs` to build this site locally with `uv run zensical serve`.

### Optional features

| Extra | Adds | Install |
|---|---|---|
| `gui` | the desktop application and the visible video (PyAV) | `capa-analyze[gui]` |
| `excel` | Excel export and the workbook importer | `capa-analyze[excel]` |
| `plots` | figures (PDF, PNG) and reports | `capa-analyze[plots]` |
| `jpegls` | reading IR files recorded with Atlas compression on (raw counts only until such a recording has been qualified) | `capa-analyze[jpegls]` |
| `app` | gui + plots + excel: what the installer puts on a PC | `capa-analyze[app]` |

### Without the desktop application

The command line and the Python package work without Qt. `--no-dev` leaves
out the development tools, which include Qt for the GUI tests:

```sh
uv sync --no-dev
uv run --no-dev capa-analyze doctor
```

`doctor` then reports the `gui` feature as not installed and names the command
that adds it.

## The five checks

CI runs these on every push and pull request. Run them before pushing.

```sh
uv run ruff format          # formatting
uv run ruff check           # lint
uv run lint-imports         # layer rules
uv run mypy                 # strict types, source and tests
uv run pytest               # tests; GUI tests run offscreen
```

A change is done when all five pass, it has tests, the docs that describe it
are updated, and the changelog has a line under **Unreleased**.

## Where code goes

| You are writing | It goes in | It may import |
|---|---|---|
| a time, unit, series, window, geometry or QA type | `core` | nothing from the package |
| anything that reads a bundle | `bundle` | `core` |
| IR file parsing, frame sources, packing | `ir` | `core` |
| a calculation on arrays | `methods` | `core` |
| calibration and apparatus data handling | `instrument` | `core` |
| specimen records | `specimens` | `core` |
| a publication figure | `plotting` | `core` |
| recipe models, processing stages, revisions | `pipeline` | layers below |
| project folders, run lists, override files | `project` | `pipeline` and below |
| an output file format | `export` | `pipeline`, `plotting` and below |
| sessions, jobs, settings, capabilities | `app` | everything below |
| a widget, view-model or workspace | `gui` | `app` and below |
| a command | `cli` | `app` and below; `gui` only to start it |
| a name scripts may rely on | `api` | `app` and below |
| a helper for tests, such as the synthetic bundle writer | `testing` | anything below `cli` |

The table is enforced. `pyproject.toml` holds two import-linter contracts:
the layers above, and "Qt appears only in the GUI". If a change seems to need
an import the contracts forbid, the code is probably in the wrong package.
Change a contract only with the reason stated in the pull request.

A package's folder holds only what has been written. Add modules as their
first code arrives; do not create empty placeholders.

## Rules for numerical code

- Functions in `methods` take arrays and typed parameters and return arrays.
  No file access, no global state, no logging that changes behaviour.
- Arrays inside `methods` are SI with kelvin. Each docstring states the units
  of every argument and return value. Conversion happens at the boundaries
  (reading, display, export).
- One implementation of each equation. Before writing a formula, search for it.
- A default must reproduce the current production pipeline: the lab's earlier
  analysis, the research repository's scripts and capa-tools. Code and tests
  call it production. A different method is a new recipe option, off by
  default.
- Random numbers take a seed from the recipe. Results are repeatable.

## Rules for bundles

- Never write inside a bundle directory, except through `bundle.addenda` (additions after the
  run) and the IR pack. Tests that open a bundle check this.
- Open SQLite files with `mode=ro&immutable=1`.
- Take file paths from the manifest, not from fixed names.
- `t_mono_ns` is run-relative. Never subtract `started_mono_ns_anchor` from it.

## Tests

```
tests/
├── unit/         fast tests of one module on synthetic input
├── gui/          pytest-qt tests, offscreen
├── integration/  several layers together on a synthetic bundle
├── contracts/    comparisons against the current pipeline on real bundles
└── recovery/     the cavity image model on made-up images at full size
```

- Every test under `tests/contracts` is marked `contracts` by its
  `conftest.py` and needs the environment variable `CAPA_ANALYZE_DATA` to point
  at a folder of real bundles. They are skipped without it, so CI does not run
  them. Run them locally with `CAPA_ANALYZE_DATA=... uv run pytest -m contracts`.
  The mass contracts also read production outputs from
  `CAPA_ANALYZE_PRODUCTION` (default: `charts/capa` of the research repo, found
  from `CAPA_ANALYZE_DATA`), and production's saved posterior draws and the
  Bayesian refit from `CAPA_ANALYZE_REFERENCE`; tests needing one
  are skipped without it.
  The RO-70 session test reads the whole 15 GB IR file once (about a minute on
  a local SSD).
  The IR contracts (`test_ir_contracts.py`) process each of the 8 runs with
  the defaults and the run's band table from the research repo: two passes
  over the IR file and the 800-draw Monte Carlo, several minutes per run.
  Production removed cold holes and capa-analyze does not, so they
  compare the frames where production found none, and bound the rest.
  `CAPA_ANALYZE_CONTRACT_CACHE` names a folder that keeps their keyed products
  between sessions, so a second run takes seconds; `CAPA_ANALYZE_IR_THREADS`
  sets the threads (default 4). Ask before running all 8 on a shared machine.
  The group contracts (`test_group_contracts.py`) average production's own
  per-run files of the five bundle-era groups (byte for byte against
  `averaged.csv`, in about a second) and the 8 contract runs processed as the
  IR contracts do (end to end, seconds with the contract cache).
  The storage contracts (`test_storage_contracts.py`) compare RO-70's packed
  copy, when `ir pack` has made one, with the original frame by frame and
  rebuild it against the seal (about 1.5 min); with
  `CAPA_ANALYZE_PACK_ALL=1` and `CAPA_ANALYZE_PACK_DIR` (not a RAM disk) they
  pack every local IR file there, check it and delete it, one at a time
  (about 2 min per file). The calibration contracts
  (`test_calibration_contracts.py`) refit production's October 2026
  blackbody extraction from capa-tools (beside the research repo, or
  `CAPA_ANALYZE_CAPA_TOOLS`) and its MDH_5 emissivity rows from the research
  repo's `charts/capa/mdh5` (seconds).
  The cavity contracts (`test_cavity_contracts.py`) trace the cavity's view
  factors with the research's own dimensions and compare them with its
  receiver rows and DF-72's band-table weights (seconds).
- The recovery set (`tests/recovery`) draws made-up images of the cavity
  round the face at twice the fit's resolution, with one thing in each case
  that the extraction does not know about (the blur, the slant, a tapered
  bore, a face dimmer at its edge, the anchor's edge; and corner cases whose
  wall and ring underside are the wall model's own, drawn as the camera might
  see them), and fits them at full size twice. With the fit's ties, every
  fitted temperature within 1 K and the opening within 0.02 px of the values
  this code gives (`expected_tied.json`, made from a run of the set: make them
  again only for a change meant to move them, and say why in the commit), and
  the slug and wood cases against what was drawn. With the scripts' rule for a
  term (`methods.cavity.fit.SCRIPTS`), the same against the values the image
  model gave when it was validated. It takes about an hour on 20 cores (longer
  on a busy machine), so it runs only with `CAPA_ANALYZE_RECOVERY=1`;
  `CAPA_ANALYZE_RECOVERY_WORKERS` sets the processes (default 16). The fast unit tests fit smaller versions of the same
  images in CI.
- Tests that open a bundle compare it before and after with
  `capa_analyze.testing.snapshot`.
- Jobs in integration and GUI tests run in real worker processes.
- Real bundles are 20 GB each and never go in git. Small synthetic bundles
  come from `capa_analyze.testing`.
- GUI tests construct widgets through `qtbot` and never open a real display.

## Style

- Google-style docstrings. The API reference is generated from them.
- Comments say why, not what. No dates and no change history in comments;
  history belongs in the changelog.
- Messages to users are plain words and name the remedy.
- Line length 100. ruff formats.

## Dependencies

A dependency enters `pyproject.toml` with the first code that uses it:

```sh
uv add "h5py>=3.12"                     # core
uv add --optional gui "av>=13"          # an extra
uv add --group test "hypothesis>=6"     # a development group
```

An optional feature gets an extra, a row in
`src/capa_analyze/app/capabilities.py` and a clear message when it is missing.
Commit `uv.lock` with the change; CI installs with the lock frozen.

## Releases

Versions come from git tags through hatch-vcs. There is no version number to
edit.

1. Move the **Unreleased** entries in `CHANGELOG.md` under the new version.
2. Tag: `git tag -a v0.1.0 -m "v0.1.0"` and push the tag.
3. Publish a GitHub release for the tag. The
   [release workflow](https://github.com/GraysonBellamy/capa-analyze/blob/main/.github/workflows/release.yml)
   builds the wheel and sdist, checks them, attaches them to the release and
   publishes them to [PyPI](https://pypi.org/project/capa-analyze/). The
   Windows install line and `uv tool upgrade` then install that version.
4. If a lab PC has no internet, build the install folder (below) and put it
   on the lab share.

An install from PyPI takes the newest dependencies that fit `pyproject.toml`.
The install folder pins them to `uv.lock`.

### The install folder for lab PCs

Lab members install from a folder that holds capa-analyze and every
dependency as Windows wheels pinned to `uv.lock`, their hashes, the install
script, a double-click launcher and a read-me. Build it on a machine with uv
and internet, from the release tag so the wheel has a clean version number:

```sh
git checkout v0.1.0
tools/installer/build-wheelhouse.sh    # writes dist/capa-analyze-0.1.0-lab-install
```

The build refuses a folder that is not empty and is not an earlier build, so
it never deletes anything else. `EXTRAS=app,jpegls` before the command builds
a folder that also reads Atlas-compressed IR files. A lab member then follows
[Install](../installation.md#from-an-install-folder).

The [installer workflow](https://github.com/GraysonBellamy/capa-analyze/blob/main/.github/workflows/installer.yml)
runs the install script on Windows, from an install folder and as from the
web, on every pull request that changes it. `CAPA_ANALYZE_INSTALL_FROM`, set
to a wheel's `file://` or `https://` URL, makes the script install that wheel
in place of the release on PyPI.

Two parts of the automation run only when a repository variable turns them
on:

| Variable | Turns on | Needs first |
|---|---|---|
| `DOCS_DEPLOY=true` | deploying this site to Cloudflare Pages on every push to `main` | a Pages project named `capa-analyze-docs` and the secrets `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID` |
| `PUBLISH_TO_PYPI=true` | publishing each release to PyPI | the project registered on PyPI with trusted publishing for this repository and a `pypi` environment |
