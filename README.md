# capa-analyze

**Documentation:** <https://analyze.graysonbellamy.dev/>

**Analysis of CAPA run bundles.** capa-analyze reads the run bundles recorded by
[capa](https://github.com/GraysonBellamy/capa), the control and data-acquisition
application for the Controlled Atmosphere Pyrolysis Apparatus, and turns them
into mass, mass loss rate and back-face temperature curves with uncertainty.

One processing engine sits behind three ways in:

- **CAPA Analyzer**, a desktop application for lab members who do not code;
- the `capa-analyze` command line, for batches and scripts;
- the `capa_analyze` Python package, for notebooks and other programs.

## Install

On Windows, open PowerShell (not as administrator) and paste this line:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/GraysonBellamy/capa-analyze/main/tools/installer/install-capa-analyze.ps1 | iex"
```

When it says **Done**, CAPA Analyzer is on the desktop and in the Start menu.
No administrator rights are needed. On macOS 15 or newer, or Linux:

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
uv tool install --python 3.13 "capa-analyze[app]"
capa-analyzer
```

[Install](https://github.com/GraysonBellamy/capa-analyze/blob/main/docs/installation.md) says what success looks like, what to do
if the install stops, how to upgrade, and how to install a lab PC without
internet.

## Learn to use it

| Read this | For |
|---|---|
| [Your first run](https://github.com/GraysonBellamy/capa-analyze/blob/main/docs/using/first-run.md) | where to get a run, then from opening it to exporting its results in CAPA Analyzer, step by step |
| [Words used](https://github.com/GraysonBellamy/capa-analyze/blob/main/docs/using/words.md) | run, project, result, finding and the other words on the screen |
| [Command line](https://github.com/GraysonBellamy/capa-analyze/blob/main/docs/command-line/index.md) | processing and averaging many runs, and scripts |
| [Reference](https://github.com/GraysonBellamy/capa-analyze/blob/main/docs/reference/index.md) | what each finding means, every output column, filters, the specimen database |
| [Changelog](https://github.com/GraysonBellamy/capa-analyze/blob/main/CHANGELOG.md) | what has changed |

Questions, problems and ideas: [open an issue](https://github.com/GraysonBellamy/capa-analyze/issues).

## Status

Pre-alpha and in early use in the lab: it works, and it still changes often.
The bundle and IR readers, mass and mass loss rate, IR temperature with its
uncertainty, groups and averages, exports and packed IR files work in CAPA
Analyzer, the command line and the Python package. The calibration workflows
run on the command line only; CAPA Analyzer adds the instrument entries they
write.

## What it does

- Open a sealed run bundle without changing it, and report its health.
- Find the exposure window, tare the balance, smooth the mass record with
  P-splines and report mass loss rate with its uncertainty.
- Read IR frames straight from the recorded `.csq` file, with no vendor SDK.
- Let the user draw the region of interest on the image, choose which of its
  pixels count with filters, and solve for back-face temperature through the mirror
  with a temperature-dependent emissivity and a full uncertainty budget.
- Keep every accepted result as a complete revision with the exact settings
  that produced it.
- Average replicates and export to CSV, Excel, Parquet, figures and reports.
- Pack IR files losslessly to about a quarter of their size.

## Develop

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12 or 3.13, on Windows,
Linux or macOS 15 or newer.

```sh
git clone https://github.com/GraysonBellamy/capa-analyze
cd capa-analyze
uv sync --group dev --extra gui
uv run capa-analyze doctor
uv run capa-analyze gui
```

The checks that CI runs:

```sh
uv run ruff format --check
uv run ruff check
uv run lint-imports
uv run mypy
uv run pytest
```

The [developer guide](https://github.com/GraysonBellamy/capa-analyze/blob/main/docs/developer/index.md) has the rest: where code
goes, the layer rules, tests, and releases. See also
[CONTRIBUTING](https://github.com/GraysonBellamy/capa-analyze/blob/main/CONTRIBUTING.md).

## Relation to other repositories

- [capa](https://github.com/GraysonBellamy/capa) records the bundles this
  package reads. capa-analyze does not import it.
- capa-tools is the earlier analysis package for TDMS and `.seq` data. It stays
  frozen for those older runs. capa-analyze supersedes it for bundles.
- [psplines](https://github.com/graysonbellamy/psplines) provides the P-spline
  smoothing.

## License

[MIT](https://github.com/GraysonBellamy/capa-analyze/blob/main/LICENSE).
