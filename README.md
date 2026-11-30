# capa-analyze

**Analysis of CAPA run bundles.** capa-analyze reads the run bundles recorded by
[capa](https://github.com/GraysonBellamy/capa), the control and data-acquisition
application for the Controlled Atmosphere Pyrolysis Apparatus, and turns them
into mass, mass loss rate and back-face temperature curves with uncertainty.

One processing engine sits behind three ways in:

- **CAPA Analyzer**, a desktop application for lab members who do not code;
- the `capa-analyze` command line, for batches and scripts;
- the `capa_analyze` Python package, for notebooks and other programs.

## Status

The first release is still being prepared. The bundle and IR readers, mass
and mass loss rate, IR temperature with its uncertainty, groups and averages,
exports and packed IR files work in CAPA Analyzer, the command line and the
Python package. The calibration workflows run on the command line only;
CAPA Analyzer adds the instrument entries they write.

| Read this | For |
|---|---|
| [Install on a lab PC](docs/installation.md) | installing CAPA Analyzer on a lab PC |
| [Command line](docs/command-line/index.md) | processing and averaging many runs, and scripts |
| [Changelog](CHANGELOG.md) | what has changed |
| [Developer guide](docs/developer/index.md) | setup, checks, where code goes |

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

## Install for development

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

Lab PCs get a per-user install from a locked set of wheels; see
[Install on a lab PC](docs/installation.md) and, for building that folder,
the [developer guide](docs/developer/index.md#the-install-folder-for-lab-pcs).

## Relation to other repositories

- [capa](https://github.com/GraysonBellamy/capa) records the bundles this
  package reads. capa-analyze does not import it.
- capa-tools is the earlier analysis package for TDMS and `.seq` data. It stays
  frozen for those older runs. capa-analyze supersedes it for bundles.
- [psplines](https://github.com/graysonbellamy/psplines) provides the P-spline
  smoothing.

## License

[MIT](LICENSE).
