---
description: How to install capa-analyze on a lab PC, for development, or without the desktop application.
---

# Installation

## For development

Requires [uv](https://docs.astral.sh/uv/). uv fetches a suitable Python
(3.12 or 3.13) if the machine has none.

```sh
git clone https://github.com/GraysonBellamy/capa-analyze
cd capa-analyze
uv sync --group dev --extra gui
```

The development groups include the GUI, video and Excel packages, so every
test runs.

Check the install:

```sh
uv run capa-analyze doctor
uv run capa-analyze gui
```

`doctor` prints the version, the Python in use and which optional features
are installed. `gui` opens the CAPA Analyzer window; `gui <bundle>` opens it on
a run.

Look at a bundle from the command line:

```sh
uv run capa-analyze inspect <bundle>          # facts, channels, windows, IR frames, health
uv run capa-analyze inspect <bundle> --json   # the same for scripts
uv run capa-analyze verify <bundle>           # check the seal; --full also hashes the video
```

Neither command writes anything inside the bundle. `inspect` keeps the IR
frame index in your user cache folder so the next look is instant.

Process runs and export the results (results live in a project folder):

```sh
uv run capa-analyze specimens init ~/capa-specimens           # once: the lab's specimen database
uv run capa-analyze specimens import .../red_oak/specimens.toml
uv run capa-analyze specimens import .../red_oak/samples.xlsx --material "Red Oak"
uv run capa-analyze project init ~/capa-analysis                               # once: the folder results go in
uv run capa-analyze process <bundle> --project ~/capa-analysis                # fraction-table background
uv run capa-analyze inputs import-band-tables ~/capa-analysis <folder of .npz>  # one table per run
uv run capa-analyze process <bundle> --project ~/capa-analysis                # now with its band table
uv run capa-analyze export <bundle> --project ~/capa-analysis                 # results as Excel and CSV
```

## Optional features

| Extra | Adds | Install |
|---|---|---|
| `gui` | the desktop application and the visible video (PyAV) | `capa-analyze[gui]` |
| `excel` | Excel export and the workbook importer | `capa-analyze[excel]` |
| `plots` | figures (PDF, PNG) and reports | `capa-analyze[plots]` |
| `jpegls` | reading IR files recorded with Atlas compression on (raw counts only until such a recording has been qualified) | `capa-analyze[jpegls]` |
| `app` | gui + plots + excel: what a lab PC needs | `capa-analyze[app]` |

The first processing of a 45 min run reads its 15 GB IR file twice and runs
the 800-draw Monte Carlo for the temperature band: about 5 to 10 minutes on
4 threads and 1 GB of memory on a recent laptop. The job says so before
it starts; the IR overview, frame counts and IR solution are
stored and reused while their inputs are unchanged. The thread count is the
preference `ir_threads` (by default half the processors, at most 4).

## Without the desktop application

The command line and the Python package work without Qt. `--no-dev` leaves
out the development tools, which include Qt for the GUI tests:

```sh
uv sync --no-dev
uv run --no-dev capa-analyze doctor
```

`doctor` then reports the `gui` feature as not installed and names the command
that adds it.

## On lab PCs

A lab PC gets a per-user install: no administrator rights, a desktop
shortcut, and no network needed once installed.

On a development machine with uv and internet, build the install folder:

```sh
git tag -a v0.1.0 -m "v0.1.0"                     # so the wheel has a clean version number
tools/installer/build-wheelhouse.sh dist/lab-install
```

The folder holds capa-analyze and every dependency as Windows wheels pinned
to `uv.lock`, their hashes (`SHA256SUMS.txt`) and the install script. Copy it
to the lab PC, on a USB stick or the lab share.

On the lab PC, as the person who will use it (not "Run as administrator"),
open PowerShell and run:

```powershell
cd "C:\Users\<you>\Documents\lab-install"
powershell -ExecutionPolicy Bypass -File .\install-capa-analyze.ps1
```

The script checks every wheel against its hash, installs uv and Python for
the user if they are missing, installs `capa-analyze[app]` from the folder
only, puts a **CAPA Analyzer** shortcut on the desktop and runs `doctor`. It
prints where its log is.

A PC without internet needs `uv.exe` (version 0.13.6, as in the script) in the
folder and Python 3.13 already installed for the user.

Running the script again with another version's folder replaces the install;
that is also how to go back to an earlier version.
