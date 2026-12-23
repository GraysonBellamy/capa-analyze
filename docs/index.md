---
seo_title: "capa-analyze: Mass Loss Rate and Temperature Analysis for CAPA Runs"
description: capa-analyze turns CAPA run bundles into mass, mass loss rate and back-face temperature curves with uncertainty, through a desktop app, a command line and a Python package.
---

# capa-analyze

capa-analyze reads the run bundles recorded by
[capa](https://github.com/GraysonBellamy/capa) and turns them into mass, mass
loss rate and back-face temperature curves with uncertainty. It never changes
a bundle: results go in a separate project folder.

## Where to start

| I want to | Start here |
|---|---|
| **Use the app.** CAPA Analyzer opens a run, processes it, shows the curves and exports the results. | [Install](installation.md), then [your first run](using/first-run.md) |
| **Run batches.** Process and average many runs at once, or from a script. | [Command line](command-line/index.md) |
| **Develop.** Change the code, run the checks, build the install folder. | [Developer guide](developer/index.md) |

The [reference](reference/index.md) holds the details: what each finding means,
every output column, filters, the specimen database and more.
The [changelog](reference/changelog.md) lists what has changed.

## Status

capa-analyze is in early use in the lab: it works, and it still changes
often. Results made before the first release came from development versions,
so a few pages say what an earlier version did.

CAPA Analyzer, the command line and the Python package share one processing
engine: reading bundles, mass and mass loss rate, IR temperature with its
uncertainty, groups and averages, exports and packed IR files. The
[calibration workflows](reference/calibration.md) run on the command line
only; CAPA Analyzer adds the instrument entries they write.
