---
description: capa-analyze turns CAPA run bundles into mass, mass loss rate and back-face temperature curves with uncertainty, through a desktop application, a command line and a Python API.
---

# capa-analyze

capa-analyze reads the run bundles recorded by
[capa](https://github.com/GraysonBellamy/capa) and turns them into mass, mass
loss rate and back-face temperature curves with uncertainty.

One processing engine sits behind three ways in:

- **CAPA Analyzer**, a desktop application for lab members who do not code;
- the `capa-analyze` command line, for batches and scripts;
- the `capa_analyze` Python package, for notebooks and other programs.

## Status

Not yet released. The bundle and IR readers, mass and mass loss rate, IR
temperature with its uncertainty, groups and averages, exports, packed IR
files and the calibration workflows work in the desktop application, the
command line and the Python package.

| Page | For |
|---|---|
| [Install on a lab PC](installation.md) | installing CAPA Analyzer on a lab PC |
| [Changelog](reference/changelog.md) | what has changed |
| [Developer guide](developer/index.md) | setup, checks, where code goes |

## The ideas the design rests on

1. Sealed bundle content is never changed. Results live in a separate project
   folder.
2. A recipe file describes the processing. The application edits it and the
   command line runs it.
3. Every accepted result is a complete, immutable revision that keeps the
   exact settings that made it.
4. Only the three expensive products are cached: the mass fit, the per-frame
   IR signal table and the IR solution.
5. Numerical methods are pure functions with no file access.
6. Apparatus facts such as calibrations are dated data, not code defaults.
7. IR frames are read straight from the recorded file, with no vendor SDK.

Defaults reproduce the current production pipeline. A change of method is
always a separate, named option.
