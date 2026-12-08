---
description: How to use the capa-analyze command line - the specimen database, a project, processing and exporting one run, and batches of many runs.
---

# Command line

`capa-analyze` does what CAPA Analyzer does, for many runs at once and from
scripts. It is installed with CAPA Analyzer ([Install](../installation.md)):
open a **new** PowerShell window or terminal after installing and type
`capa-analyze --help`. In a checkout of the code, put `uv run` in front of
every command.

`capa-analyze <command> --help` explains one command. [All commands](commands.md)
lists every one with its options.

The examples write the project folder as `$HOME/capa-analysis`, which works in
PowerShell and on Linux and macOS. Use any folder you like.

## Before the first run

### The specimen database

Processing reads each specimen's dry mass and diameter from the lab's
specimen database.

- **A new lab member** points at the lab's shared database once:

    ```sh
    capa-analyze specimens use <the lab's specimen database folder>
    ```

    Ask whoever looks after CAPA Analyzer in your lab where it is.

- **Setting up a lab** (once, by one person) creates the database and imports
  the existing files:

    ```sh
    capa-analyze specimens init <a new folder on the lab share>
    capa-analyze specimens import .../red_oak/specimens.toml
    capa-analyze specimens import .../red_oak/samples.xlsx --material "Red Oak"
    ```

    `specimens init` also makes the new database your default.

[Specimen database](../reference/specimen-database.md) says what it holds and
how to log a measurement.

### A project

Results go in a project folder, never inside a run bundle:

```sh
capa-analyze project init $HOME/capa-analysis
```

## Look at a run

```sh
capa-analyze inspect <bundle>          # facts, channels, windows, IR frames, health
capa-analyze inspect <bundle> --json   # the same for scripts
capa-analyze verify <bundle>           # check the seal; --full also hashes the video
```

Neither command writes anything inside the bundle. `inspect` keeps the IR
frame index in your user cache folder, so the next look is instant.

## Process and export one run

```sh
capa-analyze process <bundle> -p $HOME/capa-analysis
capa-analyze export <bundle> -p $HOME/capa-analysis     # the results as Excel and CSV
```

`process` adds the run to the project and makes a new result each time it
runs, even when nothing changed. `export` writes the accepted result to the
project's `exports` folder.

A run processed without its [band table](../reference/band-table.md) uses the
fraction table for the reflected background. To use the measured background,
import the table and process the run again:

```sh
capa-analyze inputs import-band-tables <folder of .npz> -p $HOME/capa-analysis
capa-analyze process <bundle> -p $HOME/capa-analysis
```

## Many runs

Add every bundle in a folder, then process what needs it and average each
group of replicates:

```sh
capa-analyze project add D:/capa-runs -p $HOME/capa-analysis
capa-analyze project status -p $HOME/capa-analysis
capa-analyze batch -p $HOME/capa-analysis -j 2
capa-analyze export red_oak/25kW_21O2 -p $HOME/capa-analysis
```

- `project add` searches the folders for bundles. A run already in the
  project is not added again; one whose bundle moved is found at its new
  place.
- `project status` lists every run with its result, whether that is up to
  date, its group and whether its bundle is there, then every group with its
  average.
- `batch` processes each run whose accepted result is not current (its recipe,
  the capa-analyze version or the bundle copy changed), then averages each
  group. Runs already current are left alone. `-j 2` processes two runs at
  once; each needs about 1 GB of memory.
- Runs that recorded the same material, heat flux, oxygen and thickness at
  the rig form a group, named like `red_oak/25kW_21O2`. `group list` shows
  them; `group exclude` and `group include` leave a run out or put one in,
  with a reason.
- `export` with a group id writes the group's average.

`process` and `batch` print a line for each run, and `--json` prints the
result for scripts. Every command exits 0 when all went well, 1 when some run
or group failed, and 2 when it could not run at all.

## How long processing takes

The first processing of a 45 min run reads its 15 GB IR file twice and runs
the 800-draw Monte Carlo for the temperature band: about 5 to 10 minutes on
4 threads and 1 GB of memory on a recent laptop. `process` says so before it
starts. The IR overview, frame counts and IR solution are stored and reused
while their inputs are unchanged, so processing again after a small change is
quicker. The thread count is the preference `ir_threads` (by default half
the processors, at most 4); see [Recipe and settings](../reference/settings.md#preferences).
