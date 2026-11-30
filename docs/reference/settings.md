---
description: Where a processing setting goes - the project recipe, a group, one run - how to see what a run uses, and the per-user preferences.
---

# Recipe and settings

A **recipe** decides how a run is processed: every number and choice, from the
exposure window to the temperature's uncertainty. The docs name its settings
by a dotted name, such as `ir.filter.name` or `replicates.length`.
[All recipe settings](recipe-settings.md) lists every one with its default.

Every result keeps the full recipe that made it, so a changed setting never
changes a result already made. The runs it touches are out of date until they
are processed again.

## Where a setting goes

A setting can be changed at three levels above the defaults. The higher level
wins.

| Level | Applies to | Kept in the project folder, in | How to change it |
|---|---|---|---|
| Project recipe | every run of the project | `recipes/default.toml` | a text editor |
| Group | a group's average | `capa-project.toml`, under the group | a text editor |
| Run | one run | `overrides/<run_id>.toml` | CAPA Analyzer: change it on a tab, then Apply |

`process` and `batch` also take `--recipe FILE`, which uses that file instead
of the project recipe.

### The project recipe

```sh
capa-analyze recipe init -p $HOME/capa-analysis
```

writes `recipes/default.toml` with every setting and its default. Open it in
a text editor and change a value, or delete a line to take the default:

```toml
[mass.smooth]
segments = 80
```

Then check the file and process the runs it changes:

```sh
capa-analyze recipe validate $HOME/capa-analysis/recipes/default.toml
capa-analyze batch -p $HOME/capa-analysis
```

### A group

A group's average can have its own settings, such as `replicates.length`. Each
is kept in `capa-project.toml` with who changed it, when, and why:

```toml
[groups."red_oak/25kW_21O2".settings."replicates.length"]
value = "available"
author = "lab-member"
date = 2026-11-20T15:03:00Z
reason = "keep the long tail of RO-72"
```

Then average the group again: `capa-analyze average -p $HOME/capa-analysis`.

### One run

What you change for one run in CAPA Analyzer (the region, the exposure
window, the smoothing, the filter's numbers) is kept in
`overrides/<run_id>.toml`, with who and when. Apply saves it there and
processes the run.

## See what a run uses

```sh
capa-analyze recipe show -p $HOME/capa-analysis                   # the project recipe over the defaults
capa-analyze recipe show -p $HOME/capa-analysis --run <run id>    # with that run's own changes
capa-analyze recipe diff default $HOME/capa-analysis/recipes/default.toml   # what differs from the defaults
```

## Preferences

Preferences belong to one person on one computer. They are not part of any
result.

| Preference | What it does | Default |
|---|---|---|
| `specimen_database` | The specimen database used when the project names none. | Set by `capa-analyze specimens use` or by **Open database…** on the Specimens tab. |
| `length_unit` | The unit, `mm` or `in`, the Specimens tab offers for a diameter or thickness. Lengths are stored in mm either way. | `mm`, then the one last used. |
| `ir_threads` | Threads one IR job uses. Results do not depend on it. | Half the processors, at most 4. |
| `process_jobs` | Runs CAPA Analyzer processes at once when several wait. Results do not depend on it. | Remembered from the last time CAPA Analyzer asked. |

They are kept in `preferences.json`, on Windows in
`%LOCALAPPDATA%\capa-analyze\capa-analyze`, on Linux in
`~/.local/share/capa-analyze` and on macOS in
`~/Library/Application Support/capa-analyze`. To change `ir_threads`, close CAPA Analyzer,
open the file in a text editor and add or change the line, keeping the
others: `"ir_threads": 2`.
