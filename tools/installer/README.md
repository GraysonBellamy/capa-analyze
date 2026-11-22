# Lab-PC installer

A per-user install of CAPA Analyzer on Windows from a locked set of wheels: no
administrator rights, a desktop shortcut, and offline use after install.

| File | Runs on | Does |
|---|---|---|
| `build-wheelhouse.sh` | a development machine with uv and internet | builds the capa-analyze wheel and downloads every Windows dependency pinned to `uv.lock`, with hashes, into one folder |
| `install-capa-analyze.ps1` | the lab PC, as the user | checks the hashes, installs uv and Python for the user if missing, installs `capa-analyze[app]` from the folder only, adds the desktop shortcut, runs `doctor` |

```sh
tools/installer/build-wheelhouse.sh dist/lab-install
```

Then copy `dist/lab-install` to the lab PC and follow the steps in
[Installation, on lab PCs](../../docs/installation.md#on-lab-pcs).

Running the install script again with another folder replaces the install;
that is also the rollback.
