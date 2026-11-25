# Lab-PC installer

A per-user install of CAPA Analyzer on Windows from a locked set of wheels: no
administrator rights, a desktop and Start menu shortcut, and offline use after
install.

| File | Runs on | Does |
|---|---|---|
| `build-wheelhouse.sh` | a development machine with uv and internet | builds the capa-analyze wheel and downloads every Windows dependency pinned to `uv.lock`, with hashes, into one folder named with the version; adds the launcher and the read-me |
| `install-capa-analyze.ps1` | the lab PC, as the user | checks the hashes, installs uv and Python for the user if missing, installs `capa-analyze[app]` from the folder only, adds the shortcuts, runs `doctor` |
| `lab-install-readme.txt` | | the `README.txt` of the install folder (the build fills in the version) |

```sh
git checkout v0.1.0                    # the release tag to install
tools/installer/build-wheelhouse.sh    # writes dist/capa-analyze-<version>-lab-install
```

The build refuses a folder that is not empty and is not an earlier build, so
it never deletes anything else. `EXTRAS=app,jpegls` builds a folder that also
reads Atlas-compressed IR files.

Then copy the folder to the lab share or a USB stick. A lab member follows
[Install on a lab PC](../../docs/installation.md): double-click
`Install CAPA Analyzer.cmd`.

Running the install script again with another folder replaces the install;
that is also how to go back to an earlier version.
