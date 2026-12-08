# Windows installer

A per-user install of CAPA Analyzer on Windows: no administrator rights, a
desktop and Start menu shortcut, and offline use after install. The same
script installs from PyPI when run on its own, and from a locked set of wheels
when run from an install folder.

| File | Runs on | Does |
|---|---|---|
| `build-wheelhouse.sh` | a development machine with uv and internet | builds the capa-analyze wheel and downloads every Windows dependency pinned to `uv.lock`, with hashes, into one folder named with the version; adds the launcher and the read-me |
| `install-capa-analyze.ps1` | the PC, as the user | in an install folder checks the hashes; installs uv and Python for the user if missing; installs `capa-analyze[app]` from the folder only, or else from PyPI; adds the shortcuts; runs `doctor` |
| `lab-install-readme.txt` | | the `README.txt` of the install folder (the build fills in the version) |

```sh
git checkout v0.1.0                    # the release tag to install
tools/installer/build-wheelhouse.sh    # writes dist/capa-analyze-<version>-lab-install
```

The build refuses a folder that is not empty and is not an earlier build, so
it never deletes anything else. `EXTRAS=app,jpegls` builds a folder that also
reads Atlas-compressed IR files.

Then copy the folder to the lab share or a USB stick. A lab member follows
[Install](../../docs/installation.md#from-an-install-folder): double-click
`Install CAPA Analyzer.cmd`.

With internet, no folder is needed: [Install](../../docs/installation.md#on-windows)
gives the one line that downloads the script and runs it. Set
`CAPA_ANALYZE_INSTALL_FROM` to a wheel's `file://` or `https://` URL to install
that wheel instead of the release on PyPI; the
[installer workflow](../../.github/workflows/installer.yml) tests both ways
like that.

Running the install script again with another folder replaces the install;
that is also how to go back to an earlier version.
