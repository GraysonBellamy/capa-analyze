# Contributing to capa-analyze

capa-analyze is pre-alpha and has one maintainer. Open an issue to discuss a
change that is more than a small fix.

## The short version

1. `uv sync --group dev --extra gui`
2. Make the change, with tests.
3. Run the five checks before pushing:
   ```sh
   uv run ruff format
   uv run ruff check
   uv run lint-imports
   uv run mypy
   uv run pytest
   ```
4. Open a pull request with the [template](.github/pull_request_template.md)
   filled in. CI runs the same checks on Windows, Linux and macOS
   ([ci.yml](.github/workflows/ci.yml)).

The [developer guide](docs/developer/index.md) has the details: where code
goes, the layer rules, how tests are organised, how releases are cut.

## Rules that are easy to break

- **Bundles are sealed data.** Never write inside a bundle directory. Open
  SQLite files read-only and immutable. The verified IR repack is the only
  exception, and it never edits a sealed file.
- **Same numbers first.** A default must reproduce the current production
  pipeline. A change of method is a new, named recipe option that is off by
  default, with a line in the changelog under **Numbers**.
- **Layers.** `methods` holds pure functions with no file access. Qt appears
  only in `gui`. `lint-imports` checks both.
- **One code path.** The GUI, the command line and the Python API call the
  same application layer. No processing logic in a widget or a command.
- **Fail loudly.** A missing dependency or input stops with a message that
  names the remedy. Never fall back to a lesser method silently.
- **No dates or change history in source comments.** History belongs in the
  changelog.

## Reporting bugs

Use the [bug-report template](.github/ISSUE_TEMPLATE/bug_report.yml). For
security-sensitive reports, see [SECURITY.md](SECURITY.md).

## License

By contributing you agree your contributions are licensed under the
[MIT License](LICENSE).
