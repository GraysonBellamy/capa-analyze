## Summary

<!-- 1 to 3 bullets: what changes and why. Link the issue it closes, if any. -->

-
-

## Scope

- [ ] Changes numbers a user would see (mass, mass loss rate, temperature, uncertainty)
- [ ] Changes a recipe default
- [ ] Changes the public API (`capa_analyze.api`) or a command-line option
- [ ] Changes an export format, the revision layout or the IR pack format
- [ ] Changes how bundles are read, or writes anything inside a bundle
- [ ] Changes the layer rules in `pyproject.toml`

## Test plan

- [ ] `uv run ruff format --check`
- [ ] `uv run ruff check`
- [ ] `uv run lint-imports`
- [ ] `uv run mypy`
- [ ] `uv run pytest`
- [ ] Contract tests on real bundles (`CAPA_ANALYZE_DATA=... uv run pytest -m contracts`), if numbers changed
- [ ] Manual: opened `uv run capa-analyze gui`, did X, saw Y

## Screenshots

<!-- For GUI changes, before and after. -->

## Follow-ups

<!-- Anything left unfinished on purpose. Link the issue if one exists. -->

-
