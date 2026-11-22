"""Filter files: the package's, a project's own, and the one a run uses.

A filter is a TOML file (:mod:`capa_analyze.methods.filters.chain` describes
it). The package ships ``whole_circle`` (every pixel of the region) and
``bonded_region`` (the research repo's rules); a project's ``filters/``
folder may hold more, or its own version of either under the same name.

A run's recipe names its filter (``ir.filter.name``). Before processing,
:func:`settle_filter` copies the filter's whole definition into the recipe
(``ir.filter.definition``), so the recipe a revision records holds every step
and number, and editing a filter file makes the runs that use it out of date.
The run's own changes (``ir.filter.changes``, ``ir.filter.judge_at_s``) apply
over the definition (:func:`effective_filter`).
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from pathlib import Path

import tomli_w

from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.methods.filters import FilterSpec
from capa_analyze.pipeline.recipe import Recipe

FILTER_FILES = Path(__file__).resolve().parent / "filter_files"
"""The package's filter files."""
DEFAULT_FILTER = "whole_circle"


def read_filter(path: Path) -> FilterSpec:
    """A filter from its file (its name defaults to the file's stem).

    Raises:
        CapaAnalyzeError: The file cannot be read or is not a valid filter.
    """
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise CapaAnalyzeError(f"The filter file {path} cannot be read: {exc}") from exc
    try:
        return FilterSpec.from_dict(data, name=path.stem)
    except CapaAnalyzeError as exc:
        raise CapaAnalyzeError(f"The filter file {path} is not valid: {exc}") from exc


def write_filter(spec: FilterSpec, path: Path) -> Path:
    """Write a filter to a file (replacing it).

    Raises:
        CapaAnalyzeError: The file cannot be written.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".partial")
        tmp.write_text(tomli_w.dumps(spec.to_dict()), encoding="utf-8")
        tmp.replace(path)
    except OSError as exc:
        raise CapaAnalyzeError(f"The filter file {path} cannot be written: {exc}") from exc
    return path


def available_filters(folder: Path | None = None) -> dict[str, FilterSpec]:
    """The package's filters, then a project's ``filters/`` folder's over them, by name.

    Raises:
        CapaAnalyzeError: A file is not a valid filter.
    """
    out = {p.stem: read_filter(p) for p in sorted(FILTER_FILES.glob("*.toml"))}
    if folder is not None and folder.is_dir():
        out.update({p.stem: read_filter(p) for p in sorted(folder.glob("*.toml"))})
    return out


def settle_filter(recipe: Recipe, filters: Mapping[str, FilterSpec] | None = None) -> Recipe:
    """The recipe with its filter's definition copied in.

    A recipe whose definition already has the filter's name keeps it (a revision's
    recorded recipe, or a definition written into a recipe by hand).

    Args:
        recipe: The recipe.
        filters: The filters by name (:func:`available_filters`); the package's when None.

    Raises:
        CapaAnalyzeError: No filter has the recipe's name.
    """
    f = recipe.ir.filter
    if f.definition is not None and f.definition.get("name") == f.name:
        return recipe
    filters = filters if filters is not None else available_filters()
    if f.name not in filters:
        known = ", ".join(sorted(filters))
        raise CapaAnalyzeError(
            f"There is no filter {f.name!r}. Known filters: {known}. A project's own go "
            "in its filters/ folder."
        )
    settled = f.model_copy(update={"definition": filters[f.name].to_dict()})
    return recipe.model_copy(update={"ir": recipe.ir.model_copy(update={"filter": settled})})


def effective_filter(recipe: Recipe) -> FilterSpec:
    """The filter a run uses: its definition with the run's changes.

    A recipe not settled takes the package's filter of its name.

    Raises:
        CapaAnalyzeError: An unknown filter, step or setting.
    """
    f = settle_filter(recipe).ir.filter
    assert f.definition is not None
    return FilterSpec.from_dict(f.definition).with_changes(f.changes, f.judge_at_s)


__all__ = [
    "DEFAULT_FILTER",
    "FILTER_FILES",
    "available_filters",
    "effective_filter",
    "read_filter",
    "settle_filter",
    "write_filter",
]
