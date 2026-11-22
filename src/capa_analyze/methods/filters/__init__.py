"""Filters: which pixels of the region the back-face temperature averages.

A filter chains built-in steps, each with visible, adjustable numbers
(:mod:`.steps`), over the region's pixel temperatures through the record
(:class:`.steps.Scene`); :func:`.chain.run_filter` runs one and says what each
step measured and removed. The research repo's bonded region is one such
filter; with no steps a filter keeps the whole region. The foil's
thin-sheet balance is in :mod:`.foil`.
"""

from capa_analyze.methods.filters.chain import (
    FilterResult,
    FilterSpec,
    StepRun,
    StepSpec,
    run_filter,
)
from capa_analyze.methods.filters.foil import Foil
from capa_analyze.methods.filters.steps import STEPS, Outcome, Scene, State, settings_fields

__all__ = [
    "STEPS",
    "FilterResult",
    "FilterSpec",
    "Foil",
    "Outcome",
    "Scene",
    "State",
    "StepRun",
    "StepSpec",
    "run_filter",
    "settings_fields",
]
