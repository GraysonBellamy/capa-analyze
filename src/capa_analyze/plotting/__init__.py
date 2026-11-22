"""Publication figures (matplotlib, the ``plots`` extra).

Takes arrays and core types and returns figures. Interactive plots live in
``capa_analyze.gui``. Imports ``capa_analyze.core`` only. Figures are built on
:class:`matplotlib.figure.Figure` directly, without pyplot, so making one
changes no global state and needs no display.
"""
