"""Desktop application (PySide6 and pyqtgraph).

This is the only package that imports Qt. Widgets hold no processing state:
they show what ``capa_analyze.app`` reports and send it what the user asked
for. Importing this package does not import Qt; ``capa_analyze.gui.main`` does.
"""
