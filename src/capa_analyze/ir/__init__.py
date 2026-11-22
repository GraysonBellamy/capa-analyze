"""IR frame access and storage.

Frame sources (raw ``.csq``, packed file, simulated), the frame index that
separates physical frames from frames with a clock row, and the lossless
pack and unpack of IR files. Imports ``capa_analyze.core`` only: a source is
opened from a path and a clock array, not from a bundle object.
"""
