"""The radiometric model: one implementation of each equation.

``planck`` (signal and temperature), ``atmosphere`` (humidity and
transmission), ``path`` (the mirror chain, the direct view and the
segmentation image), ``emissivity`` (the ε(T) lookup and its re-extraction),
``solve`` (the ε(T) fixed point) and ``background`` (the reflected
background). Arrays are kelvin and camera counts; a response is a mapping of
the Planck constants ``R1 R2 B F O alpha1 alpha2 beta1 beta2 X``.

The expressions keep capa-tools' operation order, so results agree with
production's to the last bit where production's own arithmetic does.
"""
