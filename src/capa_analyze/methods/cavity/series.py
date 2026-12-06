"""Radiances through a run with the geometry held.

With the geometry fixed, the model is linear in its levels, so the levels of
any image are one matrix product with the model's regularised pseudo-inverse,
computed once per geometry. Averages are taken in counts (which are linear in
radiance) and temperatures formed at the end.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from capa_analyze.methods.cavity.fit import SECTORS, TIES, Bool, Ties, normal_matrix
from capa_analyze.methods.cavity.image_model import Array, Geometry, Term, Window, basis


@dataclass(frozen=True, eq=False)
class Projector:
    """The map from an image to the levels of the image model's kept terms.

    Attributes:
        operator: ``(terms, pixels)``: levels per count of each masked pixel.
        names: ``(surface, sector, term)`` of each row.
        mask: The pixels used, over the window.
        window: The window.
        design: ``(pixels, terms)``: the model's masked pixels per unit level of
            each kept term, so ``design @ levels`` is the model; None for a
            sensitivity.
    """

    operator: Array
    names: tuple[tuple[str, int, Term], ...]
    mask: Bool
    window: Window
    design: Array | None = None

    def solve(self, image: Array) -> Array:
        """The levels of an image over the window, counts."""
        return np.asarray(self.operator @ np.asarray(image)[self.mask], dtype=np.float64)

    def solve_masked(self, pixels: Array) -> Array:
        """The levels from the masked pixels alone (in the mask's order), counts.

        ``pixels`` may be ``(n_pixels,)`` or ``(n_pixels, n_images)``.
        """
        return np.asarray(self.operator @ pixels, dtype=np.float64)

    def groups(self) -> dict[tuple[str, Term], list[int]]:
        """Rows of each ``(surface, term)``, one per sector it was kept in."""
        out: dict[tuple[str, Term], list[int]] = {}
        for i, (name, _, t) in enumerate(self.names):
            out.setdefault((name, t), []).append(i)
        return out


def projector(
    geo: Geometry,
    window: Window,
    mask: Bool,
    terms: Mapping[str, Sequence[Term]],
    *,
    sectors: Sequence[float] | Array = SECTORS,
    ss: int = 4,
    ties: Ties = TIES,
) -> Projector:
    """The pseudo-inverse of the image model at ``geo`` over ``mask``, its terms
    held by ``ties`` as in a fit. The ties are linear in the levels, so the map
    from an image to its levels stays one matrix."""
    images, names = basis(geo, window, np.asarray(sectors, dtype=float), ss, terms)
    m, keep, sc, normal, _ = normal_matrix(images, mask, names, ties)
    mk = m[:, keep]
    op = np.linalg.solve(normal, (mk / sc).T) / sc[:, None]
    kept = tuple(n for n, k in zip(names, keep, strict=True) if k)
    return Projector(op, kept, mask, window, mk)


def sensitivity(
    plus: Projector,
    minus: Projector,
    names: Sequence[tuple[str, int, Term]] | None = None,
) -> Projector:
    """Half the difference of two projectors: the levels' change per unit change
    of an input, when ``plus`` and ``minus`` are the projectors at the input moved
    by plus and minus one step.

    With ``names`` (the nominal projector's), the rows follow them, and a term one
    geometry keeps and the other does not (its weight crossing zero at the window's
    edge) counts as zero where it is not kept.

    Raises:
        ValueError: The two use different pixels, or keep different terms without
            ``names``.
    """
    if not np.array_equal(plus.mask, minus.mask):
        raise ValueError("the two geometries use different pixels")
    if names is None:
        if plus.names != minus.names:
            raise ValueError(
                "the two geometries keep different terms; take a smaller step for this input"
            )
        return Projector(0.5 * (plus.operator - minus.operator), plus.names, plus.mask, plus.window)

    def rows(p: Projector) -> Array:
        at = {n: i for i, n in enumerate(p.names)}
        out = np.zeros((len(names), p.operator.shape[1]))
        for i, n in enumerate(names):
            if n in at:
                out[i] = p.operator[at[n]]
        return out

    return Projector(0.5 * (rows(plus) - rows(minus)), tuple(names), plus.mask, plus.window)


def sector_medians(proj: Projector, levels: Array) -> dict[tuple[str, Term], float]:
    """The median over sectors of each ``(surface, term)``'s level, counts."""
    return {key: float(np.median(levels[idx])) for key, idx in proj.groups().items()}


__all__ = ["Projector", "projector", "sector_medians", "sensitivity"]
