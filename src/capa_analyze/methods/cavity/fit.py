"""Fitting the image model to one image.

The opening's radius, the face centre and the opening's out-of-round terms
(optionally the slant, the anchor's edge and the blur) are fitted by least
squares, with every surface's radiance per sector solved exactly inside each
step: the model is linear in its radiances, so they never enter the nonlinear
fit. The geometry is fitted as offsets from a starting geometry.

The Jacobian is taken by forward differences with scipy's relative step of
1 % of each offset (machine precision's square root, about 1.5e-8 px, at an
offset of zero). The partial-pixel edges make the model change smoothly, so
these steps see its slope. The columns are independent model evaluations and
run in the caller's thread pool when one is given.

After a fit, :func:`scan_r0` maps the residual against ``r0`` with the rest
held; its minimum should sit on the fitted ``r0``, which shows the fit ran to
its end.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

from capa_analyze.core.errors import JobCancelledError
from capa_analyze.methods.cavity.geometry import CavitySetup, in_sectors
from capa_analyze.methods.cavity.image_model import Array, Geometry, Term, Window, basis

SECTORS = np.arange(0.0, 361.0, 45.0)
"""Eight 45° sectors give the azimuthal variation."""
RIDGE = 1e-4
"""A weak pull to zero on poorly seen terms, with the columns scaled to unit length."""
N_SHAPE = 4
"""Out-of-round terms fitted: 2θ and 3θ."""
MIN_TERM_PX = 20.0
"""A term enters the solve only with at least this many pixels' weight in the fit's mask."""
DIFF_STEP = 0.01
"""Forward-difference step, relative to each offset (scipy's ``diff_step``)."""
MASK_INSIDE_PX = 6.0
"""The fit's mask starts this far inside the opening."""
MASK_CORNER_MARGIN_PX = 0.5
"""All round, the mask runs to this far inside the holder bore's visible corner."""
MASK_OUTER_MARGIN_PX = 4.4
"""In the mirror's clean sectors it runs to this far past the holder's outer edge."""

Bool = NDArray[np.bool_]


def default_mask(
    window: Window, c_face: tuple[float, float], r0: float, setup: CavitySetup
) -> Bool:
    """The pixels a fit uses: from just inside the opening out to the holder bore's
    corner all round, and on to past the holder's outer edge in the mirror's clean
    sectors, where the holder's underside and beyond it are seen cleanly."""
    x0, y0, w, h = window
    xx, yy = np.meshgrid(np.arange(x0, x0 + w), np.arange(y0, y0 + h))
    rho = np.hypot(xx - c_face[0], yy - c_face[1])
    az = np.degrees(np.arctan2(yy - c_face[1], xx - c_face[0])) % 360
    side = in_sectors(az, setup.camera.side_sectors_deg)
    inner = setup.corner_px - MASK_CORNER_MARGIN_PX
    outer = setup.holder_edge_px + MASK_OUTER_MARGIN_PX
    return np.asarray((rho > r0 - MASK_INSIDE_PX) & ((rho < inner) | (side & (rho < outer))))


@dataclass(frozen=True, eq=False)
class FitResult:
    """A fit of the image model to one image.

    Attributes:
        geometry: The fitted geometry.
        images: The basis images, counts per unit level.
        names: ``(surface, sector, term)`` of each basis image.
        coef: Each term's level, counts (zero where not kept).
        keep: Which terms entered the solve.
        residual: Model minus image over the mask, counts.
        err: One standard error of each fitted offset, from the Jacobian, read as
            white noise.
        nfev: Model evaluations the fit took, not counting the differences.
        jacobian: The last Jacobian, residual by offset.
        converged: False when the fit stopped at its evaluation limit.
    """

    geometry: Geometry
    images: Array
    names: list[tuple[str, int, Term]]
    coef: Array
    keep: Bool
    residual: Array
    err: Array
    nfev: int
    jacobian: Array
    converged: bool = True

    @property
    def rms(self) -> float:
        """The residual's standard deviation, counts."""
        return float(self.residual.std())

    def values(self) -> dict[tuple[str, Term], Array]:
        """Per-sector levels of each kept ``(surface, term)``, counts."""
        out: dict[tuple[str, Term], list[float]] = {}
        for (name, _, t), c, k in zip(self.names, self.coef, self.keep, strict=True):
            if k:
                out.setdefault((name, t), []).append(float(c))
        return {key: np.array(v) for key, v in out.items()}

    def model(self) -> Array:
        """The fitted model over the window, counts."""
        return np.asarray(np.tensordot(self.coef, self.images, axes=1), dtype=np.float64)


def solve_levels(images: Array, mask: Bool, image: Array) -> tuple[Array, Bool, Array]:
    """The levels of every basis image that best fit ``image`` over ``mask``.

    Returns:
        The levels (zero for terms with too little weight), which were kept, and
        the residual over the mask (model minus image), counts.
    """
    m = images[:, mask].T
    keep = m.sum(axis=0) > MIN_TERM_PX
    mk = m[:, keep]
    scale = np.sqrt((mk**2).sum(axis=0))
    ms = mk / scale
    c = np.linalg.solve(ms.T @ ms + RIDGE * np.eye(ms.shape[1]), ms.T @ image[mask])
    coef = np.zeros(m.shape[1])
    coef[keep] = c / scale
    return coef, keep, m @ coef - image[mask]


class GeometryFit:
    """The free geometry, as offsets from ``start``: ``r0`` and the face centre
    always; the out-of-round terms (``fit_shape``); the slant (``free_slant``), as
    its displacement over the face-to-holder depth in px so that steps of a few
    hundredths of a pixel suit it; the anchor ring's edge (when ``start`` has one
    and ``fit_anchor``); the blur (``free_sigma``, always last).

    Args:
        image: The image over ``window``, counts.
        window: The window.
        start: The starting geometry.
        terms: Terms by surface (:func:`~.image_model.basis`).
        mask: Pixels to fit; :func:`default_mask` about the start by default.
        sectors: Sector edges, degrees.
        ss: Subpixels per pixel.
    """

    def __init__(
        self,
        image: Array,
        window: Window,
        start: Geometry,
        terms: Mapping[str, Sequence[Term]],
        mask: Bool | None = None,
        *,
        free_sigma: bool = False,
        sectors: Sequence[float] | Array = SECTORS,
        fit_shape: bool = True,
        free_slant: bool = False,
        fit_anchor: bool = True,
        ss: int = 4,
    ) -> None:
        if free_slant and start.slant is None:  # start from the interpolated centres
            dz = start.setup.dims.holder_centre_depth - start.z_face
            d = (start.c_holder[0] - start.c_face[0], start.c_holder[1] - start.c_face[1])
            start = dataclasses.replace(start, slant=(d[0] / dz, d[1] / dz))
        self.image = np.asarray(image, dtype=float)
        self.window = window
        self.start = start
        self.terms = terms
        self.mask = (
            default_mask(window, start.c_face, start.r0, start.setup) if mask is None else mask
        )
        self.sectors = np.asarray(sectors, dtype=float)
        self.ss = ss
        self.blocks: list[tuple[str, int]] = [("r0", 1), ("centre", 2)]
        if fit_shape:
            self.blocks.append(("shape", N_SHAPE))
        if free_slant:
            self.blocks.append(("slant", 2))
        if start.r_anchor is not None and fit_anchor:
            self.blocks.append(("anchor", 1))
        if free_sigma:
            self.blocks.append(("sigma", 1))
        self.base_shape = np.zeros(N_SHAPE)
        self.base_shape[: min(N_SHAPE, len(start.shape))] = start.shape[:N_SHAPE]
        self.extra_shape = tuple(start.shape[N_SHAPE:])

    def n_par(self) -> int:
        """Number of fitted offsets."""
        return sum(n for _, n in self.blocks)

    def geo(self, q: Array) -> Geometry:
        """The geometry at offsets ``q``."""
        s = self.start
        kw: dict[str, Any] = {}
        i = 0
        shape = self.base_shape.copy()
        for name, n in self.blocks:
            v = q[i : i + n]
            i += n
            if name == "r0":
                kw["r0"] = s.r0 + v[0]
            elif name == "centre":
                kw["c_face"] = (s.c_face[0] + v[0], s.c_face[1] + v[1])
            elif name == "shape":
                shape = shape + v
            elif name == "slant":
                assert s.slant is not None
                span = s.setup.dims.holder_centre_depth - s.z_face
                kw["slant"] = (s.slant[0] + v[0] / span, s.slant[1] + v[1] / span)
            elif name == "anchor":
                assert s.r_anchor is not None
                kw["r_anchor"] = s.r_anchor + v[0]
            elif name == "sigma":
                kw["sigma"] = s.sigma + v[0]
        return dataclasses.replace(s, shape=tuple(float(x) for x in shape) + self.extra_shape, **kw)

    def solve(self, geo: Geometry) -> tuple[Array, list[tuple[str, int, Term]], Array, Bool, Array]:
        """The levels at a geometry: basis images, names, levels, kept, residual."""
        images, names = basis(geo, self.window, self.sectors, self.ss, self.terms)
        coef, keep, res = solve_levels(images, self.mask, self.image)
        return images, names, coef, keep, res

    def run(
        self,
        *,
        executor: Executor | None = None,
        cancelled: Callable[[], bool] | None = None,
        max_evaluations: int | None = None,
    ) -> FitResult:
        """Fit the geometry.

        Args:
            executor: Threads for the Jacobian's columns; None evaluates them in turn.
            cancelled: Polled before each model evaluation.
            max_evaluations: Stop after this many model evaluations (not counting the
                differences); None leaves scipy's limit, 100 per fitted offset.

        Raises:
            JobCancelledError: ``cancelled`` returned True.
        """

        def fun(q: Array) -> Array:
            if cancelled is not None and cancelled():
                raise JobCancelledError("cavity fit cancelled")
            return self.solve(self.geo(q))[4]

        # The stubs want an array for diff_step; scipy takes the scalar as the
        # scripts gave it, and the same value keeps their arithmetic.
        solver = cast(Any, least_squares)
        sol = solver(
            fun,
            np.zeros(self.n_par()),
            diff_step=DIFF_STEP,
            x_scale=1.0,
            max_nfev=max_evaluations,
            workers=None if executor is None else _mapper(executor),
        )
        geo = self.geo(sol.x)
        images, names, coef, keep, res = self.solve(geo)
        jac = np.asarray(sol.jac, dtype=float)
        dof = max(res.size - jac.shape[1] - int(keep.sum()), 1)
        err = np.sqrt(np.diag(np.linalg.pinv(jac.T @ jac) * (res @ res) / dof))
        return FitResult(
            geo, images, names, coef, keep, res, err, int(sol.nfev), jac, converged=sol.status != 0
        )

    def scan_r0(
        self,
        geo: Geometry,
        half: float = 0.2,
        step: float = 0.05,
        *,
        executor: Executor | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> tuple[Array, Array, float]:
        """The residual's rms against ``r0`` about ``geo``, the rest held, and the
        minimum of the parabola through the lowest three points, px."""
        rs = geo.r0 + np.arange(-half, half + 1e-9, step)

        def one(r: float) -> float:
            if cancelled is not None and cancelled():
                raise JobCancelledError("cavity fit cancelled")
            return float(self.solve(dataclasses.replace(geo, r0=float(r)))[4].std())

        mapped: Iterable[float] = map(one, rs) if executor is None else executor.map(one, rs)
        rms = np.array(list(mapped))
        i = int(np.clip(np.argmin(rms), 1, len(rs) - 2))
        a, b, c = rms[i - 1 : i + 2]
        den = a - 2 * b + c
        r_min = rs[i] + (0.5 * (a - c) / den * step if den > 0 else 0.0)
        return rs, rms, float(r_min)


def _mapper(
    executor: Executor,
) -> Callable[[Callable[[Array], Array], Iterable[Array]], Iterator[Array]]:
    def run(fun: Callable[[Array], Array], xs: Iterable[Array]) -> Iterator[Array]:
        return executor.map(fun, list(xs))

    return run


def fit_geometry(
    image: Array,
    window: Window,
    start: Geometry,
    terms: Mapping[str, Sequence[Term]],
    mask: Bool | None = None,
    *,
    free_slant: bool = False,
    fit_anchor: bool = True,
    free_sigma: bool = False,
    ss: int = 4,
    executor: Executor | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> FitResult:
    """Fit the image model's geometry to one image (see :class:`GeometryFit`)."""
    fit = GeometryFit(
        image,
        window,
        start,
        terms,
        mask,
        free_slant=free_slant,
        fit_anchor=fit_anchor,
        free_sigma=free_sigma,
        ss=ss,
    )
    return fit.run(executor=executor, cancelled=cancelled)


__all__ = [
    "DIFF_STEP",
    "MIN_TERM_PX",
    "N_SHAPE",
    "RIDGE",
    "SECTORS",
    "FitResult",
    "GeometryFit",
    "default_mask",
    "fit_geometry",
    "solve_levels",
]
