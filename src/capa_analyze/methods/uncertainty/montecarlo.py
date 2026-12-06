"""Production's root-source Monte Carlo for the back-face temperature.

Every root source is drawn and pushed through the full nonlinear chain:

- **shared roots**, drawn once per draw and used both to re-extract the
  emissivity curve and in the forward solve, so the calibration closure's
  cancellation is reproduced: the camera response constants (from the fit
  covariance), the mirror reflectance, the path length;
- **independent calibration side**, through the curve only: a smooth
  thermocouple-bias term ``z·σ_tc(T)`` and an independent residual per bin;
- **independent application side**: the spatial standard error of each
  frame's mean signal, one wall-thermocouple bias per draw, air and mirror
  temperature and humidity of the run, and the common offset of the
  camera-read bands of a band table.

Budget groups run with common random numbers: ``total``, ``shared``,
``emis_ind``, ``spatial``, ``reflected`` and ``shared_direct`` (shared roots
on the forward side only, for the naive figure). The camera-state term (one
scale on the emissivity transfer, ±2 %) and the calibration's lack-of-fit rms
are added in quadrature; ``sigma_naive`` is what independent quadrature of the
published σ_ε would have claimed.

The random stream is production's: ``SeedSequence([seed, crc32(run_id)])``,
drawn in production's order. Production: ``scripts/capa_ir_uncertainty/
mc_sigma.py`` (``process_run``, ``forward_T``).
"""

from __future__ import annotations

import zlib
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from capa_analyze.methods.radiometry import atmosphere
from capa_analyze.methods.radiometry.background import BackgroundProvider, BandMove
from capa_analyze.methods.radiometry.emissivity import Extraction
from capa_analyze.methods.radiometry.planck import Response
from capa_analyze.methods.radiometry.solve import solve_together
from capa_analyze.methods.uncertainty.budget import CurveBudget, type_k_sigma

Array = NDArray[np.float64]
BackgroundFactory = Callable[[], BackgroundProvider | None]
"""Makes a background model; one per thread (models cache per draw)."""

GROUPS: dict[str, dict[str, bool]] = {
    "total": dict(shared=True, emis=True, spatial=True, refl=True, curve_shared=True),
    "shared": dict(shared=True, emis=False, spatial=False, refl=False, curve_shared=True),
    "emis_ind": dict(shared=False, emis=True, spatial=False, refl=False, curve_shared=False),
    "spatial": dict(shared=False, emis=False, spatial=True, refl=False, curve_shared=False),
    "reflected": dict(shared=False, emis=False, spatial=False, refl=True, curve_shared=False),
    "shared_direct": dict(shared=True, emis=False, spatial=False, refl=False, curve_shared=False),
}


@dataclass(frozen=True, slots=True)
class Atmosphere:
    """Air and mirror temperature and humidity, with their 1 sigma."""

    t_atm_k: float
    t_mirr_k: float
    rh_percent: float
    sigma_t_atm_k: float = 1.0
    sigma_t_mirr_k: float = 1.5
    sigma_rh_percent: float = 2.0


@dataclass(frozen=True, eq=False)
class McInputs:
    """Everything one run's Monte Carlo needs.

    Attributes:
        s_raw: Mean raw signal of each valid frame, counts.
        sem: Its spatial standard error, counts.
        t_wall_k: Inner wall at each frame (corrected), K.
        response: Camera response.
        fitted: Names of the fitted response constants.
        covariance: Their covariance.
        rho: Mirror reflectance.
        sigma_rho: Its 1 sigma.
        distance_m: Total optical path, m.
        sigma_distance_fraction: Its 1 sigma, fraction.
        atmosphere: The run's air, mirror and humidity.
        extraction: The emissivity extraction (for the shared re-extraction).
        budget: The curve's binned uncertainty partition.
        background: Makes the background model, or returns None for the wall.
        sigma_band_k: 1 sigma offset of camera-read bands (0 without a band table).
        band_kinds: How each of the band table's shift inputs is drawn
            (``normal`` or ``uniform``); empty when the table has none, or when
            the common offset stands in for them.
        lack_of_fit_k: Calibration fit rms added in quadrature, K (0 to leave out).
        camera_state: 1 sigma scale on the emissivity transfer.
        eps_tol: ε(T) loop tolerance.
        eps_max_iter: ε(T) loop rounds at most.
    """

    s_raw: Array
    sem: Array
    t_wall_k: Array
    response: Response
    fitted: Sequence[str]
    covariance: Array
    rho: float
    sigma_rho: float
    distance_m: float
    sigma_distance_fraction: float
    atmosphere: Atmosphere
    extraction: Extraction
    budget: CurveBudget
    background: BackgroundFactory
    sigma_band_k: float = 0.0
    band_kinds: tuple[str, ...] = ()
    lack_of_fit_k: float = 0.0
    camera_state: float = 0.02
    eps_tol: float = 1e-6
    eps_max_iter: int = 80


@dataclass
class McResult:
    """Per-frame results (valid frames only), K unless noted."""

    t_nom: Array
    eps_nom: Array
    sigma_total: Array
    sigma_total_no_camera: Array
    sigma_camera: Array
    sigma_shared: Array
    sigma_emis_ind: Array
    sigma_spatial: Array
    sigma_reflected: Array
    sigma_naive: Array
    beyond_lookup: NDArray[np.bool_]
    dt_deps: Array
    nan_fraction: dict[str, float] = field(default_factory=dict)


def run_seed(seed: int, run_id: str) -> np.random.SeedSequence:
    """Production's per-run seed: ``SeedSequence([seed, crc32(run_id)])``."""
    return np.random.SeedSequence([seed, zlib.crc32(run_id.encode())])


def _tau(distance_m: float, rh: float, t_atm: float, response: Response) -> float:
    return atmosphere.transmission(
        distance_m / 2, atmosphere.absolute_humidity(rh, t_atm), response
    )


def _forward(
    inp: McInputs,
    model: BackgroundProvider | None,
    s_raw: Array,
    t_wall: Array,
    response: Response,
    rho: float,
    tau: float,
    curve_e: Array,
    t_atm: float,
    t_mirr: float,
    d_band: BandMove = 0.0,
) -> tuple[Array, Array]:
    background = None
    if model is not None:

        def background(t: Array) -> Array:
            return model(t, t_wall, response, t_mirr, d_band)

    return solve_together(
        s_raw,
        t_wall,
        response,
        rho,
        tau,
        inp.budget.t_k,
        curve_e,
        t_atm,
        t_mirr,
        background,
        tol=inp.eps_tol,
        max_iter=inp.eps_max_iter,
    )


def nominal(inp: McInputs) -> tuple[Array, Array]:
    """The production nominal: temperature and emissivity of each frame."""
    a = inp.atmosphere
    tau0 = _tau(inp.distance_m, a.rh_percent, a.t_atm_k, inp.response)
    return _forward(
        inp,
        inp.background(),
        inp.s_raw,
        inp.t_wall_k,
        inp.response,
        inp.rho,
        tau0,
        inp.extraction.curve.eps,
        a.t_atm_k,
        a.t_mirr_k,
    )


def run(
    inp: McInputs,
    draws: int,
    seed: np.random.SeedSequence,
    *,
    threads: int = 1,
    progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> McResult:
    """Production's Monte Carlo.

    Args:
        inp: The run's inputs.
        draws: Number of draws.
        seed: The seed sequence (:func:`run_seed`).
        threads: Draws computed at once; results do not depend on it.
        progress: Called with draws done and draws total (over all groups).
        cancelled: Polled between draws; True stops with ``InterruptedError``.

    Returns:
        Per-frame nominal, budget and flags.
    """
    a = inp.atmosphere
    cal = inp.response
    curve_t = inp.budget.t_k
    curve_e = inp.extraction.curve.eps
    sig_tc = inp.budget.sig_tc
    sig_rest = inp.budget.sig_rest
    nb = len(curve_t)
    rho0 = inp.rho
    dist0 = inp.distance_m
    ex = inp.extraction
    h_cal = atmosphere.absolute_humidity(ex.rh, ex.t_atm)
    n_frames = inp.s_raw.size
    tau0 = _tau(dist0, a.rh_percent, a.t_atm_k, cal)
    base_model = inp.background()

    t_nom, eps_nom = _forward(
        inp, base_model, inp.s_raw, inp.t_wall_k, cal, rho0, tau0, curve_e, a.t_atm_k, a.t_mirr_k
    )
    de = 0.003
    t_hi, _ = _forward(
        inp,
        base_model,
        inp.s_raw,
        inp.t_wall_k,
        cal,
        rho0,
        tau0,
        curve_e + de,
        a.t_atm_k,
        a.t_mirr_k,
    )
    t_lo, _ = _forward(
        inp,
        base_model,
        inp.s_raw,
        inp.t_wall_k,
        cal,
        rho0,
        tau0,
        curve_e - de,
        a.t_atm_k,
        a.t_mirr_k,
    )
    dt_deps = (t_hi - t_lo) / (2 * de)

    rng = np.random.default_rng(seed)
    k_n = draws
    chol = np.linalg.cholesky(inp.covariance)
    zc = rng.standard_normal((k_n, len(inp.fitted))) @ chol.T
    z_rho = rng.standard_normal(k_n) * inp.sigma_rho
    z_dist = rng.standard_normal(k_n) * inp.sigma_distance_fraction
    z_rh = rng.standard_normal(k_n) * a.sigma_rh_percent
    z_tatm = rng.standard_normal(k_n) * a.sigma_t_atm_k
    z_tmirr = rng.standard_normal(k_n) * a.sigma_t_mirr_k
    z_wall = rng.standard_normal(k_n)
    z_tc = rng.standard_normal(k_n)
    z_rest = rng.standard_normal((k_n, nb)) * sig_rest[None, :]
    sraw_seeds = rng.integers(0, 2**63 - 1, size=k_n)
    z_band = rng.standard_normal(k_n) * inp.sigma_band_k
    z_shift = np.zeros((k_n, 0))
    if inp.band_kinds:  # drawn last, so the other draws stay as they were
        z_shift = rng.standard_normal((k_n, len(inp.band_kinds)))
        uniform = np.array([kind == "uniform" for kind in inp.band_kinds], dtype=bool)
        z_shift[:, uniform] = rng.random((k_n, int(uniform.sum())))

    sig_wall_f = np.asarray(type_k_sigma(inp.t_wall_k), dtype=float)

    cals_k: list[dict[str, float]] = []
    shifts = np.zeros((k_n, nb))
    for k in range(k_n):
        ck = dict(cal)
        for i, name in enumerate(inp.fitted):
            ck[name] = cal[name] + zc[k, i]
        cals_k.append(ck)
        dist_k = dist0 * (1 + z_dist[k])
        tau_cal_k = atmosphere.transmission(dist_k / 2, h_cal, ck)
        shifts[k] = ex.shared_shift(ck, rho0 + z_rho[k], tau_cal_k)

    total_steps = len(GROUPS) * k_n
    done = 0

    def one(g: dict[str, bool], k: int, model: BackgroundProvider | None) -> Array:
        ck = cals_k[k] if g["shared"] else dict(cal)
        rho_k = rho0 + z_rho[k] if g["shared"] else rho0
        dist_k = dist0 * (1 + z_dist[k]) if g["shared"] else dist0
        curve_k = curve_e.copy()
        if g["curve_shared"]:
            curve_k = curve_k + shifts[k]
        if g["emis"]:
            curve_k = curve_k + z_tc[k] * sig_tc + z_rest[k]
        if g["refl"]:
            t_atm_k = a.t_atm_k + z_tatm[k]
            t_mirr_k = a.t_mirr_k + z_tmirr[k]
            rh_k = max(a.rh_percent + z_rh[k], 0.5)
            t_wall_k = inp.t_wall_k + z_wall[k] * sig_wall_f
            d_band: BandMove = (
                tuple(float(x) for x in z_shift[k]) if inp.band_kinds else float(z_band[k])
            )
        else:
            t_atm_k, t_mirr_k = a.t_atm_k, a.t_mirr_k
            rh_k, t_wall_k = a.rh_percent, inp.t_wall_k
            d_band = 0.0
        tau_k = _tau(dist_k, rh_k, t_atm_k, cal)
        s_raw_k = inp.s_raw
        if g["spatial"]:
            zk = np.random.default_rng(int(sraw_seeds[k])).standard_normal(n_frames)
            s_raw_k = inp.s_raw + zk * inp.sem
        t, _ = _forward(
            inp, model, s_raw_k, t_wall_k, ck, rho_k, tau_k, curve_k, t_atm_k, t_mirr_k, d_band
        )
        return t

    stds: dict[str, Array] = {}
    nan_fraction: dict[str, float] = {}
    workers = max(1, int(threads))
    for gname, g in GROUPS.items():
        acc = np.zeros((k_n, n_frames))
        chunks = [[int(i) for i in c] for c in np.array_split(np.arange(k_n), workers) if len(c)]

        def work(rows: list[int], g: dict[str, bool] = g, acc: Array = acc) -> int:
            model = inp.background()
            for k in rows:
                if cancelled is not None and cancelled():
                    raise InterruptedError("Monte Carlo cancelled")
                acc[k] = one(g, k, model)
            return len(rows)

        if workers == 1:
            for rows in chunks:
                for k in map(int, rows):
                    if cancelled is not None and cancelled():
                        raise InterruptedError("Monte Carlo cancelled")
                    acc[k] = one(g, k, base_model)
                    done += 1
                    if progress is not None and done % 20 == 0:
                        progress(done, total_steps)
        else:
            with ThreadPoolExecutor(workers) as pool:
                for n in pool.map(work, chunks):
                    done += n
            if progress is not None:
                progress(done, total_steps)
        with np.errstate(invalid="ignore"):
            stds[gname] = np.nanstd(acc, axis=0, ddof=1)
        nan_fraction[gname] = float(np.isnan(acc).mean())

    scale = inp.camera_state
    t_cam_hi, _ = _forward(
        inp,
        base_model,
        inp.s_raw,
        inp.t_wall_k,
        cal,
        rho0,
        tau0,
        curve_e * (1.0 + scale),
        a.t_atm_k,
        a.t_mirr_k,
    )
    t_cam_lo, _ = _forward(
        inp,
        base_model,
        inp.s_raw,
        inp.t_wall_k,
        cal,
        rho0,
        tau0,
        curve_e * (1.0 - scale),
        a.t_atm_k,
        a.t_mirr_k,
    )
    sigma_camera = 0.5 * np.abs(t_cam_hi - t_cam_lo)
    lof = inp.lack_of_fit_k
    sigma_total_no_camera = np.sqrt(stds["total"] ** 2 + lof**2)
    sigma_total = np.hypot(sigma_total_no_camera, sigma_camera)
    sig_pub_at_t = np.interp(t_nom, curve_t, inp.budget.sig_pub)
    sigma_naive = np.sqrt(
        stds["shared_direct"] ** 2
        + (dt_deps * sig_pub_at_t) ** 2
        + stds["spatial"] ** 2
        + stds["reflected"] ** 2
        + sigma_camera**2
        + lof**2
    )
    beyond = (t_nom > curve_t[-1]) | (t_nom < curve_t[0])
    return McResult(
        t_nom=t_nom,
        eps_nom=eps_nom,
        sigma_total=sigma_total,
        sigma_total_no_camera=sigma_total_no_camera,
        sigma_camera=sigma_camera,
        sigma_shared=stds["shared"],
        sigma_emis_ind=stds["emis_ind"],
        sigma_spatial=stds["spatial"],
        sigma_reflected=stds["reflected"],
        sigma_naive=sigma_naive,
        beyond_lookup=np.asarray(beyond, dtype=np.bool_),
        dt_deps=dt_deps,
        nan_fraction=nan_fraction,
    )


__all__ = ["GROUPS", "Atmosphere", "McInputs", "McResult", "nominal", "run", "run_seed"]
