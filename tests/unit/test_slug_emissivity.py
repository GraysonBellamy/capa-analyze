"""The emissivity extraction on synthetic slug rows with a known emissivity."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import cast

import numpy as np
import polars as pl
import pytest

from capa_analyze.app import calibration as app_cal
from capa_analyze.app.inputs import init_registry
from capa_analyze.core.errors import CapaAnalyzeError
from capa_analyze.instrument import CameraEntry, MirrorEntry, Registry, read_paint_rows
from capa_analyze.methods.calibration import emissivity as em
from capa_analyze.methods.radiometry import atmosphere, planck
from capa_analyze.methods.radiometry.path import mirror_total_signal
from capa_analyze.pipeline import slug

REG = Registry.builtin()
CAMERA = cast(CameraEntry, REG.get("E40_49033158/2026-10_blackbody").entry)
MIRROR = cast(MirrorEntry, REG.get("mirror/2026-10-12").entry)
EPS = 0.93


def _rows(n: int = 600) -> slug.SlugRows:
    resp = dict(CAMERA.response)
    t_tc = np.linspace(310.0, 750.0, n)
    t_amb = 300.0 + 0.1 * (t_tc - 310.0)
    t_atm = np.full(n, 299.7) + np.linspace(0.0, 1.0, n)
    t_mirr = np.full(n, 299.0) + np.linspace(0.0, 2.0, n)
    s_tot = np.empty(n)
    for i in range(n):
        tau = atmosphere.transmission(
            0.15, atmosphere.absolute_humidity(31.0, float(t_atm[i])), resp
        )
        s_tot[i] = mirror_total_signal(
            float(planck.signal(t_atm[i], resp)),
            float(planck.signal(t_mirr[i], resp)),
            float(planck.signal(t_amb[i], resp)),
            float(planck.signal(t_tc[i], resp)),
            MIRROR.rho,
            EPS,
            tau,
        )
    return slug.SlugRows(
        t_s=np.arange(n, dtype=float),
        t_tc_k=t_tc,
        s_tot=s_tot,
        s_tot_sem=np.full(n, 0.5),
        t_amb_eff_k=t_amb,
        t_atm_k=t_atm,
        t_mirror_k=t_mirr,
        sigma_surfaces=np.full(n, 0.002),
        source="synthetic",
    )


def test_the_known_emissivity_comes_back() -> None:
    x = slug.extract(_rows(), CAMERA, MIRROR, rh_percent=31.0, distance_m=0.3)
    np.testing.assert_allclose(x.eps, EPS, rtol=1e-10)
    # Rows within 55 K of the background are left out.
    np.testing.assert_array_equal(x.valid, (x.rows.t_tc_k - x.rows.t_amb_eff_k) > 55.0)
    assert np.all(x.sigma > x.sigma_radiometric) and np.all(x.sigma_radiometric > 0)
    # The uncertainty is largest where the slug is coolest.
    assert x.sigma_radiometric[0] > x.sigma_radiometric[-1]


def test_one_block_equals_the_constant_environment() -> None:
    rows = _rows(60)
    one = em.gum_sigma(
        rows.s_tot,
        rows.s_tot_sem,
        dict(CAMERA.response),
        t_obj_k=rows.t_tc_k,
        t_amb_k=rows.t_amb_eff_k,
        t_atm_k=float(rows.t_atm_k.mean()),
        t_mirr_k=float(rows.t_mirror_k.mean()),
        rho=MIRROR.rho,
        rh_percent=31.0,
        distance_m=0.3,
        sigma_rho=0.002,
    )
    blocks = em.blockwise_sigma(
        rows.s_tot,
        rows.s_tot_sem,
        dict(CAMERA.response),
        t_obj_k=rows.t_tc_k,
        t_amb_k=rows.t_amb_eff_k,
        t_atm_k=rows.t_atm_k,
        t_mirr_k=rows.t_mirror_k,
        rho=MIRROR.rho,
        rh_percent=31.0,
        distance_m=0.3,
        sigma_rho=0.002,
        blocks=1,
    )
    np.testing.assert_array_equal(one, blocks)
    assert em.sle_type_k_sigma(373.15) == pytest.approx(1.1 / np.sqrt(3))


def test_the_table_and_a_new_entry(tmp_path: Path) -> None:
    x = slug.extract(_rows(), CAMERA, MIRROR, rh_percent=31.0, distance_m=0.3)
    table = pl.read_csv(slug.table_csv(x).encode())
    assert table.columns == list(slug.TABLE_COLUMNS)
    assert table.height == int(x.valid.sum())
    production = tmp_path / "slug" / "extract_emissivity.csv"
    production.parent.mkdir()
    r = x.rows
    pl.DataFrame(
        {
            "t_s": r.t_s,
            "T_tc_K": r.t_tc_k,
            "s_tot": r.s_tot,
            "s_tot_sem": r.s_tot_sem,
            "T_amb_eff_K": r.t_amb_eff_k,
            "T_atm_K": r.t_atm_k,
            "T_mirror_K": r.t_mirror_k,
            "eps_1sigma_surfaces": r.sigma_surfaces,
        }
    ).write_csv(production)
    registry = tmp_path / "instrument"
    init_registry(registry)
    with pytest.raises(CapaAnalyzeError, match="measured-on"):
        app_cal.emissivity(production=production, registry=registry, rh_percent=31.0)
    out = app_cal.emissivity(
        production=production,
        registry=registry,
        rh_percent=31.0,
        distance_m=0.3,
        measured_on=date(2026, 8, 19),
        write=True,
        out_dir=tmp_path / "out",
    )
    assert out.entry is not None and out.entry.id == "emissivity/paint_slug_2026-10-11"
    rows = read_paint_rows(Registry(registry).get(out.entry.id))
    np.testing.assert_allclose(rows.eps, EPS, rtol=1e-10)
    assert set(rows.extra) >= {"t_s", "s_tot_sem", "eps_1sigma_surfaces"}
    assert (tmp_path / "out/emissivity_rows.csv").is_file()
    # Re-extracting the new entry with the same constants gives the same curve.
    again = app_cal.emissivity(entry=out.entry.id, registry=registry, camera_id=CAMERA.id)
    np.testing.assert_allclose(again.extraction.eps, rows.eps, rtol=1e-12)
    # The entry keeps its valid rows only, so the 1 sigma's 60 blocks (and their mean air
    # and mirror temperatures) differ a little from the first extraction's.
    np.testing.assert_allclose(again.extraction.sigma, rows.eps_1sigma, rtol=1e-4)
    assert not again.notes  # the surfaces term was in the table
