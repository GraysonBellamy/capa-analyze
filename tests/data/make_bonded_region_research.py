"""Write ``bonded_region_research.npz``: the research repo's bonded-region tests on the
synthetic back face of ``tests/unit/bonded_scene.py``.

Run with the research repo and its dependencies, from this repository's root::

    uv run --no-project --with numpy --with scipy --with pandas --with matplotlib \\
        python tests/data/make_bonded_region_research.py /path/to/oxidative_pyrolysis

It calls ``balance`` and ``classify`` of ``scripts/capa_backface_foil_balance.py``
(with the cube in place of the IR cache and no BC set, so the heater-off step uses
the foil's emissivity 0.917 and gap coefficient 5.22) and drops pieces under
100 mm² as ``fixed_region`` of ``capa_backface_region_review.py`` does: once judged
at heater-off (30 and 50 kW) and once at 250 s (70 kW, the record ending before the
heater moves).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
research = Path(sys.argv[1])
sys.path.insert(0, str(research / "scripts"))

import capa_backface_foil_balance as fb  # type: ignore[import-not-found]  # noqa: E402
from tests.unit import bonded_scene as bs  # noqa: E402

out: dict[str, np.ndarray] = {}
for tag, judge in (("off", None), ("early", 250.0)):
    d0 = {
        "t": bs.T_S,
        "T": bs.cube(),
        "rr": bs.rr_mm(),
        "px": bs.PX_MM,
        "cx": bs.CENTRE[1],
        "cy": bs.CENTRE[0],
        "t_off": bs.HEATER_OFF_S,
        "r_roi": bs.R_ROI_MM,
        "case": "synthetic",
    }
    fb.load = lambda run, d0=d0: dict(d0)
    fb.back_side = lambda case: None
    kt = fb.K_CU * 12.7e-6
    cf = fb.RHO_CU * fb.CP_CU * 12.7e-6
    d = fb.balance("synthetic", kt, cf)
    if judge is not None:
        keep = d["tg"] <= judge
        d.update(tg=d["tg"][keep], Tm=d["Tm"][keep], Q=d["Q"][keep], L=d["L"][keep])
        d["t_end"] = judge
    d = fb.classify(d)
    region = d["bonded"].copy()
    labels, n = ndi.label(region)
    if n:
        area = ndi.sum(region, labels, range(1, n + 1)) * bs.PX_MM**2
        region = np.isin(labels, 1 + np.flatnonzero(area >= 100.0))
    for key in ("interior", "loss", "t_event", "dev", "lost", "event", "behind", "lit"):
        out[f"{tag}_{key}"] = np.asarray(d[key])
    out[f"{tag}_off_in_record"] = np.asarray(d["off_in_record"])
    out[f"{tag}_region"] = region
commit = subprocess.run(
    ["git", "-C", str(research), "rev-parse", "--short", "HEAD"],
    capture_output=True,
    text=True,
    check=False,
).stdout.strip()
out["research_commit"] = np.asarray(commit)
np.savez_compressed(Path(__file__).with_name("bonded_region_research.npz"), **out)  # type: ignore[arg-type]
print("written with research commit", commit)
