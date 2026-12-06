"""Write the UMD CAPA instrument registry snapshot from production's own files.

The snapshot under ``src/capa_analyze/instrument/data/umd_capa/`` holds the
values the research repo's production chain used, copied bit for bit:

- the 2026-10 blackbody fit (capa-tools
  ``examples/output/blackbody_2026-10/blackbody_calibration_2026-10.json``);
- the mirror reflectance and its 1 sigma (capa-tools ``EnvironmentConfig.rho``
  and ``examples/macfp_environment.SIGMA_RHO``);
- the MDH_5 paint-emissivity extraction (research repo
  ``charts/capa/mdh5/extract_emissivity.{csv,json}``), valid rows only;
- the NI 9214 offsets (``scripts/gas_temp_tools/probe_config.toml``);
- the 3 mm-emitter view factors of the fraction-table background
  (``charts/capa/ir_uncertainty/view_factors.json``);
- the cavity's measured dimensions, read by name from the research repo's
  parameter ledger (``scripts/capa_thermal/parameters.toml``, ``[geometry]``).

The SLUG_r1 entries are not written here and are left as they are:
``emissivity/paint_slug_r1`` and ``emissivity/paint_slug_r1_camera``
(``capa-analyze calibrate emissivity --from-bundle``, the second with the
run's own camera bands as its background; runs from 2026-11-09) and
``emissivity/paint_slug_r1_bands`` (the first's rows with a band table's
background).

Run it from the repository root with the research repo and capa-tools beside
this checkout::

    uv run python tools/registry/build_umd_capa.py [--research PATH] [--capa-tools PATH]

It writes nothing outside the snapshot folder.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import tomllib
from pathlib import Path

import tomli_w

HERE = Path(__file__).resolve().parents[2]
OUT = HERE / "src" / "capa_analyze" / "instrument" / "data" / "umd_capa"

PAINT_COLUMNS = (
    "t_s",
    "T_tc_K",
    "s_tot",
    "s_tot_sem",
    "eps",
    "eps_1sigma",
    "T_amb_eff_K",
    "T_atm_K",
    "T_mirror_K",
)

# capa-tools EnvironmentConfig and examples/macfp_environment.py; the
# fraction table of capa-tools processing/environment.py.
RHO = 0.9783
SIGMA_RHO = 0.002
FRAC_T_SAMPLE_C = [76.0, 128.0, 178.0, 224.0, 273.0, 322.0, 373.0, 425.0, 465.0]
FRAC_INSULATION = [0.286, 0.355, 0.381, 0.406, 0.432, 0.458, 0.479, 0.500, 0.515]
FRAC_SAMPLE_HOLDER = [0.147, 0.187, 0.202, 0.220, 0.238, 0.257, 0.281, 0.308, 0.326]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, data: dict[str, object], header: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(f"# {line}\n" if line else "#\n" for line in header.splitlines())
    path.write_text(text + "\n" + tomli_w.dumps(data), encoding="utf-8")


def camera(capa_tools: Path) -> None:
    src = capa_tools / "examples/output/blackbody_2026-10/blackbody_calibration_2026-10.json"
    raw = json.loads(src.read_text())
    rec = raw["recommended"]
    fit = raw["fit_summary"][rec]
    data = {
        "id": "E40_49033158/2026-10_blackbody",
        "kind": "camera",
        "measured_on": "2026-10-11",
        "applies_from": "2025-01-01",
        "description": (
            "Blackbody fit of the E40, 3 parameters (R1, O, B) on the 0 to 650 C range "
            "block; mirror session 2026-10-08, direct session 2026-10-11. Production "
            "applies it to every run."
        ),
        "source": {
            "file": "capa-tools examples/output/blackbody_2026-10/"
            "blackbody_calibration_2026-10.json",
            "sha256": _sha256(src),
        },
        "camera": {"model": "FLIR E40", "serial": "49033158", "lens": "FOL18"},
        "range_k": [273.15, 923.15],
        "factory": {k: float(v) for k, v in raw["factory"].items()},
        "response": {k: float(v) for k, v in raw["recommended_cal"].items()},
        "fitted": list(fit["params"]),
        "covariance": [[float(v) for v in row] for row in fit["param_covariance"]],
        "rms_kelvin": float(fit["rms_kelvin"]),
    }
    _write(
        OUT / "camera/E40_49033158/2026-10_blackbody.toml",
        data,
        "Camera response: the recommended blackbody fit, its covariance and fit rms.\n"
        "Written by tools/registry/build_umd_capa.py; do not edit by hand.",
    )


def mirror() -> None:
    data = {
        "id": "mirror/2026-10-12",
        "kind": "mirror",
        "measured_on": "2026-10-11",
        "applies_from": "2025-01-01",
        "description": (
            "Fold mirror (Thorlabs protected gold, -M01) reflectance in the E40 band, "
            "measured from seven mirror and direct blackbody pairs; flat in source "
            "temperature and angle, so one constant serves every term of the chain."
        ),
        "source": {
            "file": "capa-tools src/capa/config.py EnvironmentConfig.rho, "
            "examples/macfp_environment.py SIGMA_RHO",
        },
        "rho": RHO,
        "sigma_rho": SIGMA_RHO,
    }
    _write(
        OUT / "mirror/2026-10-12.toml",
        data,
        "Mirror reflectance. Written by tools/registry/build_umd_capa.py.",
    )


def emissivity(research: Path) -> None:
    src_csv = research / "charts/capa/mdh5/extract_emissivity.csv"
    src_json = src_csv.with_suffix(".json")
    meta = json.loads(src_json.read_text())
    rows = list(csv.DictReader(src_csv.open(newline="")))
    kept = [r for r in rows if r["valid"] == "True"]
    out_csv = OUT / "emissivity/paint_mdh5.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(PAINT_COLUMNS)
        for r in kept:
            values = [float(r[c]) for c in PAINT_COLUMNS]
            if not all(math.isfinite(v) for v in values):
                raise SystemExit(f"non-finite value in a valid row: {r}")
            w.writerow([repr(v) for v in values])
    data = {
        "id": "emissivity/paint_mdh5",
        "kind": "emissivity",
        "measured_on": "2026-08-19",
        "applies_from": "2025-01-01",
        "description": (
            "Paint emissivity transfer of the back-face retrieval: the MDH_5 copper-slug "
            "extraction (valid rows), with the cavity-field background. Production applies "
            "it to every run."
        ),
        "source": {
            "file": "research repo charts/capa/mdh5/extract_emissivity.csv",
            "sha256": _sha256(src_csv),
            "metadata": "research repo charts/capa/mdh5/extract_emissivity.json",
            "metadata_sha256": _sha256(src_json),
        },
        "table": out_csv.name,
        "calibration": "E40_49033158/2026-10_blackbody",
        "rho": float(meta["rho_mirror"]),
        "rh_percent": float(meta["rh_percent"]),
        "distance_m": float(meta["distance_m"]),
        "rows": len(kept),
    }
    _write(
        OUT / "emissivity/paint_mdh5.toml",
        data,
        "Paint emissivity extraction. Written by tools/registry/build_umd_capa.py.\n"
        "The table holds the valid rows of production's extraction, values as printed.",
    )


def thermocouples(research: Path) -> None:
    src = research / "scripts/gas_temp_tools/probe_config.toml"
    cfg = tomllib.loads(src.read_text())["daq_offsets"]
    names = {"inner_wall": "Inner Wall Temperature", "outer_wall": "Outer Wall Temperature"}
    data = {
        "id": "thermocouples/ni9214",
        "kind": "thermocouples",
        "measured_on": "2026-08-05",
        "applies_from": "2025-01-01",
        "description": (
            "NI 9214 corrections: the cold-junction error of the module (every timing mode) "
            "and the fixed high-speed channel offsets, removed in the emf domain. Not for "
            "the heater controller."
        ),
        "source": {
            "file": "research repo scripts/gas_temp_tools/probe_config.toml",
            "sha256": _sha256(src),
        },
        "apply_modes": list(cfg["apply_modes"]),
        "default_type": cfg["default_type"],
        "default_k_uv": float(cfg["default_K_uV"]),
        "cold_junction_error_k": float(cfg["cold_junction_error_K"]),
        "cold_junction_ref_c": float(cfg["cold_junction_ref_C"]),
        "roles": {
            role: {
                "type": cfg.get("types", {}).get(name, cfg["default_type"]),
                "high_speed_uv": float(cfg["uV"][name]),
            }
            for role, name in names.items()
        },
    }
    _write(
        OUT / "thermocouples/ni9214.toml",
        data,
        "NI 9214 thermocouple corrections. Written by tools/registry/build_umd_capa.py.",
    )


# The cavity's dimensions in the research repo's parameter ledger, by the rig's
# key for them. The ledger gives metres (kilograms for the mass).
CAVITY_LEDGER = {
    "cup_depth_mm": "cup_depth",
    "cup_floor_thickness_mm": "cup_floor_thickness",
    "cup_floor_bore_mm": "cup_bottom_flange_id",
    "holder_bore_mm": "holder_bore_d",
    "holder_bore_depth_mm": "holder_bore_depth",
    "holder_od_mm": "holder_od",
    "ring_bore_nominal_mm": "ring_id",
    "tube_bore_mm": "cooled_bore_d",
    "tube_length_mm": "cooled_len_cavity",
    "anchor_bore_mm": "copper_ring_id",
    "anchor_od_mm": "copper_ring_od",
    "anchor_thickness_mm": "copper_ring_thickness",
    "anchor_mass_g": "copper_ring_mass",
}


def _committed_bytes(repo: Path, rel: str) -> bytes:
    """Read the committed bytes of ``rel`` at ``HEAD`` in ``repo``."""
    return subprocess.run(
        ["git", "-C", str(repo), "show", f"HEAD:{rel}"],
        check=True,
        capture_output=True,
    ).stdout


def cavity(research: Path) -> tuple[dict[str, object], str]:
    """The cavity's dimensions, mm, each with its source, and the committed ledger's digest."""
    raw = _committed_bytes(research, "scripts/capa_thermal/parameters.toml")
    ledger = tomllib.loads(raw.decode("utf-8"))["geometry"]
    values: dict[str, object] = {}
    sources: dict[str, str] = {}
    for key, name in CAVITY_LEDGER.items():
        item = ledger[name]
        values[key] = round(float(item["value"]) * 1e3, 6)
        sources[key] = f"research ledger [geometry.{name}], {item['source']}"
    values["holder_outer_chamfer_mm"] = 0.5
    sources["holder_outer_chamfer_mm"] = "about 0.5 mm, estimated by eye (2026-11-27); not measured"
    values["holder_corner_visible_mm"] = 36.2
    sources["holder_corner_visible_mm"] = (
        "the holder bore's camera-side corner at 79.49 px (SLUG_r1) and 79.50 px "
        "(TARGETA_r1), 0.831 of the outer edge's radius, at the holder's underside; "
        "the corner is rounded by about 0.3 mm (holder photographs)"
    )
    sources["ring_bore_nominal_mm"] += (
        "; punched, fitted on every run (64.7 to 66.0 mm on the fifteen wood runs of 2026-11, their median 65.0; SLUG_r1 65.6)"
    )
    values["sources"] = sources
    return values, hashlib.sha256(raw).hexdigest()


def camera_view() -> dict[str, object]:
    """The camera's view of the cavity, measured on the bundle runs' setup."""
    return {
        "blur_sigma_px": 1.05,
        "slant_px_per_mm": [0.0, 0.0456],
        "side_sectors_deg": [[145.0, 210.0], [335.0, 20.0]],
        "rod_sectors_deg": [],
        "holder_edge_tolerance_px": 1.0,
        "sigmas": {
            "blur_px": 0.1,
            "slant_px": 0.3,
            "camera_distance_mm": 13.0,
            "bore_taper_mm": 0.2,
        },
        "sources": {
            "blur_sigma_px": "TARGETA_r1 bar edges 0.87 px at the centre rising to 1.0 to "
            "1.1 px at the opening's radius, holder edges 1.0 to 1.1 px; fits with the blur "
            "free on SLUG_r1 1.04 to 1.08 px",
            "slant_px_per_mm": "the holder edge's centre 1.4 to 1.6 px below the disc's on "
            "seven November 2026 runs: 1.5 px over 32.89 mm of depth (40.14 mm holder edge "
            "to 7.25 mm coupon face), along the image's y",
            "side_sectors_deg": "the mirror's clean sectors for the holder's underside, from "
            "its warming by azimuth (research repo ir_band_geometry.py, 2026-07-23)",
            "rod_sectors_deg": "not measured; the three support rods show in the holder "
            "photographs",
            "holder_edge_tolerance_px": (
                "each run takes its own image scale from its holder edge: the camera moves and "
                "is refocused a little between sessions (the edge at 95.64 to 95.85 px on the "
                "runs of 2026-11 and SLUG_r1, the holder bore's corner following within 0.1 "
                "px); about 1 % further off means another setup"
            ),
            "sigmas": "blur: edge widths across the image; slant: the spread over runs; "
            "camera distance: 0.5 mm on the holder edge's depth and the edge's 0.2 px; "
            "bore taper: not measured (ring photographs at both faces would)",
        },
    }


def rig(research: Path) -> None:
    cavity_facts, ledger_sha = cavity(research)
    vf_src = research / "charts/capa/ir_uncertainty/view_factors.json"
    vf = {k: float(v) for k, v in json.loads(vf_src.read_text()).items()}
    data = {
        "id": "rig/umd_capa",
        "kind": "rig",
        "measured_on": "2026-07-23",
        "applies_from": "2025-01-01",
        "description": "The UMD CAPA rig: optical path, segmentation imager, fraction table, "
        "image scale, foil, the cavity under the face and the camera's view of it.",
        "source": {
            "file": "capa-tools src/capa/config.py, src/capa/processing/environment.py; "
            "research repo charts/capa/ir_uncertainty/view_factors.json; "
            "research repo scripts/capa_thermal/parameters.toml",
            "view_factors_sha256": _sha256(vf_src),
            "ledger_sha256": ledger_sha,
        },
        "optical_path": {
            "kind": "mirror",
            "distance_m": 0.3,
            "rh_percent_default": 22.0,
            "t_atm_k_default": 295.25,
            "t_amb_k_default": 295.15,
        },
        "segmentation_imager": {
            "emissivity": 1.0,
            "atmosphere_k": 296.15,
            "distance_m": 0.3,
            "relative_humidity": 0.20,
            "reflected_k": 296.15,
            "external_optics_k": 296.15,
            "external_optics_transmission": 0.99,
        },
        "fraction_table": {
            "t_sample_c": FRAC_T_SAMPLE_C,
            "insulation": FRAC_INSULATION,
            "sample_holder": FRAC_SAMPLE_HOLDER,
            "view_factors": vf,
            "receiver": "3 mm emitter at the disc centre (pre-2026-07-23 geometry)",
        },
        "image_scale": {
            "mm_per_px": 0.4912,
            "reference_depth_mm": 12.0,
            "camera_distance_mm": 393.4,
            "back_layer_mm": 0.25,
            "source": "painted-bar target TARGETA_r1 (2026-12-05): bars 1 to 3 at 65.40 px, "
            "31.95 mm by photograph, grown 0.55 % at 270.6 C, face 12 mm below the cup's top; "
            "camera distance from the holder's 87.2 mm outer edge (95.6 px), seen at the top "
            "of its 0.5 mm chamfer, 25 + 0.889 + 14.75 - 0.5 = 40.14 mm below the cup's top, "
            "28.14 mm below the face; back layer: Resbond 904, 0.19 to 0.29 mm from its mass "
            "at 2700 kg/m3, and the foil",
        },
        "foil": {
            "material": "C11000 copper, annealed (110-ANN)",
            "thickness_um": 12.7,
            "density_kg_m3": 8960.0,
            "cp_j_kgk": 385.0,
            "k_293_w_mk": 391.0,
        },
        "cavity": cavity_facts,
        "camera_view": camera_view(),
    }
    _write(
        OUT / "rig.toml",
        data,
        "Rig profile. Written by tools/registry/build_umd_capa.py.",
    )


def timeline() -> None:
    data = {
        "id": "timeline/umd_capa",
        "kind": "timeline",
        "measured_on": "2026-11-09",
        "applies_from": "2025-01-01",
        "description": "Dated apparatus facts.",
        "facts": [
            {
                "from": "2026-11-09",
                "fact": "holder painted",
                "note": "the paint emissivity transfer (MDH_5) applies from here",
            }
        ],
    }
    _write(OUT / "timeline.toml", data, "Dated apparatus facts.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--research", type=Path, default=HERE.parent / "oxidative_pyrolysis")
    ap.add_argument("--capa-tools", type=Path, default=HERE.parent / "capa-tools")
    args = ap.parse_args()
    camera(args.capa_tools)
    mirror()
    emissivity(args.research)
    thermocouples(args.research)
    rig(args.research)
    timeline()
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
