# SPDX-License-Identifier: GPL-3.0-or-later
"""Reproduce contact diagnostics, fixed-geometry turnover rates and analytical limits."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from smooth_smd_toolkit import FluxModel, audit_structure, evaluate
from smooth_smd_toolkit.equilibrium_kinetics import apparent_kie
from smooth_smd_toolkit.pyscf_adapter import rotational_preflight
from smooth_smd_toolkit.smd_pin_audit import read_xyz
from smooth_smd_toolkit.smooth_cds_core import KC, B

HERE = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def heavy_rmsd(symbols, x, y):
    """Kabsch alignment with proper rotations only."""
    mask = np.asarray(symbols) != "H"
    a, b = (v[mask] - v[mask].mean(axis=0) for v in (x, y))
    u, _, vt = np.linalg.svd(a.T @ b)
    u[:, -1] *= np.sign(np.linalg.det(u @ vt))
    return float(np.sqrt(np.mean(np.sum((a @ u @ vt - b) ** 2, axis=1))))


def contacts():
    results = {}
    references = {
        "pd_oac2_2pyridone_dma": (0.006772, {(15, 18), (8, 37)}, {(1, 32)}),
        "pd_oac_pyo_dma": (0.005243, {(18, 28)}, set()),
    }
    for name, (target, exposed, buried) in references.items():

        def load(label, expected, name=name, buried=buried):
            symbols, x = read_xyz(HERE / "contact_geometries" / f"{name}_{label}.xyz")
            pairs = audit_structure(symbols, x)["pairs"]
            near = {
                tuple(p["atoms_1based"]): p["classification"]
                for p in pairs
                if p["near"]
            }
            wanted = dict.fromkeys(expected, "exposed") | dict.fromkeys(
                buried, "buried"
            )
            require(near == wanted, f"{name} {label}: expected {wanted}, got {near}")
            return symbols, x

        symbols, x = load("legacy_stalled", exposed)
        other, y = load("smooth_min", set())
        require(symbols == other, f"{name}: atom order differs between geometries")
        rmsd = heavy_rmsd(symbols, x, y)
        require(
            abs(rmsd - target) < 1e-4,
            f"{name}: heavy-atom RMSD {rmsd} A, expected {target} A",
        )

        report = rotational_preflight(symbols, y / B, solvent="dma")
        h = evaluate(symbols, y / B, solvent="dma")[2]
        asym = float(np.max(abs(h - h.T)))
        row_sum = float(np.linalg.norm(h - h.T, ord=np.inf))
        require(report["passed"], f"{name}: rotation check failed")
        require(
            asym < 1e-12 and row_sum < 1e-12,
            f"{name}: Hessian asymmetry max {asym}, maximum row sum {row_sum}",
        )
        results[name] = {
            "legacy_near": len(exposed),
            "smooth_near": 0,
            "heavy_rmsd_A": rmsd,
            "smooth_buried": len(buried),
            "max_rot_rms_Eh_bohr": report["worst_rot_rms"],
            "hessian_asymmetry_Eh_bohr2": asym,
            "hessian_asymmetry_inf_Eh_bohr2": row_sum,
        }
    return results


def kinetics():
    data = json.loads((HERE / "kinetics/octene_homocoupling_12models.json").read_text())
    b = data["totals_M"]
    temp = data["temperature_K"]
    rt = 8.31446261815324 * temp / 4184
    log_prefactor = math.log(1.380649e-23 * temp * 3600 / 6.62607015e-34)
    species = data["species"]
    require(
        len(species) == 25 and b[3] == 3.9 and temp == 373.15,
        "Unexpected inventory or conditions",
    )
    for name, row in species.items():
        cds = row["cds_kcal_mol"]
        require(
            abs(cds["smooth"] - cds["legacy"] - cds["kernel"]) < 1e-12
            and abs(cds["element"] + cds["kernel"] - cds["total"]) < 1e-12,
            f"Inconsistent CDS shifts for {name}",
        )
    results = {}
    for label, expected in data["reference"].items():
        functional, view = label.split("/")
        model = data["views"][view]
        states = model["equilibrium"] + model["rate_states"]
        G = {
            k: r["electronic_Eh"][functional]
            + (
                r["Gcorr"]
                + (0.5 * temp * r["trans_entropy_1M_Eh_K"] if view == "B" else 0.0)
            )
            for k, r in species.items()
        }
        # Component reference energies in the same order as the analytical totals.
        refs = [
            G["trans-Pd(OAc)2(DMA)2"] - 2 * G["DMA"],
            min(G["2-PyOH"], G["2-pyridone"]),
            G["DMA"],
            G["1-octene"],
            G["HOAc"],
        ]
        a, t = np.array(model["A"]), np.array(model["T"])
        nominal = np.array(
            [
                KC
                * math.fsum([G[k]] + [-v * n for v, n in zip(refs, col, strict=True)])
                for k, col in zip(states, np.vstack((a.T, t)), strict=True)
            ]
        )
        rates = []
        seed = [-42, -7, 0.5, 1.3, -3]
        # Both surfaces include the Pd element correction. Only the second
        # replaces the legacy contact kernel on the same fixed geometries.
        for correction in ("element", "total"):
            shifts = [species[k]["cds_kcal_mol"][correction] for k in states]
            g, h = np.split((nominal + shifts) / rt, [a.shape[1]])
            result = FluxModel(a, g, t, h, log_prefactor).evaluate(b, y0=seed)
            seed = result["state"].y
            rates.append(math.exp(result["log_rate"] - math.log(b[0])))
        legacy, smooth = rates
        pct = 100 * (smooth / legacy - 1)
        errors = abs(np.array([legacy, smooth, pct]) / expected - 1)
        require(
            max(errors) < 1e-9 and abs(pct) < 3,
            f"{label}: relative errors {errors}, shift {pct}%",
        )
        results[label] = {
            "legacy_per_h": legacy,
            "smooth_per_h": smooth,
            "change_pct": pct,
            "max_relative_error": float(max(errors)),
        }
    require(len(results) == 12, "Expected twelve kinetic models")
    return results


def analytical():
    # C-H external tangency of two parallel methane tetrahedra in DMA.
    radius = 1.09
    angles = np.arange(3) * 2 * np.pi / 3
    ring = (
        np.column_stack(
            (np.ones(3), np.sqrt(8) * np.cos(angles), np.sqrt(8) * np.sin(angles))
        )
        / 3
    )
    methane = radius * np.vstack(([0, 0, 0], [-1, 0, 0], ring))
    coords = np.vstack((methane, methane + [4.79, 0, 0]))
    (pair,) = audit_structure(list("CHHHH") * 2, coords)["pairs"]
    jump = pair["force_jump_Eh_bohr"]
    ideal = (
        2
        * math.pi
        * 2.1
        * 1.6
        / 3.7
        * (125.8534 - 18.575779669009687)
        * B
        / (1000 * KC)
    )
    require(
        pair["atoms_1based"] == [1, 7]
        and pair["exposed"]
        and pair["near"]
        and abs(ideal - 0.0005161873993718663) < 1e-17
        and abs(jump - 0.0005161874008535742) < 1e-17,
        "Methane force-jump coefficient differs from the reference value",
    )

    def model(k, rate):
        return FluxModel([[1, 2]], [0, -math.log(k)], [[1]], [-math.log(rate)])

    light, heavy = model(10, 2), model(40, 1)
    checks = []
    for c in (1e-14, 0.1, 1e24):

        def monomer(k, c=c):
            return 2 * c / (1 + math.sqrt(1 + 8 * k * c))

        m = monomer(10)
        order = light.evaluate([c], [c])["order"]
        kie = apparent_kie(light, [c], heavy, [c])
        require(
            abs(order - (1 + 20 * m) / (1 + 40 * m)) < 1e-12
            and abs(kie - 2 * m / monomer(40)) < 1e-12,
            "Monomer-dimer order or isotope effect",
        )
        checks.append({"total_M": c, "order": order, "kie": kie})
    return {
        "ideal_jump_Eh_bohr": ideal,
        "parameter_jump_Eh_bohr": jump,
        "monomer_dimer": checks,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json", action="store_true", help="Write machine-readable results to stdout"
    )
    args = parser.parse_args(argv)
    report = {
        "contacts": contacts(),
        "kinetics": kinetics(),
        "analytical": analytical(),
    }
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    for name, row in report["contacts"].items():
        print(
            f"{name}  exposed {row['legacy_near']} -> {row['smooth_near']}  buried {row['smooth_buried']}  RMSD {row['heavy_rmsd_A']:.6f} Å  rotational RMS {row['max_rot_rms_Eh_bohr']:.3g}"
        )
    print("Model              Legacy (1/h)  Smooth-CDS (1/h)    Change")
    for name, row in report["kinetics"].items():
        print(
            f"{name:18} {row['legacy_per_h']:12.7g}  {row['smooth_per_h']:15.7g}  {row['change_pct']:+8.4f}%"
        )
    jumps = report["analytical"]
    print(
        f"Methane force jump (Eh/bohr): parameters {jumps['parameter_jump_Eh_bohr']:.13g}, "
        f"analytical formula {jumps['ideal_jump_Eh_bohr']:.13g}"
    )
    print("Monomer-dimer order and isotope effects passed.")


if __name__ == "__main__":
    main()
