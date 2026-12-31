# SPDX-License-Identifier: GPL-3.0-or-later
"""Find near-tangent SMD spheres in XYZ files and compute force jumps."""

import argparse
import glob
import hashlib
from pathlib import Path

import numpy as np
from scipy.stats import binom

from .smd_parameters import (
    ELEMENTS,
    KC,
    RAD,
    B,
    radii,
    resolve_solvent,
    solvent_db,
    tensions,
)

__all__ = [
    "ELEMENTS",
    "KC",
    "RAD",
    "B",
    "audit_files",
    "audit_structure",
    "cli",
    "main",
    "radii",
    "read_xyz",
    "solvent_db",
    "summarize",
    "tensions",
]


def read_xyz(path):
    """Read one XYZ frame with finite coordinates in angstroms."""
    lines = Path(path).read_text().rstrip().splitlines()
    try:
        n = int(lines[0])
    except (IndexError, ValueError) as exc:
        raise ValueError("Invalid XYZ atom count") from exc
    if n < 1 or len(lines) != n + 2:
        raise ValueError("Invalid XYZ atom count")
    atoms = [line.split() for line in lines[2 : n + 2]]
    if any(len(a) < 4 for a in atoms):
        raise ValueError("XYZ requires symbol and three coordinates")
    s = [a[0].capitalize() for a in atoms]
    x = np.array([[float(v) for v in a[1:4]] for a in atoms])
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite coordinates")
    return s, x


def _validate_tol(tol):
    if (
        not isinstance(tol, (int, float, np.integer, np.floating))
        or not 0 < tol <= 0.02
    ):
        raise ValueError("tol must be positive and at most 0.02 A")


def audit_structure(symbols, coords, solvent="dma", tol=0.001, *, max_gap=0.1):
    """Classify near-tangent spheres and report the signed force discontinuity."""
    _validate_tol(tol)
    if not tol <= max_gap < np.inf:
        raise ValueError("Expected 0 < tol <= max_gap, both finite")
    x = np.asarray(coords, dtype=float)
    if x.shape != (len(symbols), 3) or not np.isfinite(x).all():
        raise ValueError("Invalid coordinates")
    r = radii(symbols)
    symbols = [s.strip().capitalize() for s in symbols]
    sig = [t.v for t in tensions(symbols, x, resolve_solvent(solvent), order=0)]
    pairs = []
    for i in range(len(x)):
        for j in range(i):
            d = float(np.linalg.norm(x[i] - x[j]))
            gap = d - r[i] - r[j]
            if abs(gap) > max_gap:
                continue
            point = (r[j] * x[i] + r[i] * x[j]) / (r[i] + r[j])
            clearance = np.linalg.norm(x - point, axis=1) - r
            clearance[[i, j]] = np.inf
            c = float(np.min(clearance))
            classification = (
                "degenerate" if abs(c) <= 1e-12 else "exposed" if c > 0 else "buried"
            )
            exposed = classification == "exposed"
            jump = float(
                2 * np.pi * r[i] * r[j] / (r[i] + r[j]) * (sig[i] + sig[j]) / 1000
            )
            pairs.append(
                {
                    "atoms_1based": [j + 1, i + 1],
                    "elements": [symbols[j], symbols[i]],
                    "signed_gap_A": float(gap),
                    "abs_gap_A": float(abs(gap)),
                    "tangency_point_A": point.tolist(),
                    "third_sphere_clearance_A": c if np.isfinite(c) else None,
                    "exposed": bool(exposed),
                    "classification": classification,
                    "near": bool(abs(gap) < tol),
                    "sigma_total_cal_mol_A2": [float(sig[j]), float(sig[i])],
                    "force_jump_kcal_mol_A": jump,
                    "force_jump_Eh_bohr": jump * B / KC,
                    "pinning_risk": bool(
                        abs(gap) < tol and exposed and sig[i] + sig[j] < 0
                    ),
                }
            )
    return {"pairs": pairs, "n_atoms": len(x), "max_gap_A": float(max_gap)}


def summarize(records, tol=0.001):
    """Compare contact counts with the local absolute-gap sideband."""
    _validate_tol(tol)
    if any(not record.get("max_gap_A", 0.1) >= 0.1 for record in records):
        raise ValueError("max_gap_A must cover the full 0.10 A sideband")
    out = {
        "structure_count": len(records),
        "tol_A": tol,
        "null_probability": tol / (0.08 + tol),
    }
    for label in ["exposed", "buried", "degenerate"]:
        groups = [
            [p["abs_gap_A"] for p in z["pairs"] if p["classification"] == label]
            for z in records
        ]
        a = np.array([gap for group in groups for gap in group])
        k = int(np.sum(a < tol))
        bg = int(np.sum((a > 0.02) & (a < 0.1)))
        edges = np.arange(0, 0.050001, 0.001)
        out[label] = {
            "near_count": k,
            "contact_count": len(a),
            "unique_near_structure_count": sum(
                any(gap < tol for gap in group) for group in groups
            ),
            "conditional_binomial_mean": (k + bg) * tol / (0.08 + tol),
            "sideband_count": bg,
            "sideband_expected": bg * tol / 0.08,
            "conditional_binomial_p": float(
                binom.sf(k - 1, k + bg, tol / (0.08 + tol))
            ),
            "histogram_edges_A": edges.tolist(),
            "histogram_counts": np.histogram(a, edges)[0].tolist(),
        }
    for key in (
        "sideband_expected",
        "conditional_binomial_mean",
        "conditional_binomial_p",
    ):
        out["degenerate"].pop(key)
    return out


def audit_files(files, solvent="dma", tol=0.001):
    """Audit each distinct XYZ file and summarize its contacts across the collection."""
    _validate_tol(tol)
    if isinstance(files, (str, Path)):
        files = [files]
    records = []
    unique = {}
    for f in map(Path, files):
        unique.setdefault(f.resolve(), f)
    for f in sorted(unique.values()):
        s, x = read_xyz(f)
        a = audit_structure(s, x, solvent, tol)
        a.update(
            path=str(f),
            sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
        )
        records.append(a)
    return {
        "summary": summarize(records, tol),
        "structures": records,
        "solvent": solvent,
    }


def main(argv=None, prog=None):
    from .cli import emit, output_options

    p = argparse.ArgumentParser(prog=prog or "scmd audit", description=__doc__)
    p.add_argument("xyz", nargs="+", help="XYZ paths/globs")
    p.add_argument("--solvent", default="dma", help="SMD solvent name (default: DMA)")
    p.add_argument(
        "--tol",
        type=float,
        default=0.001,
        help="Contact tolerance in Angstrom (0 < tol <= 0.02, default: 0.001)",
    )
    output_options(p)
    args = p.parse_args(argv)
    files = []
    for pattern in args.xyz:
        found = glob.glob(pattern, recursive=True)
        if not found:
            raise ValueError("No matches: " + pattern)
        files += found
    result = audit_files(files, args.solvent, args.tol)
    summary = result["summary"]
    counts = ", ".join(
        f"{summary[k]['near_count']} {k}" for k in ("exposed", "buried", "degenerate")
    )
    emit(
        args,
        result,
        f"Structures: {summary['structure_count']} | contacts within {args.tol:g} Å: {counts}",
    )
    return result


def cli(argv=None, prog=None):
    """Return the console exit status."""
    from .cli import _run

    return _run(main, argv, prog)


if __name__ == "__main__":
    raise SystemExit(cli())
