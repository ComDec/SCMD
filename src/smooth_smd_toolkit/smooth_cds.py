# SPDX-License-Identifier: GPL-3.0-or-later
"""Smooth-CDS using the published SMD radii and surface tensions."""

import numpy as np

from . import smooth_cds_core as core
from .smd_parameters import RAD, charge, radii, resolve_solvent, solvent_db, tensions
from .smooth_cds_core import (
    KC,
    B,
    Jet,
    gaussian_direct,
    gaussian_series,
    gaussian_switch,
    switch,
)

__all__ = [
    "KC",
    "RAD",
    "B",
    "Jet",
    "areas",
    "charge",
    "evaluate",
    "gaussian_direct",
    "gaussian_series",
    "gaussian_switch",
    "main",
    "radii",
    "solvent_db",
    "switch",
    "tensions",
]


def areas(symbols, x, zeta=0.10, ng=5810, kind="gaussian", order=2):
    """Return per-atom surface areas and Cartesian derivatives in angstrom units."""
    return core.areas(radii(symbols), x, zeta, ng, kind, order)


def evaluate(
    symbols,
    coords_bohr,
    solvent="N,N-dimethylacetamide",
    zeta=0.10,
    ng=5810,
    kind="gaussian",
    order=2,
):
    """Return CDS energy in hartrees and requested derivatives with respect to bohrs."""
    rad = radii(symbols)
    x, _ = core.validate_geometry(
        np.asarray(coords_bohr, dtype=float) * B, rad, zeta, kind, order
    )
    return core.evaluate(
        rad, coords_bohr, tensions(symbols, x, solvent, order), zeta, ng, kind, order
    )


def main(argv=None, prog=None):
    from .cli import _run

    return _run(_main, argv, prog or "scmd eval")


def _main(argv, prog):
    import argparse

    from .cli import emit, output_options
    from .pyscf_adapter import _preflight
    from .smd_pin_audit import read_xyz

    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("xyz", help="XYZ geometry in Angstrom")
    parser.add_argument(
        "--solvent",
        default="N,N-dimethylacetamide",
        help="SMD solvent name (default: DMA)",
    )
    parser.add_argument(
        "--zeta",
        type=float,
        default=0.10,
        help="Smoothing width in Angstrom (Gaussian width or quintic half-width; default: 0.10)",
    )
    parser.add_argument(
        "--ng", type=int, default=5810, help="Lebedev grid size (default: 5810)"
    )
    parser.add_argument(
        "--kind",
        choices=("gaussian", "quintic", "erf_radial"),
        default="gaussian",
        help="Surface switch (default: gaussian)",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=5e-6,
        help="Rotational RMS limit (default: 5e-6)",
    )
    output_options(parser)
    args = parser.parse_args(argv)
    symbols, x = read_xyz(args.xyz)
    options = {
        "solvent": resolve_solvent(args.solvent),
        "zeta": args.zeta,
        "ng": args.ng,
        "kind": args.kind,
    }
    report, (e, g, h) = _preflight(
        symbols, x / B, options, rms_tolerance=args.tolerance
    )
    result = {
        "energy_Eh": e,
        "gradient_Eh_bohr": g.tolist(),
        "hessian_Eh_bohr2": h.tolist(),
        "model": {
            "solvent": options["solvent"],
            "kind": args.kind,
            "zeta_A": args.zeta,
            "ng": args.ng,
        },
        "preflight": report,
    }
    status = "passed" if report["passed"] else "failed"
    emit(
        args,
        result,
        f"{len(symbols)} atoms in {options['solvent']} | Smooth-CDS {e:.12g} Eh\n"
        f"Rotation check {status} | worst RMS {report['worst_rot_rms']:.4g} (limit {args.tolerance:g})",
    )
    return 0 if report["passed"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
