# SPDX-License-Identifier: GPL-3.0-or-later
"""Run with python examples/quickstart.py after installation."""

import json
from pathlib import Path

from smooth_smd_toolkit import (
    FluxModel,
    audit_structure,
    evaluate,
    rotational_preflight,
)
from smooth_smd_toolkit.smd_pin_audit import read_xyz
from smooth_smd_toolkit.smooth_cds_core import B

here = Path(__file__).resolve().parent
symbols, x = read_xyz(here / "water.xyz")
energy = evaluate(symbols, x / B, solvent="dma", order=0)
print(f"Smooth-CDS energy (Eh) {energy:.12f}")
report = rotational_preflight(symbols, x / B, solvent="dma")
print(f"Rotation check passed: {report['passed']} (RMS {report['worst_rot_rms']:.3g})")
symbols, x = read_xyz(here / "sample_pinned_contact.xyz")
contact = audit_structure(symbols, x)["pairs"][0]
print("Exposed contact force jump (Eh/bohr)", contact["force_jump_Eh_bohr"])
data = json.loads((here / "monomer_dimer.json").read_text())
model = FluxModel(data["A"], data["g"], data["T"], data["h"], data["log_prefactor"])
print("Monomer-dimer order", model.evaluate(data["b"], data["db"])["order"])
