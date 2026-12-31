# SPDX-License-Identifier: GPL-3.0-or-later
"""Scan two oxygen spheres through external tangency in DMA."""

import numpy as np

from smooth_smd_toolkit import evaluate
from smooth_smd_toolkit.smd_parameters import KC, B, radii, tensions

symbols = ["O", "O"]
radius = radii(symbols)[0]
contact = 2 * radius
sigma = tensions(symbols, [[0, 0, 0], [contact, 0, 0]], "dma", order=0)[0].v


def binary_sasa(gap):
    # For negative gaps, each sphere loses a cap of height -gap/2.
    return 8 * np.pi * radius**2 + 2 * np.pi * radius * min(gap, 0)


def energies(gap):
    xyz = np.array([[0, 0, 0], [contact + gap, 0, 0]])
    smooth = evaluate(symbols, xyz / B, solvent="dma", order=0)
    return np.array([sigma * binary_sasa(gap) / 1000, smooth * KC])


print(
    f"O–O contact at {contact:.2f} Å in DMA. Energy in kcal/mol, force in kcal/mol/Å."
)
print("gap (Å)  binary SASA (Å²)    binary E   smooth E    binary F   smooth F")
step = 1e-5
# Skip zero gap because the one-sided binary forces differ.
for gap in [-0.05, -0.04, -0.03, -0.02, -0.01, -0.002, 0.002, 0.01, 0.02, 0.03, 0.04, 0.05]:
    sharp, smooth = energies(gap)
    force = (energies(gap - step) - energies(gap + step)) / (2 * step)
    print(
        f"{gap:+.3f}   {binary_sasa(gap):14.6f}   {sharp:10.6f} {smooth:10.6f}  {force[0]:10.6f} {force[1]:10.6f}"
    )
