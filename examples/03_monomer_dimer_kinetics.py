# SPDX-License-Identifier: MIT
"""2 Monomer ⇌ Dimer, with product formed from free monomer."""

import math

import numpy as np

from smooth_smd_toolkit import FluxModel

temperature = 298.15
rt = 8.31446261815324 * temperature / 4184  # kcal/mol
energies = {"Monomer": 0.0, "Dimer": -1.5}  # kcal/mol at 1 M
barrier = 17.0  # kcal/mol from free monomer
prefactor = 1.380649e-23 * temperature / 6.62607015e-34  # k_B T / h, per second
model = FluxModel(
    A=[[1, 2]],  # [Monomer] + 2[Dimer] = c_tot
    g=np.array(list(energies.values())) / rt,
    T=[[1]],  # one monomer in the transition state
    h=[barrier / rt],
    log_prefactor=math.log(prefactor),
)
c_tot = 0.1  # M
# Since d c_tot / d ln(c_tot) = c_tot, db = [c_tot] gives d ln(rate) / d ln(c_tot).
result = model.evaluate(b=[c_tot], db=[c_tot])
print(f"Equilibrium at {temperature} K, total {c_tot} M")
for name, concentration in zip(energies, result["state"].x):
    print(f"{name}: {concentration:.8f} M")
print(f"Rate: {math.exp(result['log_rate']):.8g} M/s")
print(f"Reaction order: {result['order']:.8f}")
