# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare PBE0/def2-SVP water in DMA using PySCF built with SMD support."""

from pathlib import Path

import numpy as np
from pyscf import dft, gto
from pyscf.solvent import smd
from pyscf.solvent.grad import smd as grad
from pyscf.solvent.hessian import smd as hess

from smooth_smd_toolkit import attach_smooth_cds, evaluate

mol = gto.M(
    atom=str(Path(__file__).with_name("water.xyz")), basis="def2-svp", verbose=0
)
solvent = "N,N-dimethylacetamide"


def calculation():
    medium = smd.SMD(mol)
    medium.solvent = solvent
    return dft.RKS(mol, xc="PBE0").SMD(medium)


stock = calculation().run()
smooth = attach_smooth_cds(calculation()).run()
if not (stock.converged and smooth.converged):
    raise RuntimeError("SCF did not converge")
print(
    f"PBE0/def2-SVP in DMA | stock SMD {stock.e_tot:.12f} Eh | Smooth-CDS {smooth.e_tot:.12f} Eh"
)

# Check the CDS gradient and Hessian along all nine Cartesian coordinates.
x = mol.atom_coords()
symbols = [mol.atom_symbol(i) for i in range(mol.natm)]
g = grad.get_cds(smooth.with_solvent).ravel()
h = hess.get_cds(smooth.with_solvent).transpose(0, 2, 1, 3).reshape(x.size, x.size)


def derivatives(coords):
    energy, gradient = evaluate(symbols, coords, solvent=solvent, order=1)
    return np.r_[energy, gradient.ravel()]


step = 5e-4  # bohr, five-point central difference
fd = []
for direction in np.eye(x.size):
    dx = step * direction.reshape(x.shape)
    near = derivatives(x + dx) - derivatives(x - dx)
    far = derivatives(x + 2 * dx) - derivatives(x - 2 * dx)
    fd.append((8 * near - far) / (12 * step))
fd = np.array(fd)
dg = np.max(abs(fd[:, 0] - g))
dh = np.max(abs(fd[:, 1:] - h))
print(f"Maximum CDS errors | gradient {dg:.3g} Eh/bohr | Hessian {dh:.3g} Eh/bohr²")
assert max(dg, dh) < 1e-12
