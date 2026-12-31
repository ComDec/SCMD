<div align="center">

# SCMD

**Smooth SMD cavity, dispersion, and solvent-structure energies with analytical gradients and Hessians, contact detection, and equilibrium kinetics**

[![Tests and distributions](https://github.com/ComDec/SCMD/actions/workflows/ci.yml/badge.svg)](https://github.com/ComDec/SCMD/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/release-v1.0.0-2B4C7E)](https://github.com/ComDec/SCMD/releases/tag/v1.0.0)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-GPL--3.0%2B%20%7C%20Apache--2.0%20core%20%7C%20MIT-2F6F62)](THIRD_PARTY_NOTICES.md)

[Install](#install) · [Quick start](#quick-start) · [PySCF usage](#pyscf-usage) · [Benchmarks](#benchmarks) · [Docs](#documentation) · [Citation](#citation)

<br>

<img src="docs/assets/scmd_overview.svg" alt="SCMD workflow overview" width="100%">

</div>

The SMD continuum solvation model computes its non-electrostatic cavity, dispersion, and solvent structure (CDS) energy from solvent-accessible surface areas. At an exposed sphere contact, the SMD energy remains continuous while the Cartesian force can jump, which can stall geometry optimizations and distort finite-difference Hessians.

SCMD (Smooth-CDS for Molecular Derivatives, package `smooth-smd-toolkit`) replaces the sharp exposure test with a three-dimensional Gaussian average (default width `0.10 A`), uses the published physical-element SMD radii and surface tensions, and provides analytical gradients and Hessians for PySCF. The package also includes a contact finder for XYZ files and the fixed-total equilibrium and rate solver used in the accompanying manuscript, *Differentiable Solvation Thermochemistry for Modeling Catalyst Speciation and Reaction Kinetics*.

## Install

Requires Python 3.10+, NumPy (`>= 1.24`), and SciPy (`>= 1.10`). Clone the repository to run the bundled examples and benchmarks:

```bash
git clone https://github.com/ComDec/SCMD.git
cd SCMD

# Standalone library and CLI (NumPy + SciPy)
pip install .

# Optional: include PySCF 2.14.x support
pip install ".[pyscf]"
```

To install directly without cloning: `pip install "git+https://github.com/ComDec/SCMD.git@v1.0.0"`.

## Quick start

Run the worked examples to compare sharp and smooth contact forces, verify live PySCF derivatives, and solve a monomer-dimer equilibrium rate model:

```bash
# 1. Scan an exposed O...O contact: sharp binary SASA vs. Smooth-CDS energy and force
python examples/01_contact_scan.py

# 2. Live PySCF PBE0/def2-SVP water in DMA: stock SMD vs. Smooth-CDS gradient and Hessian
python examples/02_pyscf_water_smd.py

# 3. Fixed-total monomer-dimer equilibrium, rate, and reaction order
python examples/03_monomer_dimer_kinetics.py
```

The `scmd` CLI exposes all three tools with compact summaries by default (pass `--json` or `-o file.json` for full machine-readable output):

```bash
scmd eval examples/water.xyz --solvent dma
scmd audit examples/sample_pinned_contact.xyz --solvent dma
scmd kinetics examples/monomer_dimer.json
```

Both `examples/03_monomer_dimer_kinetics.py` and `examples/monomer_dimer.json` use the same monomer-dimer model (rate `0.099346725 M/s`, reaction order `0.65034625`). `scmd eval` and `scmd audit` recognize all 179 SMD solvents case-insensitively plus common abbreviations (`dma`, `dmf`, `dmso`, `thf`, `meoh`, `etoh`, `mecn`, `dcm`, `chcl3`, `h2o`).

## PySCF usage

`attach_smooth_cds` patches a PySCF or GPU4PySCF `SMD` instance in place. CI runs live PySCF 2.14.x CPU derivative checks and tests GPU4PySCF dispatch with simulated backend objects; run a short check on your GPU before production use.

```python
from pyscf import dft, gto
from smooth_smd_toolkit import attach_smooth_cds

mol = gto.M(
    atom="O 0.0 0.0 0.0; H 0.757 0.586 0.0; H -0.757 0.586 0.0",
    basis="def2-svp",
)
mf = dft.RKS(mol, xc="pbe0").SMD()
mf.with_solvent.solvent = "N,N-dimethylacetamide"

attach_smooth_cds(mf, zeta=0.10, ng=5810)

energy = mf.kernel()
gradient = mf.nuc_grad_method().kernel()
hessian = mf.Hessian().kernel()
```

Because the Lebedev angular grid sits in the laboratory frame, `attach_smooth_cds` checks rotational covariance and finite-rotation errors at the initial geometry against three fixed rotations. Default limits are `5e-6 Eh/bohr` (per-coordinate rotational RMS), `1e-6 Eh` (energy), `1e-5 Eh/bohr` (gradient), and `1e-5 Eh/bohr^2` (Hessian). Set `check_each_geometry=True` to repeat this check at every geometry during a scan.

## Benchmarks

Run the offline verification checks with NumPy and SciPy:

```bash
python benchmarks/run_benchmarks.py
```

1. **Palladium contact endpoints (`benchmarks/contact_geometries/`):** compares stored Legacy contact geometries with Smooth-CDS minima and evaluates analytical Hessian symmetry and rotational covariance at the Smooth-CDS minima (`max rot_rms <= 1.34e-6 Eh/bohr`):

| Complex | Exposed contacts (gap within 0.001 A) | Buried near-contacts | Heavy-atom RMSD (A) | Max `rot_rms` (`Eh/bohr`) |
| :--- | :---: | :---: | :---: | :---: |
| `Pd(OAc)2(2-pyridone)(DMA)` | `2 -> 0` | `1 -> 1` | `0.00677` | `6.11e-7` |
| `Pd(OAc)(pyO)(DMA)` | `1 -> 0` | `0 -> 0` | `0.00524` | `1.34e-6` |

2. **Aerobic 1-octene homocoupling kinetics (`benchmarks/kinetics/`):** evaluates `FluxModel` on stored DFT energies, thermal corrections, and fixed-geometry CDS shifts at `373.15 K` and `3.9 M` 1-octene across four functionals and three thermochemical views (`A`: 1 M qRRHO, `B`: half translational entropy, `C`: mononuclear). Both surfaces use the physical Pd CDS radius (`2.42 A`), isolating the kernel smoothing shift:

| Functional | View A (1 M qRRHO) | View B (half trans. S) | View C (mononuclear) |
| :--- | :---: | :---: | :---: |
| `PBE0-D3BJ` | `-0.72%` | `+1.84%` | `-0.14%` |
| `B3LYP-D3BJ` | `-1.15%` | `+1.45%` | `-0.31%` |
| `wB97X-V` | `-1.12%` | `+1.82%` | `-0.15%` |
| `wB97M-V` | `-1.02%` | `+2.83%` | `-0.11%` |

3. **Analytical checks:** verifies the methane C-H external tangency force-jump formula (`5.161874e-4 Eh/bohr` in DMA) and closed-form monomer-dimer reaction orders and kinetic isotope effects.

Experimental kinetic series discussed in the manuscript come from Van Minnebruggen et al. (DOI `10.1039/D4SC06686C`).

## Documentation

- [Theory and equations](docs/theory.md)
- [CLI and Python API reference](docs/cli_and_api.md)
- [Benchmark data notes](benchmarks/README.md)
- [Licenses and third-party notices](THIRD_PARTY_NOTICES.md)
- [Contributing](CONTRIBUTING.md)

The full distribution is licensed under **GPL-3.0-or-later** (`LICENSE`) because it bundles GPU4PySCF-derived SMD parameter tables. The numerical core (`smooth_cds_core.py`, `_lebedev.py`) is Apache-2.0 licensed, and the equilibrium kinetics module (`equilibrium_kinetics.py`) is MIT licensed; license details are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and module import rules are in [CONTRIBUTING.md](CONTRIBUTING.md).

## Citation

Machine-readable metadata is in [CITATION.cff](CITATION.cff):

```bibtex
@misc{WangSCMD,
  author       = {Wang, Xi and Bian, Daqian and Li, Bowen and Xing, Chengyi and Xia, Wei and Zhu, Tong and Xu, Yuzhi},
  title        = {SCMD (smooth-smd-toolkit): Differentiable Solvation Thermochemistry for Modeling Catalyst Speciation and Reaction Kinetics},
  howpublished = {\url{https://github.com/ComDec/SCMD}},
  note         = {Version 1.0.0}
}
```

When reporting SMD energies or Lebedev grids, please also cite Marenich, Cramer, and Truhlar (*J. Phys. Chem. B* **2009**, *113*, 6378-6396) and Lebedev and Laikov (*Dokl. Math.* **1999**, *59*, 477-481).
