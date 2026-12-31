# Benchmarks

`benchmarks/run_benchmarks.py` runs three offline verification checks using NumPy and SciPy and raises `ValueError` if any check fails.

```bash
python benchmarks/run_benchmarks.py
python benchmarks/run_benchmarks.py --json
```

## 1. Palladium contact endpoints (`contact_geometries/`)

Six XYZ geometries (in angstroms) are included:
- `pd_oac2_2pyridone_dma_legacy_stalled.xyz` and `pd_oac2_2pyridone_dma_smooth_min.xyz` (42 atoms): Legacy SMD endpoint (2 exposed near-contacts, `|gap| < 0.001 A`, 1 buried near-contact) and Smooth-CDS minimum (0 exposed near-contacts, 1 buried near-contact, heavy-atom RMSD `0.006772 A`).
- `pd_oac_pyo_dma_legacy_stalled.xyz` and `pd_oac_pyo_dma_smooth_min.xyz` (34 atoms): Legacy SMD endpoint (1 exposed near-contact) and Smooth-CDS minimum (0 exposed near-contacts, heavy-atom RMSD `0.005243 A`).
- `pd_oac2_dma2_contact.xyz` (45 atoms) and `eta3_allyl_pd_contact.xyz` (43 atoms): additional contact structures.

This check evaluates Smooth-CDS at the stored DFT endpoint geometries. For both Smooth-CDS minima, `run_benchmarks.py` checks contact pairs, expected heavy-atom RMSDs, Hessian symmetry (elementwise max and infinity-norm row-sum `< 1e-12 Eh/bohr^2`), and the default 3-rotation test (`rms_tolerance = 5e-6 Eh/bohr`; observed `max_rot_rms = 6.11e-7` and `1.34e-6 Eh/bohr`, finite-rotation energy `< 1e-6 Eh`, gradient `< 1e-5 Eh/bohr`, Hessian `< 1e-5 Eh/bohr^2`).

## 2. Aerobic 1-octene homocoupling kinetics (`kinetics/`)

`kinetics/octene_homocoupling_12models.json` holds precomputed DFT electronic energies, thermal corrections (`Gcorr`), 1 M translational entropies, and fixed-geometry CDS energy shifts for 25 species in DMA at `373.15 K` and `3.9 M` 1-octene.

Each species stores two additive CDS shifts in `cds_kcal_mol`:
- `element`: converts baseline effective-$Z$ energies to the physical SMD Pd CDS radius (`2.42 A`, from the `2.02 A` SMD base radius plus `0.40 A` probe, as shipped in `smd_parameters.py`). Both Legacy SMD and Smooth-CDS baselines include this shift so the comparison isolates surface smoothing.
- `kernel`: `smooth - legacy` from replacing the binary exposure surface with Smooth-CDS at the same fixed geometry (`total = element + kernel`).

Twelve model variants cross four functionals (`PBE0-D3BJ`, `B3LYP-D3BJ`, `wB97X-V`, `wB97M-V`) with three views (`A`: 1 M qRRHO, 21 species; `B`: half translational entropy; `C`: mononuclear, 18 species), each with 4 C-H activation transition states. `run_benchmarks.py` verifies all 36 reference values to `< 1e-9` relative error and confirms every initial turnover shift satisfies `|change_pct| < 3%` (largest shift: `+2.8347%` for `wB97M-V/B`).

Experimental kinetic concentration series discussed in the manuscript are from Van Minnebruggen et al., *Chemical Science* (DOI `10.1039/D4SC06686C`).

## 3. Analytical checks

- **Methane C-H contact formula regression in DMA:** two parallel methane tetrahedra at `4.79 A` C-C separation (`sigma_C + sigma_H > 0`) verify the analytical force-jump coefficient `2 pi R_C R_H / (R_C + R_H) * (sigma_C + sigma_H) * B / (1000 * KC)` (`5.1618740e-4 Eh/bohr`). For a negative-jump O...O scan across contact, see `examples/01_contact_scan.py`.
- **Monomer-dimer equilibrium:** for `2 M <-> D` ($K = [D]/[M]^2$) with `K_H = 10, k_H = 2, K_D = 40, k_D = 1`, `FluxModel` reproduces the closed-form reaction order `(1 + 20 [M]) / (1 + 40 [M])` and apparent KIE `2 [M]_H / [M]_D` to `< 1e-12`.
