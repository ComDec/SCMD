# CLI and Python API reference

## Command-line interface

Installing `smooth-smd-toolkit` provides the `scmd` command:

| Command | Action |
| :--- | :--- |
| `scmd --version` | Print package version (`smooth-smd-toolkit 1.0.0`). |
| `scmd eval <xyz>` | Compute Smooth-CDS energy, gradient, Hessian, and rotation test. |
| `scmd audit <xyz...>` | Find near-tangent SMD spheres and signed force jumps in XYZ files. |
| `scmd kinetics <model.json>` | Solve a fixed-total equilibrium and rate model. |

All three subcommands print a short summary to stdout by default. Pass `--json` to print full JSON to stdout, or `-o FILE` to write JSON to a file.

### `scmd eval`

```bash
scmd eval geometry.xyz [--solvent NAME] [--zeta 0.10] [--ng 5810] \
    [--kind {gaussian,quintic,erf_radial}] [--tolerance 5e-6] [--json] [-o OUTPUT.json]
```

- `geometry.xyz`: single-frame XYZ file (angstroms).
- `--solvent`: SMD solvent name or alias (default: `N,N-dimethylacetamide`).
- `--zeta`: smoothing width in angstroms (Gaussian width or quintic half-width; default: `0.10`).
- `--ng`: Lebedev angular grid size (default: `5810`).
- `--kind`: switch function (`gaussian`, `quintic`, or `erf_radial`; default: `gaussian`).
- `--tolerance`: maximum allowed per-coordinate rotational RMS residual in `Eh/bohr` (default: `5e-6`). The rotation check also enforces default finite-rotation limits of `1e-6 Eh` (energy), `1e-5 Eh/bohr` (gradient), and `1e-5 Eh/bohr^2` (Hessian).

Exit codes: `0` on success, `3` if the rotation test fails, `2` for invalid CLI flags, `1` for input or file errors.

JSON output contains `energy_Eh`, `gradient_Eh_bohr` (`N x 3`), `hessian_Eh_bohr2` (`3N x 3N`), `model` (`solvent`, `kind`, `zeta_A`, `ng`), and `preflight` (rotation diagnostics including `passed`, `rot_rms`, `max_rot_rms`, `worst_rot_rms`, `covariance_F_Eh_bohr`, `worst_covariance_F_Eh_bohr`, `max_energy_Eh`, `max_gradient_Eh_bohr`, `max_hessian_Eh_bohr2`, and `orientation_errors`).

### `scmd audit`

```bash
scmd audit path1.xyz [path2.xyz ...] [--solvent dma] [--tol 0.001] [--json] [-o OUTPUT.json]
```

- `xyz`: one or more single-frame XYZ paths or recursive globs (split multi-frame XYZ archives into individual frames before passing them to `scmd audit`).
- `--solvent`: SMD solvent name or alias (default: `dma`).
- `--tol`: near-contact threshold on `|gap|` in angstroms (default: `0.001`, max `0.02`).

JSON output contains `solvent`, `summary` (counts across `exposed`, `buried`, and `degenerate` pairs and sideband statistics), and `structures` (deduplicated by resolved path). Each structure record stores `path`, `sha256`, `n_atoms`, `max_gap_A`, and `pairs`. Each pair entry reports `atoms_1based` (sorted ascending), `elements`, `signed_gap_A`, `abs_gap_A`, `tangency_point_A`, `third_sphere_clearance_A`, `exposed`, `classification`, `near`, `sigma_total_cal_mol_A2`, `force_jump_kcal_mol_A`, `force_jump_Eh_bohr`, and `pinning_risk` (`True` when `near`, `exposed`, and `sigma_i + sigma_j < 0`). `force_jump_*` reports the analytical exposed-contact coefficient $\Delta F_{ij}$; it equals the active force discontinuity when the pair is exposed at zero gap. For nonzero gaps, `tangency_point_A` is the radius-weighted point along the internuclear segment, which interpolates the exact tangency point.

### `scmd kinetics`

```bash
scmd kinetics model.json [--json] [-o OUTPUT.json]
```

Input JSON keys:
- `A`: `m x n` component-by-species stoichiometry matrix (full row rank; transpose of the species-by-component matrix in the manuscript).
- `g`: length-`n` list of dimensionless species free energies `G / (R T)`.
- `T`: `r x m` transition-state stoichiometry matrix.
- `h`: length-`r` list of dimensionless transition-state free energies `G_TS / (R T)`.
- `b`: length-`m` list of component totals.
- `db` *(optional)*: perturbation direction for directional concentration response. Pass `db = [0, ..., b_j, ..., 0]` to obtain the gross-flux reaction order `d(ln r) / d(ln b_j)` in component `j`.
- `log_prefactor` *(optional)*: scalar or length-`r` list added to channel log rates (default: `0`).

JSON output contains `log_rate`, `gradient` (`[d(ln r)/dg, d(ln r)/dh]`), `weights`, `logx_jacobian`, `balance_residual`, `concentrations`, and (when `db` is supplied) `order` and `order_gradient`.

## Solvent names and aliases

All 179 solvents in `smd_parameters.solvent_db` match case-insensitively, along with these common aliases:

| Alias | SMD solvent name |
| :--- | :--- |
| `dma`, `dmac` | `N,N-dimethylacetamide` |
| `dmf` | `N,N-dimethylformamide` |
| `dmso` | `dimethylsulfoxide` |
| `thf` | `tetrahydrofuran` |
| `meoh` | `methanol` |
| `etoh` | `ethanol` |
| `mecn`, `ch3cn` | `acetonitrile` |
| `dcm`, `ch2cl2` | `dichloromethane` |
| `chcl3` | `chloroform` |
| `h2o` | `water` |

## Python API

Top-level imports in `smooth_smd_toolkit` load lazily. Derivative outputs for individual quantities use `Jet(v, g, h)` objects storing a scalar value `v`, Cartesian gradient `g`, and Cartesian Hessian `h`.

| Symbol | Coordinates / units | Summary |
| :--- | :--- | :--- |
| `evaluate(symbols, coords_bohr, solvent="N,N-dimethylacetamide", zeta=0.10, ng=5810, kind="gaussian", order=2)` | bohr -> `Eh`, `Eh/bohr`, `Eh/bohr^2` | Smooth-CDS energy (`order=0`), `(E, G)` (`order=1`), or `(E, G, H)` (`order=2`). |
| `areas(symbols, x, zeta=0.10, ng=5810, kind="gaussian", order=2)` | angstrom -> `A^2` `Jet` objects | Per-atom surface areas and Cartesian derivatives. |
| `audit_structure(symbols, coords, solvent="dma", tol=0.001, *, max_gap=0.1)` | angstrom | Contact list and signed force-jump coefficients for one geometry. |
| `rotational_preflight(symbols, coords_bohr, *, solvent="N,N-dimethylacetamide", kind="gaussian", zeta=0.10, ng=5810, rms_tolerance=5e-6, covariance_tolerance=None, finite_tolerances=(1e-6, 1e-5, 1e-5))` | bohr | Rotation test across the input geometry and three fixed rotations. |
| `attach_smooth_cds(target, *, kind="gaussian", zeta=0.10, ng=5810, rms_tolerance=5e-6, covariance_tolerance=None, finite_tolerances=(1e-6, 1e-5, 1e-5), check_rotation_on_attach=True, check_each_geometry=False)` | PySCF / GPU4PySCF `SMD` or `mf` | Patch an SMD object in place to use Smooth-CDS. |
| `Equilibrium(A, g)` | dimensionless `G / (R T)` | Mass-balance solver (`.solve`, `.solve_covariance`, `.response`). |
| `FluxModel(A, g, T, h, log_prefactor=0.0)` | dimensionless `G / (R T)` | Rate, sensitivities, and orders (`.evaluate`, `.gauge_residual` [energy-reference invariance check], `.directional`). |
| `IntervalProblem(fun, n, lo, hi, certificates=())` | user-defined | Multi-start SLSQP search for small energy shifts matching target intervals (`certificates` accepts verified feasible-shift or analytical-order checks). |

### Standalone Apache-2.0 core (`smooth_smd_toolkit.smooth_cds_core`)

Supply custom radii and surface tensions directly without importing the GPL SMD tables:

```python
import numpy as np
from smooth_smd_toolkit.smooth_cds_core import B, evaluate

radii_A = np.array([1.92, 1.60, 1.60])
coords_bohr = np.array([[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]]) / B
tensions = [15.0, 12.0, 12.0]  # cal/mol/A^2 (scalars or Jet objects)

energy, grad, hess = evaluate(radii_A, coords_bohr, tensions, zeta=0.10, ng=5810)
```

### Equilibrium kinetics helpers (`smooth_smd_toolkit.equilibrium_kinetics`)

(Also importable under the compatibility alias `smooth_smd_toolkit.inv_refute`.)

- `hammett(model, b, dg_dsigma, dh_dsigma, db_dsigma=None)`: directional log10 rate slope.
- `apparent_kie(model_H, b_H, model_D, b_D)`: ratio `r_H / r_D` from two `FluxModel` evaluations.
- `path_attribution(A, T, b, g0, h0, g1, h1, points=64, *, log_prefactor=0.0)`: 64-point Gauss-Legendre species decomposition of `ln r(1) - ln r(0)`.
- `fix_component_gauge(A, g, T, h, reference_indices)`: shifts `(g, h)` to set chosen reference species to zero (component energy-reference shift).
- `linear_component_certificate(A, T, component_index, observable_index=0)`: analytical proof (invariance check) that a reaction order is constant when a component appears in a single free species and carries uniform stoichiometry across all transition states.

### PySCF adapter notes

- CPU integration tests run live PySCF 2.14.x calculations (`pip install ".[pyscf]"`). GPU4PySCF tests exercise the dispatch path with simulated backend objects; run a short check on your GPU before production use.
- `attach_smooth_cds` installs process-wide dispatch wrappers on `pyscf.solvent` (and `gpu4pyscf.solvent` when targeting a GPU instance). Unpatched `SMD` objects forward directly to the original backend functions, while patched instances evaluate Smooth-CDS. Attach Smooth-CDS before spawning worker threads; scanners created by `as_scanner()` receive a copy of the Smooth-CDS settings.
- Supported inputs include all 179 named solvents in `smd_parameters.solvent_db` (plus aliases) and physical element symbols. Passing custom `solvent_descriptors` or ghost atoms raises `ValueError`.
- The default checks the initial geometry (`check_rotation_on_attach=True`, `check_each_geometry=False`) and stores one cached `(energy, gradient, Hessian)` entry for reuse on identical coordinates. Returning to an earlier geometry after moving to another geometry recomputes derivatives. Set `check_each_geometry=True` to run the rotation check (4 Hessian evaluations) at every new geometry.
- `order=2` Hessians are dense `(3N, 3N)` matrices; surface-tension pair derivatives are cached locally per pair (`O(1)` per pair) before assembling into the molecular Hessian.
