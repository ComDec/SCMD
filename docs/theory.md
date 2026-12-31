# Theory and equations

Units follow the code: angstroms (`A`) for lengths and radii, square angstroms (`A^2`) for surface areas, `cal mol^-1 A^-2` for SMD surface tensions, hartrees (`Eh`) and bohrs (`B = 0.529177210903 A`, `KC = 627.5094740631 kcal mol^-1 Eh^-1`) for energies and Cartesian derivatives, and dimensionless free energies `G / (R T)` for kinetics.

**Notation:** below we use $R_i$ (manuscript $\rho_i$) for solvent-accessible CDS radii, $g_{ij}$ (manuscript $s$) for pair gap, and $c_{ij}$ (manuscript $c_{\mathrm{clr}}$) for third-sphere clearance. The component-by-species stoichiometry matrix $A \in \mathbb{R}^{m \times n}$ is the transpose of the manuscript's species-by-component matrix $\mathbf{A}$.

## 1. Exposed sphere contacts and the CDS force jump

In SMD, the non-electrostatic cavity, dispersion, and solvent structure (CDS) free energy is

$$G_{\mathrm{CDS}}(\mathbf{R}) = \sum_{i=1}^{N} \sigma_i(\mathbf{R})\, A_i(\mathbf{R}),$$

where $\sigma_i = \sigma_i^{\mathrm{atom}} + \sigma^{\mathrm{mol}}$ is the total surface tension of atom $i$ and $A_i$ is its solvent-accessible surface area.

SMD uses two distinct radius sets:
- Electrostatics (PCM/GB) uses SMD Coulomb radii (for example, `1.85 A` for carbon).
- The CDS surface area uses SMD tabulated atomic base radii (Bondi radii for light main-group elements and SMD values such as `2.02 A` for Pd) plus a `0.40 A` solvent probe increment, $R_i = r_i^{\mathrm{base}} + 0.40\text{ A}$ (for example, `1.70 + 0.40 = 2.10 A` for carbon in `RAD`).

All contact diagnostics and Smooth-CDS surface areas use the CDS radii $R_i$.

### Continuous geometry versus discrete grids

On the exact continuous solvent-accessible surface, two atomic spheres $i$ and $j$ meeting externally at $d_{ij} = \|\mathbf{R}_i - \mathbf{R}_j\| = R_i + R_j$ touch at the tangency point

$$\mathbf{p}_{ij} = \frac{R_j \mathbf{R}_i + R_i \mathbf{R}_j}{R_i + R_j}.$$

The clearance to the nearest third sphere at $\mathbf{p}_{ij}$ is

$$c_{ij} = \min_{k \notin \{i, j\}} \left( \|\mathbf{p}_{ij} - \mathbf{R}_k\| - R_k \right).$$

- `exposed`: $c_{ij} > 10^{-12}\text{ A}$ (the contact point faces solvent).
- `buried`: $c_{ij} < -10^{-12}\text{ A}$ (another atomic sphere covers $\mathbf{p}_{ij}$).
- `degenerate`: $|c_{ij}| \le 10^{-12}\text{ A}$ (three or more spheres meet at $\mathbf{p}_{ij}$).

Let the pair gap be $g_{ij} = d_{ij} - (R_i + R_j)$. For $g_{ij} < 0$ at an exposed contact, the buried spherical caps shrink linearly toward zero as $g_{ij} \to 0^-$, so the exposed surface areas $A_i$ and $A_j$ grow linearly with slope $K_{ij} = 2 \pi R_i R_j / (R_i + R_j)$. For $g_{ij} > 0$, the two spheres no longer overlap and this contact contributes zero. Therefore, this contact's contribution to the energy derivative $\partial G_{\mathrm{CDS}} / \partial d_{ij}$ equals $+K_{ij}(\sigma_i + \sigma_j) \times 10^{-3}\text{ kcal mol}^{-1}\text{ A}^{-1}$ as $g_{ij} \to 0^-$ and $0$ as $g_{ij} \to 0^+$.

Defining the radial **force** as $F_{ij} = -\partial G_{\mathrm{CDS}} / \partial d_{ij}$, the outside-minus-inside force jump across $g_{ij} = 0$ is

$$\Delta F_{ij} = F_{ij}(0^+) - F_{ij}(0^-) = \frac{2 \pi R_i R_j}{R_i + R_j} \left(\sigma_i + \sigma_j\right) \times 10^{-3} \quad \text{(kcal mol}^{-1}\text{ A}^{-1}\text{)}.$$

Sign convention:
- The corresponding energy-slope change is $\Delta(\partial G_{\mathrm{CDS}} / \partial d_{ij}) = -\Delta F_{ij}$.
- When $\sigma_i + \sigma_j < 0$ at an exposed contact, $\Delta F_{ij} < 0$, so the energy slope jumps upward by $-\Delta F_{ij} > 0$ across $g_{ij} = 0$ (a concave-up V-shaped kink in energy).
- Adding a smooth electronic and electrostatic background with slope $s_{\mathrm{bg}}$ creates a cusp minimum along the separation coordinate whenever $0 < s_{\mathrm{bg}} < -\Delta F_{ij}$ (left total energy slope $s_{\mathrm{bg}} + \Delta F_{ij} < 0$ and right total energy slope $s_{\mathrm{bg}} > 0$).

On a finite angular quadrature grid with binary inclusion tests, individual quadrature points switch on or off discretely, producing step noise on top of this continuous-surface kink. Analytic-area Legacy SMD implementations (as in PySCF/GPU4PySCF) follow the continuous cap geometry and exhibit the exact force jump $\Delta F_{ij}$ above. See [CLI and Python API reference](cli_and_api.md#scmd-audit) for how `smd_pin_audit.py` reports `force_jump_*` and `pinning_risk`.

## 2. Smooth-CDS surface area and analytical derivatives

### 3D Gaussian single-sphere exclusion

Smooth-CDS keeps the SMD radii $R_i$ and surface tensions $\sigma_i(\mathbf{R})$ unchanged. On each Lebedev quadrature point $\mathbf{p}_{im} = \mathbf{R}_i + R_i \mathbf{u}_m$, it replaces the binary exterior indicator $\mathbf{1}_{\|\mathbf{p} - \mathbf{R}_j\| > R_j}$ with the 3D isotropic Gaussian convolution of the exterior of the ball of radius $R_j$ with width $\zeta > 0$:

$$f_{\mathrm{G}}(d; R, \zeta) = \frac{1}{(\pi \zeta^2)^{3/2}} \int_{\|\mathbf{y}\| > R} \exp\!\left(-\frac{\|\mathbf{d} - \mathbf{y}\|^2}{\zeta^2}\right) d^3\mathbf{y}.$$

For $d > 0$, with $a_+ = (d + R)/\zeta$, $a_- = (d - R)/\zeta$, and $D = e^{-a_-^2}(1 - e^{-4 d R / \zeta^2})$:

$$f_{\mathrm{G}}(d; R, \zeta) = \frac{1}{2}\big(\operatorname{erfc}(-a_-) + \operatorname{erfc}(a_+)\big) + \frac{\zeta}{2 \sqrt{\pi}}\,\frac{D}{d}.$$

Evaluating $1 - e^{-4 d R / \zeta^2}$ via `-expm1(-4 d R / zeta^2)` avoids cancellation between $e^{-a_-^2}$ and $e^{-a_+^2}$. At $d = 0$, the $1/d$ factor is a removable singularity. For $d / \zeta \le 0.05$, `smooth_cds_core.gaussian_series` evaluates the truncated even Taylor expansion in $t = d/\zeta$ through $t^{16}$ using physicists' Hermite polynomials $H_n(a)$ at $a = R/\zeta$:

$$f_{\mathrm{G}}(d; R, \zeta) \approx \operatorname{erfc}(a) + \frac{2 a}{\sqrt{\pi}} e^{-a^2} + \sum_{k=1}^{8} c_{2k}(a)\, t^{2k}, \qquad c_{2k}(a) = \frac{e^{-a^2}}{\sqrt{\pi}}\left(\frac{2 H_{2k-1}(a)}{(2k)!} + \frac{H_{2k+1}(a)}{(2k+1)!}\right).$$

Because $f_{\mathrm{G}}$ is even and infinitely differentiable across $d = 0$, $f_{\mathrm{G}}'(0) = 0$ and the radial second derivative at the sphere center is finite:

$$f_{\mathrm{G}}''(0; R, \zeta) = \frac{8 R^3}{3\sqrt{\pi}\,\zeta^5}\, e^{-(R/\zeta)^2}.$$

Two comparison switches are also available in `smooth_cds_core.switch`:
- `quintic`: $C^2$ polynomial $10 t^3 - 15 t^4 + 6 t^5$ for $t = \operatorname{clip}\big((d - R + \zeta)/(2\zeta),\, 0,\, 1\big)$, equaling $0$ for $d \le R - \zeta$ and $1$ for $d \ge R + \zeta$.
- `erf_radial`: 1D radial error function $\frac{1}{2}\operatorname{erfc}(-(d - R)/\zeta)$, which has a cusp at $d = 0$ and raises `ValueError` if derivatives are requested when a quadrature point lands on another atom center.

### Product areas, tensions, and rotational checks

For atom $i$,

$$A_i(\mathbf{R}) = 4\pi R_i^2 \sum_m w_m \prod_{j \neq i} f\!\left(\|\mathbf{p}_{im} - \mathbf{R}_j\|;\, R_j, \zeta\right),$$

integrated on a normalized Lebedev spherical grid (default `ng = 5810`, exact for spherical harmonics up to degree 131). Neighbors farther than $R_i + R_j + 12\zeta$ have unit factor to float64 precision and are skipped; points with any factor $\le 10^{-300}$ are dropped before forming logarithmic derivatives.

Both area derivatives $(A_i, \nabla A_i, \nabla^2 A_i)$ and the distance-dependent SMD surface tension derivatives $(\sigma_i, \nabla \sigma_i, \nabla^2 \sigma_i)$ are combined by the product rule to yield analytical first and second Cartesian derivatives of the quadrature-evaluated $G_{\mathrm{CDS}}$. MNSol coefficients are promoted from `float32` to match Fortran default `REAL` in upstream SMD tables.

Because the Lebedev grid is fixed in laboratory coordinates, finite angular grids introduce small orientation dependence. For a rotationally invariant energy $E(\mathbf{R})$, infinitesimal rigid rotations satisfy $\mathbf{H}\mathbf{m}_\alpha = \mathbf{g}_\alpha$, where $(\mathbf{m}_\alpha)_i = \mathbf{e}_\alpha \times (\mathbf{R}_i - \bar{\mathbf{R}})$ and $(\mathbf{g}_\alpha)_i = \mathbf{e}_\alpha \times \nabla_i E$. `rotational_preflight` checks both the per-coordinate residual (`rot_rms = ||H M - G||_F / sqrt(3N)`) and finite-rotation discrepancies in energy, gradient, and Hessian across the input orientation and three fixed rotations at the chosen grid size.

## 3. Fixed-total chemical equilibrium and kinetics

`equilibrium_kinetics.py` (also importable as `inv_refute.py`) solves fast pre-equilibrium speciation for $n$ species made from $m$ conserved components ($m \le n$) with full-row-rank component-by-species stoichiometry matrix $A \in \mathbb{R}^{m \times n}$, component totals $b \in \mathbb{R}^m$, and dimensionless standard free energies $g_i = G_i^\circ / (R T)$.

### Mass-balance equilibrium solver

Ideal mass-action concentrations obey $x_i(y) = \exp((A^T y)_i - g_i)$, where $y \in \mathbb{R}^m$ are component chemical potentials. Solving $A x(y) = b$ minimizes the strictly convex dual function

$$\Phi(y) = \sum_{i=1}^{n} \exp\!\big((A^T y)_i - g_i\big) - b^T y.$$

The solver uses three numerical stages:
1. Reduce $[A \mid b]$ to reduced row echelon form (RREF) in exact rational arithmetic. For square systems ($m = n$), this directly gives $x = A^{-1} b$. For rectangular systems ($m < n$), a linear program supplies free-column values and the pivot columns are rebuilt in exact rational arithmetic to verify a strictly positive interior point.
2. Minimize $\Phi(y)$ by damped Newton steps with mass-balance Jacobian $C = A \operatorname{diag}(x) A^T$, accepting when the canonical RREF relative balance residual is below $10^{-12}$.
3. When $C$ is ill-conditioned (`cond(C) > 1e6`) or float64 Newton stalls, switch to adaptive high-precision `Decimal` Newton iterations (`>= 100` digits). Systems whose Jacobian is numerically rank-deficient in float64 raise `ValueError`.

### Rates, reaction orders, and energy sensitivities

Transition states have component stoichiometries in the rows of $T \in \mathbb{R}^{r \times m}$, dimensionless free energies $h \in \mathbb{R}^r$, and optional log prefactors $\alpha$. Each channel has $\ell_k = (T y)_k - h_k + \alpha_k$, giving

$$\ln r = \ln \sum_{k=1}^{r} e^{\ell_k}, \qquad w_k = \frac{e^{\ell_k}}{\sum_j e^{\ell_j}}.$$

Removing a component shift before evaluation prevents cancellation when free energies carry large common offsets. Differentiating $A x(y) = b$ gives $\mathrm{d}y = C^{-1}\mathrm{d}b + Q\,\mathrm{d}g$ with $Q = C^{-1} A \operatorname{diag}(x)$ (evaluated in 80-digit `Decimal` when `cond(C) >= 1e6`):

- Free-energy sensitivities: $\partial(\ln r)/\partial g = (w^T T) Q$ and $\partial(\ln r)/\partial h = -w$. Sensitivities do not depend on the choice of reference species and obey $A (\partial \ln r / \partial g) + T^T (\partial \ln r / \partial h) = \mathbf{0}$.
- Directional concentration response: $n(\mathrm{d}b) = w^T T C^{-1} \mathrm{d}b$. Setting $\mathrm{d}b = b_j \mathbf{e}_j$ gives the gross-flux reaction order $\partial \ln r / \partial \ln b_j$ in component $j$. For catalyst-normalized turnover frequency $v = r / b_{\mathrm{cat}}$, subtract $\mathrm{d}\ln b_{\mathrm{cat}}$ (so the TOF order in catalyst equals the gross-flux order minus $1$).
- Helper functions compute Hammett slopes (`hammett`), apparent kinetic isotope effects (`apparent_kie`), and 64-point Gauss-Legendre path decompositions (`path_attribution`, reporting both the exact endpoint difference and quadrature error).

### Fitting free-energy shifts to experimental intervals

`fix_component_gauge` sets the component energy reference by fixing $m$ independent reference species to zero free energy. Given target observable intervals $[L, U]$, `IntervalProblem.solve` runs multi-start constrained optimization (SciPy SLSQP) to search for feasible energy shifts with small maximum magnitude $\|\delta G\|_\infty$ (`delta_min`) and RMS magnitude (`delta_rms`). Each returned shift is a feasible upper bound on the minimum required correction. Analytical infeasibility proofs (`status: "impossible"`) are supplied by `RangeCertificate` checks, such as `linear_component_certificate` when a component enters one free species and has uniform stoichiometry across all transition states.
