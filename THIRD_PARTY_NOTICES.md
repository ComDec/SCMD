# Third-party notices and licenses

The complete `smooth-smd-toolkit` distribution is licensed under GPL-3.0-or-later (`LICENSE`) because its SMD parameter tables and PySCF/GPU4PySCF adapters derive from GPL-3.0-licensed GPU4PySCF SMD code. Permissively licensed standalone modules carry their own SPDX headers and full license texts in `licenses/`.

| File(s) | License | Copyright and source |
| :--- | :--- | :--- |
| `src/smooth_smd_toolkit/__init__.py`, `smooth_cds_core.py` | `Apache-2.0` | Copyright (c) 2026 The SCMD Authors. |
| `src/smooth_smd_toolkit/_lebedev.py` | `Apache-2.0` | Adapted from PySCF 2.14.0 (`pyscf/dft/LebedevGrid.py`, Copyright 2014-2025 The PySCF Developers), derived from Gerald Knizia's `CxLebedevGrid`, Christoph van Wuellen's Fortran translation, and Dmitri N. Laikov's C routines. |
| `src/smooth_smd_toolkit/equilibrium_kinetics.py`, `inv_refute.py` | `MIT` | Copyright (c) 2026 The SCMD Authors. |
| `src/smooth_smd_toolkit/smd_parameters.py`, `smooth_cds.py`, `smd_pin_audit.py`, `pyscf_adapter.py`, `pyscf_cpu_solvent.py`, `pyscf_gpu_solvent.py`, `cli.py` | `GPL-3.0-or-later` | SMD radii, surface tension parameters, and solvent descriptors adapted from GPU4PySCF 1.8.1 SMD (`Copyright 2023 The GPU4PySCF Authors`). |

## Upstream references

- Lebedev, V. I.; Laikov, D. N. *Dokl. Math.* **1999**, *59* (3), 477-481.
- Marenich, A. V.; Cramer, C. J.; Truhlar, D. G. *J. Phys. Chem. B* **2009**, *113* (18), 6378-6396.
- Sun, Q. et al. *J. Chem. Phys.* **2020**, *153*, 024109.
- Wu, X. et al. *WIREs Comput. Mol. Sci.* **2025**, *15*, e70008.
