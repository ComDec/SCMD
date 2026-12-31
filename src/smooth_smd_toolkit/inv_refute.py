# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The SCMD Authors
"""Compatibility imports for the original kinetics module."""

import sys

from . import equilibrium_kinetics

if __name__ == "__main__":
    raise SystemExit(equilibrium_kinetics.main())

# Share all names, including _main and the solver hooks used by existing callers.
sys.modules[__name__] = equilibrium_kinetics
