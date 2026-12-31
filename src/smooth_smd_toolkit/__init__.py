# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The SCMD Authors
"""Surface derivatives, contact auditing and fixed-total kinetics."""

from importlib import import_module

__version__ = "1.0.0"
_MODULES = {
    "evaluate": "smooth_cds",
    "areas": "smooth_cds",
    "audit_structure": "smd_pin_audit",
    "Equilibrium": "equilibrium_kinetics",
    "FluxModel": "equilibrium_kinetics",
    "IntervalProblem": "equilibrium_kinetics",
    "attach_smooth_cds": "pyscf_adapter",
    "rotational_preflight": "pyscf_adapter",
}
__all__ = ["__version__"] + list(_MODULES)


def __getattr__(name):
    """Load each component only when its public interface is requested."""
    if name not in _MODULES:
        raise AttributeError(name)
    value = getattr(import_module("." + _MODULES[name], __name__), name)
    globals()[name] = value
    return value
