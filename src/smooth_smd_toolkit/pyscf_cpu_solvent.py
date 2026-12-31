# SPDX-License-Identifier: GPL-3.0-or-later
"""Picklable Smooth-CDS solvent class for CPU PySCF."""

from pyscf.solvent.smd import SMD

from .pyscf_adapter import _SmoothSolvent


class SmoothSMD(_SmoothSolvent, SMD):
    pass
