# SPDX-License-Identifier: GPL-3.0-or-later
"""Mock hook contracts and live PySCF 2.14.0 scanner/serialization tests."""

import importlib
import sys
import types

import numpy as np
import pytest

from smooth_smd_toolkit import pyscf_adapter as a
from smooth_smd_toolkit.smooth_cds import B, evaluate


class Molecule:
    natm = 3

    def __init__(self):
        self.x = np.array([[0, 0, 0], [0, 0.75, 0.58], [0, -0.75, 0.58]]) / B

    def atom_symbol(self, i):
        return ["O", "H", "H"][i]

    def atom_pure_symbol(self, i):
        return self.atom_symbol(i)

    def atom_coords(self):
        return self.x.copy()


@pytest.fixture
def mock_backend(monkeypatch):
    class SMD:
        solvent = "N,N-dimethylacetamide"
        solvent_descriptors = None
        _keys = frozenset()

        def __init__(self):
            self.mol = Molecule()

    modules = {}
    for suffix, name in [
        (".smd", "get_cds_legacy"),
        (".grad.smd", "get_cds"),
        (".hessian.smd", "get_cds"),
    ]:
        mod = types.SimpleNamespace(SMD=SMD)
        setattr(mod, name, lambda obj, *args, **kwargs: "unmarked-original")
        modules["pyscf.solvent" + suffix] = mod
    modules["pyscf.solvent._attach_solvent"] = types.SimpleNamespace(
        SCFWithSolvent=type("SCFWithSolvent", (), {})
    )

    class SmoothMock(a._SmoothSolvent, SMD):
        pass

    monkeypatch.setattr(a, "_solvent_class", lambda gpu: SmoothMock)
    real = importlib.import_module
    monkeypatch.setattr(
        a.importlib,
        "import_module",
        lambda name: modules[name] if name in modules else real(name),
    )
    return SMD, modules


def test_adapter_energy_gradient_hessian_and_unmarked(mock_backend):
    SMD, mods = mock_backend
    s = SMD()
    target = types.SimpleNamespace(with_solvent=s)
    assert a.attach_smooth_cds(target) is target
    e, g, h = evaluate(["O", "H", "H"], s.mol.atom_coords())
    assert s.get_cds() == e
    np.testing.assert_allclose(
        mods["pyscf.solvent.grad.smd"].get_cds(s), g, rtol=0, atol=1e-17
    )
    assert np.array_equal(
        mods["pyscf.solvent.hessian.smd"].get_cds(s),
        h.reshape(3, 3, 3, 3).transpose(0, 2, 1, 3),
    )
    assert mods["pyscf.solvent.grad.smd"].get_cds(SMD()) == "unmarked-original"
    hook = mods["pyscf.solvent.grad.smd"].get_cds
    a.attach_smooth_cds(s)
    assert mods["pyscf.solvent.grad.smd"].get_cds is hook
    # The scanner copy has a new geometry, so recompute its CDS terms.
    import copy

    scanner = copy.copy(s)
    scanner.mol = copy.deepcopy(s.mol)
    scanner.mol.x[1, 1] += 0.02
    assert scanner.get_cds() != e
    assert scanner.get_cds() == evaluate(["O", "H", "H"], scanner.mol.x)[0]


def test_adapter_gate_fails_before_marking(mock_backend):
    SMD, mods = mock_backend
    s = SMD()
    hook = mods["pyscf.solvent.grad.smd"].get_cds
    with pytest.raises(a.RotationalCovarianceError):
        a.attach_smooth_cds(s, ng=590)
    assert not hasattr(s, "_smooth_smd_toolkit_options")
    assert mods["pyscf.solvent.grad.smd"].get_cds is hook


def test_adapter_rechecks_geometry_gate(mock_backend):
    SMD, _ = mock_backend
    s = SMD()
    a.attach_smooth_cds(s, check_each_geometry=True)
    s._smooth_smd_toolkit_options["ng"] = 590
    with pytest.raises(a.RotationalCovarianceError):
        s.get_cds()


def test_adapter_rejects_custom_descriptors(mock_backend):
    SMD, _ = mock_backend
    s = SMD()
    s.solvent_descriptors = [0] * 8
    with pytest.raises(ValueError, match="custom"):
        a.attach_smooth_cds(s)


def test_gpu_hook_contract_without_gpu(monkeypatch):
    # NumPy stand-ins test GPU hook dispatch without running CUDA.
    class CPU:
        pass

    class GPU:
        __module__ = "gpu4pyscf.solvent.smd"
        solvent = "water"
        solvent_descriptors = None
        _keys = frozenset()

        def __init__(self):
            self.mol = Molecule()

    modules = {}
    for prefix, cls in [("pyscf.solvent", CPU), ("gpu4pyscf.solvent", GPU)]:
        for suffix, name in [
            (".smd", "get_cds_legacy"),
            (".grad.smd", "get_cds"),
            (".hessian.smd", "get_cds"),
        ]:
            mod = types.SimpleNamespace(SMD=cls)
            setattr(mod, name, lambda obj: "legacy")
            modules[prefix + suffix] = mod
        modules[prefix + "._attach_solvent"] = types.SimpleNamespace(
            SCFWithSolvent=type("SCFWithSolvent", (), {})
        )

    class GPUMock(a._SmoothSolvent, GPU):
        pass

    monkeypatch.setattr(a, "_solvent_class", lambda gpu: GPUMock)
    monkeypatch.setattr(a.importlib, "import_module", lambda name: modules[name])
    obj = GPU()
    a.attach_smooth_cds(obj)
    e, g, h = evaluate(["O", "H", "H"], obj.mol.x, solvent="water")
    ee, gg = modules["gpu4pyscf.solvent.smd"].get_cds_legacy(obj)
    assert ee == e
    np.testing.assert_allclose(gg, g, rtol=0, atol=1e-17)
    np.testing.assert_allclose(
        modules["gpu4pyscf.solvent.grad.smd"].get_cds(obj), g, rtol=0, atol=1e-17
    )
    assert np.array_equal(
        modules["gpu4pyscf.solvent.hessian.smd"].get_cds(obj),
        h.reshape(3, 3, 3, 3).transpose(0, 2, 1, 3),
    )


def test_missing_hook_leaves_object_unmodified(mock_backend):
    SMD, mods = mock_backend
    obj = SMD()
    old = mods["pyscf.solvent.smd"].get_cds_legacy
    del mods["pyscf.solvent.hessian.smd"].get_cds
    with pytest.raises(RuntimeError, match="Incompatible PySCF SMD API"):
        a.attach_smooth_cds(obj)
    assert not hasattr(obj, "_smooth_smd_toolkit_options")
    assert mods["pyscf.solvent.smd"].get_cds_legacy is old


def test_live_pyscf_scanner_pickle_and_label():
    import pickle

    pytest.importorskip("pyscf")
    from pyscf import gto, scf
    from pyscf.solvent import smd

    mol = gto.M(atom="O1 0 0 0; H 0 .75 .58; H 0 -.75 .58", verbose=0)
    state = smd.SMD(mol)
    state.solvent = "N,N-dimethylacetamide"
    mf = scf.RHF(mol).SMD(state)
    mf.chkfile = None
    a.attach_smooth_cds(mf)
    original = mf.with_solvent.get_cds()
    assert original != 0.0
    assert pickle.loads(pickle.dumps(state)).get_cds().hex() == original.hex()
    scanner = mf.as_scanner()
    assert scanner.with_solvent is not mf.with_solvent
    distorted = mol.set_geom_("O1 0 0 0; H 0 .80 .58; H 0 -.75 .58", inplace=False)
    assert np.isfinite(scanner(distorted)) and scanner.converged
    assert scanner.with_solvent.get_cds() != original
    assert mf.with_solvent.mol is mol
    assert mf.with_solvent.get_cds().hex() == original.hex()
    ghost = gto.M(atom="ghost-O 0 0 0; He 0 0 2", verbose=0)
    with pytest.raises(ValueError, match="ghost atom"):
        a.attach_smooth_cds(smd.SMD(ghost))


def test_install_failure_rolls_back(mock_backend, monkeypatch):
    SMD, modules = mock_backend
    obj = SMD()
    module = modules["pyscf.solvent.smd"]
    prior = module.get_cds_legacy

    class ReadOnlyHook:
        @property
        def get_cds(self):
            return lambda obj: None

    modules["pyscf.solvent.grad.smd"] = ReadOnlyHook()
    with pytest.raises(AttributeError):
        a.attach_smooth_cds(obj)
    assert type(obj) is SMD
    assert not hasattr(obj, "_smooth_smd_toolkit_options")
    assert module.get_cds_legacy is prior


@pytest.mark.parametrize("label", ["1O", "O@1", "O_1", "O:1", "O1"])
def test_real_pyscf_labels(label):
    pytest.importorskip("pyscf")
    from pyscf import gto

    mol = gto.M(
        atom=f"{label} 0 0 0; H 0 .75 .58; H 0 -.75 .58", basis="sto-3g", verbose=0
    )
    symbols, x = a._geometry(types.SimpleNamespace(mol=mol))
    assert symbols == ("O", "H", "H")
    assert np.isfinite(evaluate(symbols, x, order=1)[0])


@pytest.mark.parametrize(
    "name,canonical", [("DMA", "N,N-dimethylacetamide"), ("Water", "water")]
)
def test_live_alias_and_fresh_process_pickle(tmp_path, name, canonical):
    pytest.importorskip("pyscf")
    import pickle
    import subprocess

    from pyscf import gto
    from pyscf.solvent import smd

    mol = gto.M(atom="O 0 0 0; H 0 .75 .58; H 0 -.75 .58", verbose=0)
    obj = smd.SMD(mol)
    obj.solvent = name
    a.attach_smooth_cds(obj)
    assert obj.solvent == canonical
    path = tmp_path / "solvent.pkl"
    path.write_bytes(pickle.dumps(obj))
    code = """
import sys,pickle
from pathlib import Path
obj=pickle.loads(Path(sys.argv[1]).read_bytes())
from pyscf.solvent.grad.smd import get_cds
assert get_cds(obj).shape==(3,3)
print(obj.get_cds().hex())
"""
    out = subprocess.check_output([sys.executable, "-c", code, str(path)], text=True)
    assert out.strip() == obj.get_cds().hex()


def test_rotation_matrices():
    for q in a.ROTATIONS:
        np.testing.assert_allclose(q.T @ q, np.eye(3), atol=1e-15, rtol=0)
        assert np.linalg.det(q) == pytest.approx(1.0, abs=2e-15)


def test_sampled_covariance_veto(monkeypatch):
    coords = Molecule().atom_coords()

    def evaluate(symbols, x, **options):
        h = np.zeros((9, 9))
        if not np.array_equal(x, coords):
            h[3, 3] = 9e-6
        return 0.0, np.zeros_like(x), h

    monkeypatch.setattr(a, "evaluate", evaluate)
    report = a.rotational_preflight(["O", "H", "H"], coords)
    assert report["covariance_F_Eh_bohr"] == 0
    assert report["max_hessian_Eh_bohr2"] < 1e-5
    assert (
        report["worst_covariance_F_Eh_bohr"]
        == report["max_covariance_F_Eh_bohr"]
        > 1e-5
    )
    assert report["passed"]
    assert report["worst_rot_rms"] < report["rms_tolerance"] == 5e-6
    assert not a.rotational_preflight(
        ["O", "H", "H"], coords, covariance_tolerance=1e-5
    )["passed"]


@pytest.mark.parametrize("every", [True, False])
def test_descriptor_mutation(mock_backend, every):
    SMD, _ = mock_backend
    obj = a.attach_smooth_cds(SMD(), check_each_geometry=every)
    obj.solvent_descriptors = [0] * 8
    with pytest.raises(ValueError, match="custom"):
        obj.get_cds()


def test_invalid_grid_without_rotation(mock_backend):
    SMD, _ = mock_backend
    with pytest.raises(ValueError, match="Lebedev"):
        a.attach_smooth_cds(SMD(), ng=7, check_rotation_on_attach=False)


def test_empty_rotations():
    with pytest.raises(ValueError, match="rotation"):
        a.rotation_diagnostics(None, Molecule().x, rotations=[])


@pytest.mark.parametrize("check_each", [True, False])
def test_verified_derivatives_reused(mock_backend, monkeypatch, check_each):
    SMD, modules = mock_backend
    obj = a.attach_smooth_cds(SMD(), check_each_geometry=check_each)
    e, g, h = evaluate(["O", "H", "H"], obj.mol.x)
    monkeypatch.setattr(
        a, "evaluate", lambda *args, **kwargs: pytest.fail("cache miss")
    )
    grad = modules["pyscf.solvent.grad.smd"].get_cds
    hess = modules["pyscf.solvent.hessian.smd"].get_cds
    grad(obj)[:] = 0
    hess(obj)[:] = 0
    assert obj.get_cds() == e
    np.testing.assert_array_equal(grad(obj), g)
    np.testing.assert_array_equal(
        hess(obj), h.reshape(3, 3, 3, 3).transpose(0, 2, 1, 3)
    )


def water_smd():
    pytest.importorskip("pyscf")
    from pyscf import gto
    from pyscf.solvent import smd

    mol = gto.M(atom="O 0 0 0; H 0 .75 .58; H 0 -.75 .58", basis="sto-3g", verbose=0)
    medium = smd.SMD(mol)
    medium.solvent = "N,N-dimethylacetamide"
    return medium


def test_live_legacy_limit():
    medium = water_smd()
    legacy = medium.get_cds()
    errors = [
        abs(
            evaluate(["O", "H", "H"], medium.mol.atom_coords(), zeta=z, order=0)
            - legacy
        )
        for z in (0.2, 0.1, 0.05, 0.03)
    ]
    assert errors[0] > errors[1] > errors[2] > errors[3]
    assert errors[-1] < 1e-6


def test_live_total_gradient_and_hessian():
    medium = water_smd()
    from pyscf import scf

    x = medium.mol.atom_coords()

    def solve(coords):
        state = water_smd()
        state.mol.set_geom_(coords, unit="Bohr")
        state.sasa_ng = 110
        mf = a.attach_smooth_cds(scf.RHF(state.mol).SMD(state))
        mf.conv_tol = 1e-13
        mf.conv_tol_grad = 1e-10
        mf.conv_tol_cpscf = 1e-11
        mf.kernel()
        assert mf.converged
        return mf, mf.nuc_grad_method().kernel()

    mf, g = solve(x)
    h = mf.Hessian().kernel().transpose(0, 2, 1, 3).reshape(x.size, x.size)
    step = 3e-4
    for i, axis in enumerate(np.eye(x.size)):
        dx = step * axis.reshape(x.shape)
        plus, gp = solve(x + dx)
        minus, gm = solve(x - dx)
        assert abs((plus.e_tot - minus.e_tot) / (2 * step) - g.flat[i]) < 1e-7
        np.testing.assert_allclose(
            (gp - gm).ravel() / (2 * step), h[i], atol=3e-7, rtol=0
        )


@pytest.mark.parametrize(
    "options",
    [
        {"rms_tolerance": 0},
        {"rms_tolerance": np.nan},
        {"covariance_tolerance": np.inf},
        {"covariance_tolerance": -1},
        {"finite_tolerances": [1, 2]},
        {"finite_tolerances": [1, 0, 1]},
    ],
)
def test_invalid_tolerances_without_rotation(mock_backend, options):
    SMD, _ = mock_backend
    with pytest.raises(ValueError, match="tolerance"):
        a.attach_smooth_cds(SMD(), check_rotation_on_attach=False, **options)
