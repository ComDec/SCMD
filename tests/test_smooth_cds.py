# SPDX-License-Identifier: GPL-3.0-or-later
import os
import subprocess
import sys
from pathlib import Path

import mpmath as mp
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from smooth_smd_toolkit import smooth_cds as s
from smooth_smd_toolkit.pyscf_adapter import rotational_preflight
from smooth_smd_toolkit.smooth_cds_core import areas

SY = ["O", "H", "H"]
X = np.array([[0, 0, 0], [0, 0.75, 0.58], [0, -0.75, 0.58]]) / s.B


@pytest.mark.parametrize(
    "r,z",
    [
        (r, z)
        for r in (0.1, 0.15, 0.5, 1.6, 2.4)
        for z in (0.01, 0.025, 0.05, 0.1, 0.2, 1.0, 10.0)
    ],
)
def test_gaussian_high_precision(r, z, metric):
    residual = []
    with mp.workdps(90):
        rr, zz = mp.mpf(r), mp.mpf(z)

        def f(d):
            if d == 0:
                a = rr / zz
                return mp.erfc(a) + 2 * a * mp.exp(-a * a) / mp.sqrt(mp.pi)
            a = (d + rr) / zz
            b = (d - rr) / zz
            return (mp.erfc(-b) + mp.erfc(a)) / 2 + zz * (
                mp.exp(-b * b) - mp.exp(-a * a)
            ) / (2 * mp.sqrt(mp.pi) * d)

        for d in [
            0.0,
            z * 1e-8,
            z * 0.0010000001,
            z * 0.04999999,
            np.nextafter(s.core.SERIES_CUTOFF * z, 0.0),
            s.core.SERIES_CUTOFF * z,
            np.nextafter(s.core.SERIES_CUTOFF * z, np.inf),
            z * 0.05000001,
            z * 0.051,
            z * 0.25,
            r - z * 0.01,
            r,
            r + z * 0.01,
        ]:
            if d < 0:
                continue
            dd = mp.mpf(d)
            ref = [
                f(dd),
                mp.diff(f, dd, 1) if d else mp.mpf(0),
                mp.diff(f, dd, 2)
                if d
                else 8
                * rr**3
                * mp.exp(-((rr / zz) ** 2))
                / (3 * mp.sqrt(mp.pi) * zz**5),
            ]
            actual = s.switch(np.array([d]), r, z, "gaussian")
            errors = [
                abs(float(a[0]) - float(b)) / (1 + abs(float(b)))
                for a, b in zip(actual, ref)
            ]
            residual.extend(errors)
            assert max(errors) < 1e-12, (r, z, d, errors)
    metric(f"kernel_scaled_error_r{r}_z{z}", max(residual))


def test_gradient_central_fd(metric):
    _e, g, _h = s.evaluate(SY, X)
    step = 1e-5
    fd = np.zeros_like(X)
    for i in range(X.size):
        dx = np.zeros(X.size)
        dx[i] = step
        dx = dx.reshape(X.shape)
        fd.flat[i] = (
            s.evaluate(SY, X + dx, order=0) - s.evaluate(SY, X - dx, order=0)
        ) / (2 * step)
    assert metric("gradient_central_fd_max_Eh_bohr", np.max(abs(fd - g))) < 1e-10


def test_hessian_central_fd_and_symmetry(metric):
    _, _g, h = s.evaluate(SY, X)
    step = 1e-5
    fd = np.zeros_like(h)
    for i in range(X.size):
        dx = np.zeros(X.size)
        dx[i] = step
        dx = dx.reshape(X.shape)
        fd[:, i] = (
            s.evaluate(SY, X + dx, order=1)[1] - s.evaluate(SY, X - dx, order=1)[1]
        ).ravel() / (2 * step)
    assert metric("hessian_central_fd_max_Eh_bohr2", np.max(abs(fd - h))) < 1e-9
    assert (
        metric("hessian_asymmetry_inf_Eh_bohr2", np.linalg.norm(h - h.T, np.inf))
        < 1e-13
    )


def test_translation_and_rotation_covariance(metric):
    e, g, h = s.evaluate(SY, X)
    et, gt, ht = s.evaluate(SY, X + [1.3, -2.1, 0.7])
    assert metric("translation_energy_error", abs(e - et)) < 1e-15
    assert metric("translation_gradient_error", np.max(abs(g - gt))) < 1e-14
    assert metric("translation_hessian_error", np.max(abs(h - ht))) < 1e-13
    assert metric("net_gradient_error", np.max(abs(g.sum(0)))) < 1e-14
    assert (
        metric(
            "translation_hessian_null_error",
            np.max(abs(h @ np.tile(np.eye(3), (3, 1)))),
        )
        < 1e-13
    )
    Q = Rotation.from_rotvec([0.37, -0.51, 0.29]).as_matrix()
    for ng in [590, 5810]:
        e, g, h = s.evaluate(SY, X, ng=ng)
        er, gr, hr = s.evaluate(SY, X @ Q.T, ng=ng)
        J = np.kron(np.eye(3), Q)
        metrics = [
            metric(f"rotation_ng{ng}_energy", abs(e - er)),
            metric(f"rotation_ng{ng}_gradient", np.max(abs(gr - g @ Q.T))),
            metric(f"rotation_ng{ng}_hessian", np.max(abs(hr - J @ h @ J.T))),
        ]
        gate = rotational_preflight(SY, X, ng=ng)
        metric(
            f"rotation_ng{ng}_infinitesimal_covariance", gate["covariance_F_Eh_bohr"]
        )
        if ng == 5810:
            assert gate["passed"]
            assert max(metrics) < 1e-10
        else:
            assert not gate["passed"]
            assert gate["covariance_F_Eh_bohr"] > 1e-5
            assert metrics[2] > 1e-6


@pytest.mark.parametrize(
    "kind,ng,solvent",
    [
        ("gaussian", 5810, "N,N-dimethylacetamide"),
        ("gaussian", 590, "water"),
        ("quintic", 590, "toluene"),
    ],
)
def test_molecular_derivatives(reference, kind, ng, solvent, metric):
    ref = reference("derivatives")[solvent]
    # Add a C/N/O/H geometry to exercise environment-dependent tensions.
    cases = [
        (SY, X),
        (
            ["C", "N", "O", "H"],
            np.array([[0, 0, 0], [1.4, 0.1, 0], [2.3, 1, 0.1], [-0.7, 0.6, 0.4]]) / s.B,
        ),
    ]
    for (symbols, x), b in zip(cases, ref, strict=True):
        for order in [0, 1, 2]:
            a = s.evaluate(symbols, x, kind=kind, ng=ng, solvent=solvent, order=order)
            aa = [a] if order == 0 else a
            bb = b[: order + 1]
            for av, bv in zip(aa, bb):
                err = metric(
                    f"parity_{kind}_{ng}_{solvent}_{len(symbols)}_order{order}_{np.ndim(av)}",
                    np.max(abs(np.asarray(av) - bv)),
                )
                assert err < 1e-14


def test_core_is_independent_of_smd_tables():
    code = """
import sys
class Block:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.endswith(('smd_parameters', 'smd_pin_audit')):
            raise ModuleNotFoundError(fullname)
sys.meta_path.insert(0, Block())
from smooth_smd_toolkit.smooth_cds_core import evaluate
e, g, h = evaluate([1.6], [[0,0,0]], [-3.0])
assert e < 0 and (g == 0).all() and (h == 0).all()
"""
    subprocess.run(
        [sys.executable, "-B", "-c", code],
        check=True,
        env=dict(os.environ, PYTHONPATH=str(Path(s.__file__).resolve().parents[1])),
    )


@pytest.mark.parametrize("width", [0.0, -1.0, 1e-100, np.inf, 1e308])
def test_invalid_radial_width(width):
    with pytest.raises(ValueError, match="radial domain"):
        s.gaussian_switch(0, 1.6, width)


def test_geometry_domain_and_monatomic():
    e, g, h = s.evaluate(["He"], [[0, 0, 0]])
    assert np.isfinite(e) and not np.any(g) and not np.any(h)
    with pytest.raises(ValueError, match="Coincident"):
        s.evaluate(SY, [[0, 0, 0], [0, 0, 0], [0, 0, 1]])
    with pytest.raises(ValueError, match="coordinates"):
        s.evaluate(["He"], [[0, float("nan"), 0]])
    for symbol in ("X", "ghost", "Og"):
        with pytest.raises(ValueError, match=symbol):
            s.evaluate([symbol], [[0, 0, 0]])
    with pytest.raises(ValueError, match="radial domain"):
        s.gaussian_switch(0, 0.0, 0.1)
    inside, outside = s.gaussian_switch([0.0, 3.2], 1.6, 1e-4)[0]
    assert inside == 0.0 and outside == 1.0


def test_radial_erf_derivatives():
    d = np.array([1.5, 1.61, 1.7])
    _f, p, q = s.switch(d, 1.6, 0.1, "erf_radial")
    step = 1e-6
    up = s.switch(d + step, 1.6, 0.1, "erf_radial")
    down = s.switch(d - step, 1.6, 0.1, "erf_radial")
    assert np.max(abs((up[0] - down[0]) / (2 * step) - p)) < 2e-9
    assert np.max(abs((up[1] - down[1]) / (2 * step) - q)) < 2e-8


def test_coarse_symmetric_h2_cannot_pass_rotation_gate(metric):
    gate = rotational_preflight(
        ["H", "H"], np.array([[0, 0, -1.35], [0, 0, 1.35]]) / s.B, ng=6, solvent="water"
    )
    assert gate["covariance_F_Eh_bohr"] < 1e-5
    assert gate["rot_rms"] == gate["covariance_F_Eh_bohr"] / np.sqrt(6)
    assert (
        metric(
            "coarse_h2_max_finite_rotation_energy_kcal_mol", gate["max_energy_kcal_mol"]
        )
        > 0.1
    )
    assert not gate["passed"]
    assert len(gate["orientation_errors"]) == 3


def test_import_and_evaluate_without_pyscf():
    code = """
import sys
class Block:
 def find_spec(self, fullname, path=None, target=None):
  if fullname.split('.')[0] in ('pyscf','gpu4pyscf','cupy'):
   raise ModuleNotFoundError('blocked optional backend: '+fullname)
sys.meta_path.insert(0,Block())
from smooth_smd_toolkit.smooth_cds import evaluate
from smooth_smd_toolkit.pyscf_adapter import attach_smooth_cds
assert evaluate(['O','H','H'],[[0,0,0],[0,1.4,1.1],[0,-1.4,1.1]])[0] != 0
try: attach_smooth_cds(object())
except ImportError as exc: assert 'optional' in str(exc)
else: raise AssertionError('missing PySCF did not fail cleanly')
"""
    subprocess.run(
        [sys.executable, "-B", "-c", code], check=True, capture_output=True, text=True
    )


@pytest.mark.parametrize("ng", [0, 1, -1, 7, 6.0])
@pytest.mark.parametrize("entry", ["areas", "energy_grad", "hessian"])
def test_grid_contract(ng, entry):
    with pytest.raises(ValueError, match="Lebedev"):
        if entry == "areas":
            areas([1.6], [[0, 0, 0]], ng=ng)
        else:
            s.evaluate(
                ["O"], np.zeros((1, 3)), ng=ng, order=1 if entry == "energy_grad" else 2
            )


@pytest.mark.parametrize("v", [0.0, 1e-120, 1e-310, 5e-324])
@pytest.mark.parametrize("gradient", [0.0, 1e-180])
def test_tiny_coordination_power(v, gradient):
    if v == 0 and gradient != 0:
        with pytest.raises(ValueError, match="zero gradient"):
            s.Jet(v, np.array([gradient]), np.ones((1, 1))) ** 1.3
        return
    with np.errstate(over="raise", invalid="raise"):
        value = s.Jet(v, np.array([gradient]), np.ones((1, 1))) ** 1.3
    assert np.isfinite(value.h).all() and np.isfinite(value.g).all()
    if v:
        with mp.workdps(70):
            p = mp.mpf(1.3)
            expected = (
                p * mp.mpf(v) ** (p - 1)
                + p * (p - 1) * mp.mpf(v) ** (p - 2) * mp.mpf(gradient) ** 2
            )
            assert value.h[0, 0] == pytest.approx(float(expected), abs=0, rel=1e-13)


def test_power_domain():
    with pytest.raises(ValueError):
        s.Jet(-1.0, np.zeros(1), np.zeros((1, 1))) ** 1.3


@pytest.mark.parametrize(
    "alias,canonical",
    [
        ("DMA", "N,N-dimethylacetamide"),
        ("dmf", "N,N-dimethylformamide"),
        ("DMSO", "dimethylsulfoxide"),
        ("thf", "tetrahydrofuran"),
        ("MeOH", "methanol"),
        ("EtOH", "ethanol"),
        ("MeCN", "acetonitrile"),
        ("CH2Cl2", "dichloromethane"),
        ("DCM", "dichloromethane"),
        ("CHCl3", "chloroform"),
        ("Water", "water"),
    ],
)
def test_named_solvents(alias, canonical):
    from smooth_smd_toolkit.smd_parameters import resolve_solvent

    assert resolve_solvent(alias) == canonical
    assert resolve_solvent(canonical.swapcase()) == canonical
    for actual, expected in zip(
        s.evaluate(SY, X, alias), s.evaluate(SY, X, canonical), strict=True
    ):
        np.testing.assert_array_equal(actual, expected)


def test_solvent_table():
    from smooth_smd_toolkit.smd_parameters import resolve_solvent, solvent_db

    assert len(solvent_db) == 180
    for name in solvent_db:
        if name:
            assert resolve_solvent(name) == name
    with pytest.raises(ValueError, match="Unknown solvent"):
        resolve_solvent("unknown")


@pytest.mark.parametrize(
    "order,g,h",
    [
        (1, np.zeros((1, 3)), None),
        (1, np.full(3, np.nan), None),
        (2, np.zeros(3), np.zeros(3)),
        (2, np.zeros(3), np.full((3, 3), np.nan)),
    ],
)
def test_invalid_tension_derivatives(order, g, h):
    with pytest.raises(ValueError, match="tension"):
        s.core.evaluate([2.0], [[0, 0, 0]], [s.Jet(1, g, h)], ng=6, order=order)


def test_radial_center_before_tail_filter():
    with pytest.raises(ValueError, match="sphere center"):
        areas(
            [2.0, 3.0],
            [[0, 0, 0], [2, 0, 0]],
            zeta=0.1,
            ng=6,
            kind="erf_radial",
            order=2,
        )


def test_tension_memory():
    import tracemalloc

    x = np.zeros((40, 3))
    x[:, 0] = 1.4 * np.arange(40)
    tracemalloc.start()
    try:
        jets = s.tensions(["C"] * 40, x, "dma", order=2)
        assert len(jets) == 40
        assert tracemalloc.get_traced_memory()[1] < 10_000_000
    finally:
        tracemalloc.stop()


def test_cached_lebedev_arrays_read_only():
    from smooth_smd_toolkit._lebedev import MakeAngularGrid, SphGenOh

    for grid in (
        MakeAngularGrid(0),
        MakeAngularGrid(1),
        MakeAngularGrid(590),
        SphGenOh(0, 0, 0, 1),
    ):
        assert not grid.flags.writeable
        with pytest.raises(ValueError):
            grid.flat[0] = 42
