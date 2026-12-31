# SPDX-License-Identifier: GPL-3.0-or-later
import json
import math
import subprocess
import sys
from fractions import Fraction
from itertools import permutations

import numpy as np
import pytest

from smooth_smd_toolkit import inv_refute as v
from smooth_smd_toolkit.inv_refute import (
    Equilibrium,
    FluxModel,
    _exact_balanced,
    _interior,
    _rref,
    _validate_state,
)


@pytest.fixture
def analytical_model():
    return {
        "A": [[1, 2]],
        "g": [0, -np.log(10.0)],
        "T": [[1]],
        "h": [0],
        "b": [0.1],
        "db": [0.1],
    }


def test_monomer_dimer_exact_adjoint(metric):
    K = 10.0
    C = 0.1
    M = 2 * C / (1 + np.sqrt(1 + 8 * K * C))
    D = K * M * M
    model = v.FluxModel([[1, 2]], [0, -np.log(K)], [[1]], [0])
    r = model.evaluate([C], [C])
    den = M + 4 * D
    expected = np.array([M / den, 2 * D / den, -1])
    assert (
        metric("monomer_dimer_concentration_error", np.max(abs(r["state"].x - [M, D])))
        < 1e-13
    )
    assert (
        metric("monomer_dimer_adjoint_error", np.max(abs(r["gradient"] - expected)))
        < 1e-13
    )
    assert (
        metric(
            "monomer_dimer_order_error",
            abs(r["order"] - (1 + 2 * K * M) / (1 + 4 * K * M)),
        )
        < 1e-13
    )
    st = r["state"]
    db = np.array([0.031])
    dg = np.array([0.12, -0.3])
    dy, dx = model.eq.response(st, db, dg)
    dlogx = dx / st.x
    assert (
        metric("implicit_balance_identity_error", np.max(abs(model.eq.A @ dx - db)))
        < 1e-13
    )
    assert (
        metric(
            "implicit_logx_identity_error",
            np.max(abs(dlogx - (model.eq.A.T @ dy - dg))),
        )
        < 1e-13
    )


def test_fixed_totals_saturation_adjoint(metric):
    K = 10.0
    E = 0.1
    S = 0.4
    a = 1 + K * (E + S)
    bound = 2 * K * E * S / (a + np.sqrt(a * a - 4 * K * K * E * S))
    den = 1 + K * (E + S - 2 * bound)
    model = v.FluxModel(
        [[1, 0, 1], [0, 1, 1]], [0, 0, -np.log(K)], [[1, 1]], [-np.log(K)]
    )
    r = model.evaluate([E, S], [0, S])
    assert (
        metric(
            "saturation_concentration_error",
            np.max(abs(r["state"].x - [E - bound, S - bound, bound])),
        )
        < 1e-13
    )
    assert metric("saturation_rate_error", abs(np.exp(r["log_rate"]) - bound)) < 1e-13
    assert (
        metric(
            "saturation_order_error",
            abs(r["order"] - S * K * (E - bound) / (den * bound)),
        )
        < 1e-13
    )
    # Binding energy shifts both bound reservoir and the matching rate state.
    directional = model.directional([E, S], [0, 0, 1], [1])
    assert metric("saturation_adjoint_error", abs(directional + 1 / den)) < 1e-13


def test_path_attribution_identity(metric):
    result = v.path_attribution(
        [[1, 2]],
        [[1]],
        [1.0],
        [0, -np.log(10.0)],
        [0.2],
        [0.1, -np.log(12.0)],
        [0.3],
        points=64,
    )
    assert metric("path_attribution_endpoint_error", result["absolute_error"]) < 1e-13
    assert abs(sum(result["contributions"]) - result["endpoint_difference"]) < 1e-13
    # Use the quadratic formula to check the low-total endpoints independently.
    low = v.path_attribution(
        [[1, 2]],
        [[1]],
        [0.1],
        [0, -np.log(10.0)],
        [0.2],
        [0.1, -np.log(12.0)],
        [0.3],
        points=64,
    )

    def exact_log_rate(C, gm, gd, h):
        K = np.exp(2 * gm - gd)
        M = 2 * C / (1 + np.sqrt(1 + 8 * K * C))
        return np.log(M) + gm - h

    exact = exact_log_rate(0.1, 0.1, -np.log(12.0), 0.3) - exact_log_rate(
        0.1, 0, -np.log(10.0), 0.2
    )
    assert (
        metric("path_low_total_analytical_identity_error", abs(low["integral"] - exact))
        < 1e-13
    )
    metric("path_low_total_default_solver_endpoint_error", low["absolute_error"])


def test_minimax_solution_and_structural_certificate(metric):
    # Independent exact solution: projection onto [2,3] x [-4,-3].
    problem = v.IntervalProblem(
        lambda x: (np.asarray(x), np.eye(2)), 2, [2, -4], [3, -3]
    )
    r = problem.solve(starts=2)
    assert r["status"] == "found"
    solution = np.asarray(r["shifts"])
    assert metric("minimax_known_optimum_error", abs(r["delta_min"] - 3)) < 1e-8
    assert (
        metric(
            "minimax_solution_violation",
            max(0, -np.min(problem.constraints(solution)[0])),
        )
        < 1e-8
    )
    assert np.max(abs(solution)) == r["delta_min"]
    cert = v.linear_component_certificate([[1]], [[1]], 0)
    impossible = v.IntervalProblem(
        lambda x: (np.array([1.0]), np.zeros((1, 1))), 1, [-0.25], [0.25], [cert]
    ).solve()
    assert impossible["status"] == "impossible"
    assert impossible["delta_min"] is None
    assert impossible["certificate"]["lower"] == impossible["certificate"]["upper"] == 1


def test_inventory_regression(reference, analytical_model):
    d = analytical_model
    a = v.FluxModel(d["A"], d["g"], d["T"], d["h"]).evaluate(d["b"], d["db"])
    b = reference("inventory")
    for key in a:
        if key == "state":
            for attr in ["x", "y", "C", "residual", "iterations"]:
                assert np.allclose(
                    getattr(a[key], attr), b[key][attr], rtol=1e-13, atol=1e-14
                )
        else:
            assert np.allclose(a[key], b[key], rtol=1e-13, atol=1e-14)

    def fun(x):
        return (np.asarray(x), np.eye(2))

    fit = v.IntervalProblem(fun, 2, [2, -4], [3, -3]).solve(starts=2)
    assert fit["max_violation"] == fit["rms_max_violation"] == 0.0
    assert abs(fit["delta_min"] - 3.0) < 2e-8


def test_cli_flux(tmp_path, reference, analytical_model):
    model = tmp_path / "analytical.json"
    model.write_text(json.dumps(analytical_model))
    out = tmp_path / "inventory.json"
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "smooth_smd_toolkit.inv_refute",
            str(model),
            "-o",
            str(out),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert not result.stderr
    expected = reference("flux")
    actual = json.loads(out.read_text())
    assert actual.keys() == expected.keys()
    for key in expected:
        np.testing.assert_allclose(actual[key], expected[key], rtol=1e-13, atol=1e-14)
    assert json.loads(out.read_text())["balance_residual"] < 1e-13


def test_tiny_totals_and_unequal_channel_weights():
    b = [1e-25]
    model = v.FluxModel([[1]], [100], [[1]], [0])
    out = model.evaluate(b, b)
    assert abs(out["state"].x[0] / b[0] - 1) < 1e-12
    assert abs(out["log_rate"] - (100 + np.log(b[0]))) < 1e-12
    assert abs(out["order"] - 1) < 1e-12
    assert model.eq._decimal_polish(np.array(b), out["state"].y).x[0] == b[0]
    model = v.FluxModel([[1]], [0], [[1], [2]], [0, 0], np.log([3, 2]))
    out = model.evaluate([0.5], [0.5])
    np.testing.assert_allclose(out["weights"], [0.75, 0.25], atol=1e-14)
    assert abs(out["log_rate"] - np.log(2.0)) < 1e-14
    assert np.max(abs(model.gauge_residual(out["gradient"]))) < 1e-14


def test_strict_rejection_and_exact_boundary():
    bad = v.IntervalProblem(
        lambda x: (np.array([0.9999999]), np.zeros((1, 1))), 1, [1], [2]
    )
    assert bad.solve(starts=1)["status"] == "not_found"
    edge = v.IntervalProblem(lambda x: (np.array([1.0]), np.zeros((1, 1))), 1, [1], [1])
    assert edge.solve(starts=1)["max_violation"] == 0.0


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize(
    "A,g,b,y", [([[1]], [730], [0], [0]), ([[1, 0]], [0, 1000], [1], [0])]
)
def test_infeasible_or_unrepresentable(A, g, b, y, fallback):
    eq = Equilibrium(A, g)
    with pytest.raises(ValueError, match="[Pp]ositive|boundary"):
        eq._decimal_polish(np.array(b), np.array(y)) if fallback else eq.solve(b)


@pytest.mark.parametrize("fallback", [False, True])
def test_signed_zero_interior(fallback):
    eq = Equilibrium([[1, -1]], [0, 0])
    s = (
        eq._decimal_polish(np.array([0.0]), np.array([0.0]))
        if fallback
        else eq.solve([0])
    )
    assert np.all(s.x > 0) and np.isfinite(s.x).all() and s.x[0] - s.x[1] == 0


@pytest.mark.parametrize("g", [0, 100])
def test_positive_tiny_total(g):
    out = FluxModel([[1]], [g], [[1]], [0]).evaluate([1e-25], [1e-25])
    assert out["state"].x[0] == pytest.approx(1e-25, rel=1e-12, abs=0)
    assert out["log_rate"] == pytest.approx(g + np.log(1e-25), abs=1e-12)
    assert out["order"] == pytest.approx(1, abs=1e-12)


def test_underflowed_initializer_can_recover_representable_solution():
    # An intermediate concentration can underflow before convergence.
    state = Equilibrium([[1]], [1000]).solve([1e-25])
    assert state.x[0] == pytest.approx(1e-25, rel=1e-12, abs=0)


BASE = np.array([[1.0, 1.0], [1.0, 0.0]])
BASES = [
    np.eye(2),
    [[1, 2], [-2, 1]],
    [[0, -1], [1, 0]],
    [[1, 1], [1, -1]],
    [[0.5, 0], [0, 2.0]],
    [[0.6, -0.8], [0.8, 0.6]],
    [[3, -7], [2, 5]],
]


@pytest.mark.parametrize("M", BASES)
@pytest.mark.parametrize("fallback", [False, True])
def test_boundary_in_every_component_basis(M, fallback):
    M = np.asarray(M)
    eq = Equilibrium(M @ BASE, [0, 40])
    b = M @ np.ones(2)
    with pytest.raises(ValueError, match="[Pp]ositive|boundary"):
        eq._decimal_polish(b, np.zeros(2)) if fallback else eq.solve(b)


@pytest.mark.parametrize("M", BASES)
@pytest.mark.parametrize("fallback", [False, True])
def test_adjacent_interior_default_initialization(M, fallback):
    M = np.asarray(M)
    A, b = M @ BASE, M @ np.array([1.0000000001, 1.0])
    eq = Equilibrium(A, [0, 40])
    st = eq._decimal_polish(b, np.zeros(2)) if fallback else eq.solve(b)
    assert np.all(np.isfinite(st.x)) and np.all(st.x > 0)
    assert np.linalg.matrix_rank(st.C) == 2
    assert np.all(np.linalg.eigvalsh(st.C) > 0)
    np.linalg.cholesky(st.C)
    rows, point = _interior(A, b)
    assert np.all(point > 0)
    for row in rows:
        residual = sum(a * Fraction(float(x)) for a, x in zip(row[:-1], st.x)) - row[-1]
        assert abs(residual) < abs(row[-1]) * Fraction(1, 10**12)
    np.testing.assert_allclose(st.C, (A * st.x) @ A.T, rtol=0, atol=0)


@pytest.mark.parametrize("b", [[1.0, 1.0], [0.9, 1.0]])
def test_rectangular_hidden_boundary_or_infeasible(b):
    with pytest.raises(ValueError, match="[Pp]ositive|boundary"):
        Equilibrium([[1, 1, 2], [1, 0, 2]], [0, 40, 0]).solve(b)


def test_unbounded_signed_cone():
    st = Equilibrium([[1, -1]], [0, 0]).solve([0])
    np.testing.assert_array_equal(st.x, [1, 1])


def test_validator_rejects_hidden_balance_error():
    with pytest.raises(ValueError, match="balance"):
        _validate_state(
            BASE, np.array([1.0000000001, 1.0]), np.array([1.0, 1e-20]), np.eye(2)
        )


@pytest.mark.parametrize("C", [np.zeros((2, 2)), np.diag([1.0, -1.0])])
def test_validator_rejects_degenerate_covariance(C):
    with pytest.raises(ValueError, match="Equilibrium Jacobian"):
        _validate_state(BASE, np.array([2.0, 1.0]), np.ones(2), C)


@pytest.mark.parametrize("fallback", [False, True])
def test_extremely_rescaled_boundary(fallback):
    M = np.diag([1e-6, 1e6])
    eq = Equilibrium(M @ BASE, [0, 40])
    with pytest.raises(ValueError, match="[Pp]ositive|boundary"):
        eq._decimal_polish(M @ np.ones(2), np.zeros(2)) if fallback else eq.solve(
            M @ np.ones(2)
        )


def test_unrepresentable_covariance_rejected():
    M = np.diag([1e-6, 1e6])
    with pytest.raises(ValueError, match="Equilibrium Jacobian"):
        Equilibrium(M @ BASE, [0, 40]).solve(M @ np.array([1.0000000001, 1.0]))


def test_failed_user_initialization_uses_interior_seed():
    st = Equilibrium(BASE, [0, 40]).solve([1.0000000001, 1.0], y0=[-1000, -1000])
    assert st.x[1] > 0 and np.linalg.matrix_rank(st.C) == 2


TRANSFORMS = [
    np.eye(2),
    [[1, 0], [3, -1]],
    [[1, 2], [-2, 1]],
    [[2, 1], [1, 1]],
    [[0, -1], [1, 0]],
    [[3, -7], [2, 5]],
]


def exact_transform(M, A, b):
    # Check that the transformation preserves the exact rational system.
    M, A, b = np.asarray(M), np.asarray(A), np.asarray(b)
    aa = np.array(
        [
            [
                float(
                    sum(
                        Fraction(float(m)) * Fraction(float(v))
                        for m, v in zip(row, col)
                    )
                )
                for col in A.T
            ]
            for row in M
        ]
    )
    bb = np.array(
        [
            float(sum(Fraction(float(m)) * Fraction(float(v)) for m, v in zip(row, b)))
            for row in M
        ]
    )
    before, _ = _rref([list(row) + [v] for row, v in zip(A, b)], A.shape[1])
    after, _ = _rref([list(row) + [v] for row, v in zip(aa, bb)], A.shape[1])
    assert before == after
    return aa, bb


@pytest.mark.parametrize("M", TRANSFORMS[:2])
@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("analytical_seed", [False, True])
def test_one_ulp_cancellation(M, fallback, analytical_seed):
    x = np.array([1 + 2**-52, 3 + 2**-51])
    A, b = exact_transform(M, np.eye(2), x)
    eq = Equilibrium(A, [0, 0])
    seed = np.linalg.solve(A.T, np.log(x)) if analytical_seed else np.zeros(2)
    st = (
        eq._decimal_polish(b, seed)
        if fallback
        else eq.solve(b, y0=seed if analytical_seed else None)
    )
    assert _exact_balanced(A, b, st.x)
    np.testing.assert_allclose(st.x, x, rtol=1e-12, atol=0)
    assert np.isfinite(st.x).all() and np.all(st.x > 0)
    assert np.linalg.matrix_rank(st.C) == 2
    np.linalg.cholesky(st.C)
    if A[1, 0] == 3:
        assert b[1] == 2**-52
        # Round each product separately, even when BLAS can fuse multiply-add.
        non_fma_residual = (
            float(A[1, 0]) * float(x[0]) + float(A[1, 1]) * float(x[1]) - float(b[1])
        )
        assert abs(non_fma_residual) / abs(b[1]) >= 1


@pytest.mark.parametrize("M", TRANSFORMS)
@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("interior", [False, True])
def test_integer_basis_equivalence(M, fallback, interior):
    A, b = exact_transform(M, [[1.0, 1.0], [1.0, 0.0]], [2.0 if interior else 1.0, 1.0])
    eq = Equilibrium(A, [0, 40])

    def solve():
        return eq._decimal_polish(b, np.zeros(2)) if fallback else eq.solve(b)

    if not interior:
        with pytest.raises(ValueError, match="[Pp]ositive|boundary"):
            solve()
    else:
        st = solve()
        np.testing.assert_allclose(st.x, [1, 1], rtol=1e-12, atol=0)
        assert _exact_balanced(A, b, st.x)
        np.linalg.cholesky(st.C)


@pytest.mark.parametrize("M", TRANSFORMS[:2])
def test_optional_refinement_cannot_veto_canonical_acceptance(M, monkeypatch):
    x = np.array([1 + 2**-52, 3 + 2**-51])
    A, b = exact_transform(M, np.eye(2), x)
    eq = Equilibrium(A, [0, 0])
    monkeypatch.setattr(v, "_refined", lambda *args: False)

    def failed_refinement(*args):
        raise RuntimeError("deliberately unavailable optional refinement")

    monkeypatch.setattr(eq, "_decimal_polish", failed_refinement)
    st = eq.solve(b, y0=np.linalg.solve(A.T, np.log(x)), maxiter=1)
    assert _exact_balanced(A, b, st.x)
    np.testing.assert_allclose(st.x, x, rtol=1e-12, atol=0)


def check(eq, b, st, expected):
    np.testing.assert_allclose(st.x, expected, rtol=1e-12, atol=0)
    assert _exact_balanced(eq.A, b, st.x)
    assert np.isfinite(st.y).all()
    np.linalg.cholesky(st.C)
    # Both covariance interfaces, including the input-basis scaling of the dual.
    np.testing.assert_allclose(st.C @ eq.solve_covariance(st, b), b, rtol=2e-14, atol=0)
    Q = eq.solve_covariance(st, energy_response=True)
    np.testing.assert_allclose(
        eq.A.T @ Q, eq.A.T @ np.linalg.solve(st.C, eq.A * st.x), rtol=2e-14, atol=2e-14
    )


@pytest.mark.parametrize("s", [1.0, 2.0**100, 2.0**-100, 2.0**140])
@pytest.mark.parametrize("path", ["public", "decimal"])
def test_large_energy_rescaled_counterexample(s, path):
    x = np.array([2.0, 3.0])
    g = np.full(2, 32768.0)
    eq = Equilibrium(s * np.eye(2), g)
    b = s * x
    st = eq.solve(b) if path == "public" else eq._decimal_polish(b, (g + np.log(x)) / s)
    check(eq, b, st, x)


@pytest.mark.parametrize("s", [2.0**100, 2.0**-100])
@pytest.mark.parametrize("path", ["public", "zero", "analytical"])
def test_zero_energy_rescaled_counterexample(s, path):
    x = np.array([2.0, 3.0])
    eq = Equilibrium(s * np.eye(2), [0.0, 0.0])
    b = s * x
    st = (
        eq.solve(b)
        if path == "public"
        else eq._decimal_polish(b, np.zeros(2) if path == "zero" else np.log(x) / s)
    )
    check(eq, b, st, x)


@pytest.mark.parametrize("energy", [0.0, 32768.0])
@pytest.mark.parametrize("path", ["public", "zero", "analytical"])
def test_shear_and_rescale(energy, path):
    s = 2.0**100
    A = s * np.array([[1.0, 0.0], [3.0, -1.0]])
    b = s * np.array([1 + 2**-52, 2**-52])
    x = np.array([1 + 2**-52, 3 + 2**-51])
    eq = Equilibrium(A, np.full(2, energy))
    seed = np.zeros(2) if path == "zero" else np.linalg.solve(A.T, eq.g + np.log(x))
    st = eq.solve(b) if path == "public" else eq._decimal_polish(b, seed)
    assert _exact_balanced(A, b, st.x)
    np.testing.assert_allclose(st.x, x, rtol=1e-12, atol=0)
    Q = eq.solve_covariance(st, energy_response=True)
    np.testing.assert_allclose(A.T @ Q, np.eye(2), rtol=2e-14, atol=2e-14)
    rhs = s * np.array([2.0, 1.0])
    np.testing.assert_allclose(
        st.C @ eq.solve_covariance(st, rhs), rhs, rtol=2e-14, atol=0
    )


@pytest.mark.parametrize("s", [2.0**100, 2.0**-100])
@pytest.mark.parametrize("energy", [0.0, 32768.0])
@pytest.mark.parametrize("path", ["public", "zero", "analytical"])
def test_rectangular_rescaling(s, energy, path):
    A = s * np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    x = np.array([2.0, 3.0, 2.0])
    eq = Equilibrium(A, np.full(3, energy))
    b = s * np.array([4.0, 3.0])
    seed = np.zeros(2) if path == "zero" else (energy + np.log(x[:2])) / s
    st = eq.solve(b) if path == "public" else eq._decimal_polish(b, seed)
    check(eq, b, st, x)


@pytest.mark.parametrize("s", [2.0**100, 2.0**-100])
@pytest.mark.parametrize("path", ["public", "decimal"])
def test_scaled_boundary_rejection(s, path):
    eq = Equilibrium(s * np.array([[1.0, 1.0], [1.0, 0.0]]), [0.0, 40.0])
    b = s * np.ones(2)
    with pytest.raises(ValueError, match="[Pp]ositive|boundary"):
        eq.solve(b) if path == "public" else eq._decimal_polish(b, np.zeros(2))


@pytest.mark.parametrize("seed", [600000.0, -600000.0, 1e100, -1e100])
@pytest.mark.parametrize("s", [1.0, 2.0**100, 2.0**-100])
def test_extreme_decimal_seed_recovers(s, seed):
    x = np.array([2.0, 3.0])
    eq = Equilibrium(s * np.eye(2), [0.0, 0.0])
    b = s * x
    check(eq, b, eq._decimal_polish(b, np.full(2, seed / s)), x)


@pytest.mark.parametrize(
    "A,g,b",
    [
        ([[1.0]], [730.0], [0.0]),
        ([[1.0, 0.0]], [0.0, 1000.0], [1.0]),
        ([[1.0, 1.0], [1.0, 0.0]], [0.0, 40.0], [1.0, 1.0]),
    ],
)
@pytest.mark.parametrize("path", ["public", "decimal"])
def test_original_domain_rejections(A, g, b, path):
    eq = Equilibrium(A, g)
    with pytest.raises(ValueError, match="[Pp]ositive|boundary|underflow"):
        eq.solve(b) if path == "public" else eq._decimal_polish(b, np.zeros(len(b)))


@pytest.mark.parametrize("b", list(permutations([1e-9, 1e-10, 1.0])))
def test_square_interior_permutations(b, monkeypatch):
    monkeypatch.setattr(v, "linprog", lambda *a, **kw: pytest.fail("square LP"))
    st = Equilibrium(np.eye(3), np.zeros(3)).solve(b)
    np.testing.assert_allclose(st.x, b, rtol=1e-13, atol=0)


@pytest.mark.parametrize("tiny", [1e-10, 1e-13])
def test_skewed_rectangular_permutations(tiny):
    A = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    for perm in permutations(range(3)):
        st = Equilibrium(A[:, perm], np.zeros(3)).solve([tiny, 1.0])
        np.testing.assert_allclose(
            st.x[np.argsort(perm)], [tiny / 2, tiny / 2, 1.0], rtol=1e-12, atol=0
        )


@pytest.mark.parametrize("k", [1e12, 1e16])
def test_channel_offset(k):
    r = FluxModel([[1]], [0], [[1], [1]], [k, k]).evaluate([1.0], [1.0])
    np.testing.assert_array_equal(r["weights"], [0.5, 0.5])
    assert sum(r["weights"]) == r["order"] == 1.0


@pytest.mark.parametrize("k", [0.0, 1e12, 1e16])
def test_large_gauge_shift(k):
    model = FluxModel([[1]], [k], [[1], [1]], [k, k])
    seed = None
    for _ in range(2):
        r = model.evaluate([0.1], [0.1], y0=seed)
        assert r["log_rate"] == pytest.approx(math.log(0.2), abs=2e-15)
        np.testing.assert_array_equal(r["weights"], [0.5, 0.5])
        np.testing.assert_allclose(r["gradient"], [1.0, -0.5, -0.5], rtol=2e-15)
        assert r["order"] == pytest.approx(1.0, abs=2e-15)
        np.testing.assert_allclose(r["state"].x, [0.1], rtol=2e-15)
        seed = r["state"].y
        assert seed[0] == k + math.log(0.1)


def test_list_observables():
    fit = v.IntervalProblem(lambda x: ([x[0]], [[1.0]]), 1, [-1], [1]).solve(starts=1)
    assert fit["observables"] == [0.0]


def test_rectangular_gauge_with_warm_start():
    A = np.array([[1.0, 1.0, 2.0], [1.0, 0.0, 1.0]])
    T = np.array([[1.0, 1.0], [2.0, 1.0]])
    shift = np.array([1e16, -1e16])
    b = [0.3, 0.1]
    base = FluxModel(A, [0, 0, 0], T, [0, 0]).evaluate(b, b)
    model = FluxModel(A, A.T @ shift, T, T @ shift)
    result = model.evaluate(b, b, y0=base["state"].y + shift)
    for key in ("weights", "gradient", "log_rate", "order", "order_gradient"):
        np.testing.assert_allclose(result[key], base[key], atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(result["state"].x, base["state"].x, rtol=1e-14)


@pytest.mark.parametrize("prefactor", [1e16, [1e16, 1e16]])
def test_unequal_channel_powers(prefactor):
    r = FluxModel([[1]], [0], [[1], [2]], [1e16, 1e16], prefactor).evaluate(
        [0.5], [0.5]
    )
    np.testing.assert_array_equal(r["weights"], [2 / 3, 1 / 3])
    assert r["order"] == 4 / 3
    assert r["log_rate"] == math.log(0.75)


@pytest.mark.parametrize("bad", [0, [[0]], [0, 0]])
def test_vector_shapes(bad):
    with pytest.raises(ValueError):
        Equilibrium([[1]], bad)
    with pytest.raises(ValueError):
        FluxModel([[1]], [0], [[1]], bad)
    model = FluxModel([[1]], [0], [[1]], [0])
    with pytest.raises(ValueError):
        model.evaluate(bad)
    with pytest.raises(ValueError):
        model.evaluate([1], bad)
    with pytest.raises(ValueError):
        model.eq.response(model.eq.solve([1]), db=bad)


@pytest.mark.parametrize("index", [0.9, True, np.bool_(False)])
def test_reference_indices(index):
    with pytest.raises(ValueError):
        v.fix_component_gauge([[1]], [0], [[1]], [0], [index])


@pytest.mark.parametrize(
    "args",
    [
        (-1, 0, 1, "proof"),
        (True, 0, 1, "proof"),
        (0.5, 0, 1, "proof"),
        (0, 2, 1, "proof"),
        (0, 0, np.inf, "proof"),
        (0, np.nan, 1, "proof"),
        (0, 0, 1, " "),
    ],
)
def test_invalid_certificate(args):
    with pytest.raises(ValueError):
        v.RangeCertificate(*args)


@pytest.mark.parametrize(
    "lo,hi",
    [
        (0, [1]),
        ([0], [[1]]),
        ([], []),
        ([0], [1, 2]),
        ([np.nan], [1]),
        ([0], [np.inf]),
        ([2], [1]),
    ],
)
def test_invalid_intervals(lo, hi):
    with pytest.raises(ValueError):
        v.IntervalProblem(None, 1, lo, hi)


@pytest.mark.parametrize("n", [False, 0, -1, 1.5])
def test_invalid_dimension(n):
    with pytest.raises(ValueError):
        v.IntervalProblem(None, n, [0], [1])


@pytest.mark.parametrize(
    "y,jac",
    [([0], [[1], [1]]), ([[0], [0]], [[1], [1]]), ([0, 0], [1, 1]), ([0, 0], [[1, 1]])],
)
def test_interval_output_shapes(y, jac):
    problem = v.IntervalProblem(lambda x: (y, jac), 1, [0, 0], [1, 1])
    with pytest.raises(ValueError, match="shape"):
        problem.solve(starts=1)


@pytest.mark.parametrize(
    "options",
    [
        {"starts": 0},
        {"starts": True},
        {"maxiter": 0},
        {"maxiter": 1.5},
        {"bisect_steps": -1},
        {"bisect_steps": 0.5},
        {"initial": [[0]]},
        {"initial": [0, 0]},
        {"initial": [np.nan]},
        {"search_bound": 0},
        {"search_bound": np.inf},
        {"search_bound": np.nan},
        {"search_bound": [2]},
    ],
)
def test_invalid_interval_solver_options(options):
    problem = v.IntervalProblem(lambda x: (x, [[1]]), 1, [0], [1])
    with pytest.raises(ValueError):
        problem.solve(**options)
