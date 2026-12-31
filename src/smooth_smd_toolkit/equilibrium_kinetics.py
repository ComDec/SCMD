# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The SCMD Authors
"""Compute equilibrium concentrations and rates at fixed component totals.

A has one row per component and one column per species. Energies are in RT units.
"""

import argparse
import json
import math
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import least_squares, linprog, minimize


@dataclass
class State:
    y: np.ndarray
    x: np.ndarray
    C: np.ndarray
    residual: float
    iterations: int


def _refined(residual, totals, tol, A, x):
    """Check whether the input balances need another Newton step."""
    scale = np.where(totals != 0, np.abs(totals), np.abs(A) @ x)
    ratio = np.divide(
        np.abs(residual), scale, out=np.full_like(residual, np.inf), where=scale > 0
    )
    return (
        np.isfinite(x).all()
        and np.max(np.abs(residual)) < tol
        and np.max(ratio) < 1e-12
    )


def _positive_float(x):
    if not np.isfinite(x).all() or np.any(x <= 0):
        raise ValueError(
            "Concentrations must be finite and positive in float64; rescale the free energies"
        )


def _rref(rows, width):
    """Exact elimination: floats denote their exact binary rational values."""
    rows = [list(map(Fraction, row)) for row in rows]
    pivots = []
    for j in range(width):
        k = next((k for k in range(len(pivots), len(rows)) if rows[k][j]), None)
        if k is None:
            continue
        i = len(pivots)
        rows[i], rows[k] = rows[k], rows[i]
        q = rows[i][j]
        rows[i] = [v / q for v in rows[i]]
        for k in range(len(rows)):
            if k != i:
                q = rows[k][j]
                rows[k] = [v - q * w for v, w in zip(rows[k], rows[i])]
        pivots.append(j)
    return rows, pivots


def _vertex(eq, active, n):
    """Recover a max-min vertex using the suggested order of tight constraints."""
    system = eq[:]
    rank = len(eq)
    for i in active:
        row = [Fraction(0)] * (n + 2)
        if i < n:
            row[i], row[n] = Fraction(1), Fraction(-1)
        else:
            row[n], row[-1] = Fraction(1), Fraction(1)
        reduced, ps = _rref(system + [row], n + 1)
        if len(ps) > rank:
            system = reduced[: len(ps)]
            rank = len(ps)
        if rank == n + 1:
            break
    vertex = [row[-1] for row in system]
    if rank != n + 1 or vertex[-1] <= 0 or any(v < vertex[-1] for v in vertex[:-1]):
        return None
    if any(sum(row[i] * vertex[i] for i in range(n + 1)) != row[-1] for row in eq):
        raise ValueError(
            "Starting concentrations do not satisfy the component balances"
        )
    return vertex[:-1]


def _column_scales(rows, scale):
    # Equilibrate columns after normalizing each nonzero balance by its RHS.
    for col in zip(*(row[:-1] for row in rows)):
        norm = max(abs(a / (row[-1] or scale)) for a, row in zip(col, rows))
        yield 1 / norm if norm else scale


@lru_cache(maxsize=256)
def _interior_cached(aa, bb):
    m, n = len(aa), len(aa[0])
    rows, pivots = _rref([list(row) + [b] for row, b in zip(aa, bb)], n)
    if len(pivots) != m:
        raise ValueError("Rows of A must be linearly independent")
    if m == n:
        solution = [row[-1] for row in rows]
        if min(solution) <= 0:
            raise ValueError(
                "No positive concentrations satisfy the component balances"
            )
        point = np.array(list(map(float, solution)))
        _positive_float(point)
        return rows, point

    free = [j for j in range(n) if j not in pivots]
    scale = max(abs(row[-1]) for row in rows) or Fraction(1)
    for scales in ([scale] * n, _column_scales(rows, scale)):
        scales = list(scales)
        # LP variables are x_j / scales[j].
        eq = [
            [a * c for a, c in zip(row, scales)] + [Fraction(0), row[-1]]
            for row in rows
        ]
        norms = [max(map(abs, row)) for row in eq]
        normalized = np.array(
            [[float(a / norm) for a in row] for row, norm in zip(eq, norms)]
        )
        lp = linprog(
            np.r_[np.zeros(n), -1.0],
            A_ub=np.column_stack([-np.eye(n), np.ones(n)]),
            b_ub=np.zeros(n),
            A_eq=normalized[:, :-1],
            b_eq=normalized[:, -1],
            bounds=[(None, None)] * n + [(0, 1)],
            method="highs",
        )
        if not lp.success:
            continue
        x = [Fraction(0)] * n
        for j in free:
            x[j] = scales[j] * Fraction(float(lp.x[j]) if lp.x[j] > 0 else 1e-16)
        for i, row in zip(pivots, rows):
            x[i] = row[-1] - sum(row[j] * x[j] for j in free)
        if min(x) > 0:
            point = np.array(list(map(float, x)))
            if np.all(point > 0):
                _positive_float(point)
                return rows, point

        slack = abs(np.r_[lp.x[:n], 1.0] - lp.x[-1])
        for order in (range(n + 1), reversed(range(n + 1)), free + pivots + [n]):
            vertex = _vertex(eq, sorted(order, key=slack.__getitem__), n)
            if vertex is not None:
                point = np.array([float(v * c) for v, c in zip(vertex, scales)])
                if np.all(point > 0):
                    _positive_float(point)
                    return rows, point
    raise ValueError(
        "No positive solution to the balance equations (infeasible or boundary)"
    )


def _interior(A, b):
    return _interior_cached(tuple(map(tuple, A)), tuple(map(float, b)))


def _exact_balanced(A, b, x):
    rows, _ = _interior(A, b)
    xx = list(map(Fraction, map(float, x)))
    for row in rows:
        terms = [a * v for a, v in zip(row[:-1], xx)]
        scale = abs(row[-1]) or sum(map(abs, terms))
        residual = abs(sum(terms) - row[-1])
        if not scale or residual >= scale * Fraction(1, 10**12):
            return False
    return True


def _validate_state(A, b, x, C):
    _positive_float(x)
    if not np.isfinite(C).all() or np.linalg.matrix_rank(C) != len(C):
        raise ValueError(
            "Equilibrium Jacobian is singular in float64; check for redundant components"
        )
    try:
        np.linalg.cholesky(C)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Equilibrium Jacobian is not positive definite") from exc
    if not _exact_balanced(A, b, x):
        raise ValueError("Solution failed the component balance check")


def _decimal_solve(matrix, rhs):
    """Solve a Decimal system with one or more right-hand sides."""
    m = len(matrix)
    vector = isinstance(rhs[0], Decimal)
    r = [[v] for v in rhs] if vector else rhs
    width = len(r[0])
    mat = [list(matrix[j]) + list(r[j]) for j in range(m)]
    for j in range(m):
        k = max(range(j, m), key=lambda k: abs(mat[k][j]))
        mat[j], mat[k] = mat[k], mat[j]
        if mat[j][j] == 0:
            raise RuntimeError("Singular matrix at working precision")
        for k in range(j + 1, m):
            q = mat[k][j] / mat[j][j]
            for column in range(j, m + width):
                mat[k][column] -= q * mat[j][column]
    ans = [[Decimal(0)] * width for _ in range(m)]
    for j in reversed(range(m)):
        for t in range(width):
            ans[j][t] = (
                mat[j][m + t] - sum(mat[j][k] * ans[k][t] for k in range(j + 1, m))
            ) / mat[j][j]
    return [row[0] for row in ans] if vector else ans


def _vector(values, size, name):
    try:
        a = np.asarray(values, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid {name} vector") from exc
    if size is None:
        if a.ndim != 1 or not a.size:
            raise ValueError(f"{name} must be a nonempty vector")
        size = a.size
    if a.shape != (size,) or not np.isfinite(a).all():
        raise ValueError(f"{name} must be a finite vector of length {size}")
    return a


def _index(value):
    return (
        isinstance(value, (int, np.integer))
        and not isinstance(value, bool)
        and value >= 0
    )


class Equilibrium:
    """Solve positive mass-action equilibria subject to component balances A x = b."""

    def __init__(self, A, g):
        self.A = np.asarray(A, dtype=float)
        if self.A.ndim != 2 or not self.A.size or not np.isfinite(self.A).all():
            raise ValueError("Expected a finite nonempty matrix A")
        self.g = _vector(g, self.A.shape[1], "g")
        if np.linalg.matrix_rank(self.A) != self.A.shape[0]:
            raise ValueError("Rows of A must be linearly independent")

    def solve(self, b, y0=None, tol=8e-14, maxiter=300):
        A, g = self.A, self.g
        b = _vector(b, A.shape[0], "b")
        _, interior = _interior(A, b)
        if A.shape[0] == A.shape[1]:
            # Square balances determine the concentrations directly.
            x = interior.copy()
            C = (A * x) @ A.T
            _validate_state(A, b, x, C)
            y = np.linalg.solve(A.T, g + np.log(x))
            if not np.isfinite(y).all():
                raise ValueError("Dual potential overflowed float64")
            return State(y, x, C, float(np.max(abs(A @ x - b))), 0)

        warm = np.linalg.lstsq(A.T, g + np.log(interior), rcond=None)[0]
        y = np.zeros(len(b)) if y0 is None else np.asarray(y0, dtype=float).copy()

        def state(y):
            z = A.T @ y - g
            if np.max(z) > 700:
                return None
            x = np.exp(z)
            v = A @ x - b
            C = (A * x) @ A.T
            return x, v, C

        candidate = None
        # Bound logarithmic concentration steps; damp the strictly convex dual.
        for it in range(maxiter):
            s = state(y)
            if s is None:
                y *= 0.5
                continue
            x, v, C = s
            err = float(np.max(abs(v)))
            if _exact_balanced(A, b, x):
                try:
                    _validate_state(A, b, x, C)
                except ValueError:
                    if candidate is None:
                        raise
                    break
                candidate = State(y.copy(), x, C, err, it)
                if _refined(v, b, tol, A, x):
                    if np.linalg.cond(C) > 1e6:
                        try:
                            return self._decimal_polish(b, y)
                        except (ValueError, RuntimeError, ArithmeticError):
                            return candidate
                    return candidate
            try:
                step = np.linalg.solve(C, v)
            except np.linalg.LinAlgError:
                break
            alpha = min(1.0, 5 / max(np.max(abs(A.T @ step)), 1e-300))
            phi = np.sum(x.astype(np.longdouble)) - np.dot(
                b.astype(np.longdouble), y.astype(np.longdouble)
            )
            accepted = False
            for _ in range(60):
                yn = y - alpha * step
                sn = state(yn)
                if sn is not None:
                    xn, vn, _ = sn
                    pn = np.sum(xn.astype(np.longdouble)) - np.dot(
                        b.astype(np.longdouble), yn.astype(np.longdouble)
                    )
                    if pn <= phi - 1e-4 * alpha * float(v @ step) or (
                        err < 1e-6 and np.max(abs(vn)) < err
                    ):
                        y = yn
                        accepted = True
                        break
                alpha *= 0.5
            if not accepted:
                break
        # Restart from the positive interior solution.
        try:
            return self._decimal_polish(b, warm)
        except (ValueError, RuntimeError, ArithmeticError):
            if candidate is not None:
                return candidate
            raise

    def _decimal_polish(self, b, y0):
        """Refine the dual solution in a row-reduced component basis."""
        b = _vector(b, self.A.shape[0], "b")
        rows, interior = _interior(self.A, b)
        m, n = self.A.shape
        pivots = [next(j for j in range(n) if row[j]) for row in rows]
        if len(pivots) != m:
            raise ValueError("Rows of A must be linearly independent")
        with localcontext() as ctx:
            ctx.prec = max(
                100, int(np.log10(max(1.0, float(np.max(np.abs(self.g)))))) + 90
            )

            def D(v):
                return Decimal.from_float(float(v))

            def F(f):
                return Decimal(f.numerator) / Decimal(f.denominator)

            a = [[F(v) for v in row[:-1]] for row in rows]
            bb = [F(row[-1]) for row in rows]
            g = list(map(D, self.g))
            BT = [[D(self.A[k, pivots[j]]) for k in range(m)] for j in range(m)]
            seed = np.asarray(y0, dtype=float)
            if seed.shape != (m,) or not np.isfinite(seed).all():
                raise ValueError("Invalid initial dual potential")
            y = [sum(BT[j][k] * D(seed[k]) for k in range(m)) for j in range(m)]

            def at(y):
                x = [
                    (sum(a[k][i] * y[k] for k in range(m)) - g[i]).exp()
                    for i in range(n)
                ]
                v = [sum(a[k][i] * x[i] for i in range(n)) - bb[k] for k in range(m)]
                c = [
                    [
                        sum(a[k][i] * x[i] * a[column][i] for i in range(n))
                        for column in range(m)
                    ]
                    for k in range(m)
                ]
                phi = sum(x) - sum(vv * yy for vv, yy in zip(bb, y))
                return x, v, c, phi

            # Refit extreme starting potentials before exponentiation.
            z0 = [sum(a[k][i] * y[k] for k in range(m)) - g[i] for i in range(n)]
            if any(abs(z) > 700 for z in z0):
                gram = [
                    [sum(a[j][i] * a[k][i] for i in range(n)) for k in range(m)]
                    for j in range(m)
                ]
                target = [g[i] + D(interior[i]).ln() for i in range(n)]
                y = _decimal_solve(
                    gram, [sum(a[k][i] * target[i] for i in range(n)) for k in range(m)]
                )
            for it in range(500):
                x, v, c, phi = at(y)
                scales = [
                    abs(total) if total else sum(abs(a[k][i]) * x[i] for i in range(n))
                    for k, total in enumerate(bb)
                ]
                if all(
                    abs(q) <= scale * Decimal("1e-35") for q, scale in zip(v, scales)
                ):
                    xx = np.array(list(map(float, x)))
                    _positive_float(xx)
                    y_in = _decimal_solve(BT, y)
                    yy = np.array(list(map(float, y_in)))
                    if not np.isfinite(yy).all():
                        raise ValueError(
                            "Dual potential overflowed float64 in input component basis"
                        )
                    cc = (self.A * xx) @ self.A.T
                    residual = self.A @ xx - b
                    err = float(np.max(abs(residual)))
                    if _exact_balanced(self.A, b, xx):
                        _validate_state(self.A, b, xx, cc)
                        return State(yy, xx, cc, err, it)
                    break
                step = _decimal_solve(c, v)
                z = max(abs(sum(a[k][i] * step[k] for k in range(m))) for i in range(n))
                alpha = min(Decimal(1), Decimal(5) / max(z, Decimal("1e-70")))
                descent = sum(vv * ss for vv, ss in zip(v, step))
                for _ in range(100):
                    yn = [yy - alpha * ss for yy, ss in zip(y, step)]
                    _xn, _vn, _cn, pn = at(yn)
                    if pn <= phi - Decimal(".0001") * alpha * descent:
                        y = yn
                        break
                    alpha /= 2
                else:
                    break
        raise RuntimeError(
            "Equilibrium solver did not converge to the balance tolerance"
        )

    def solve_covariance(self, state, rhs=None, energy_response=False):
        """Rebuild ill-conditioned covariance matrices in Decimal before solving."""
        rr = self.A * state.x if energy_response else np.asarray(rhs, dtype=float)
        if np.linalg.cond(state.C) < 1e6:
            return np.linalg.solve(state.C, rr)

        vector = rr.ndim == 1
        with localcontext() as ctx:
            ctx.prec = 80

            def D(v):
                return Decimal.from_float(float(v))

            a = [[D(v) for v in row] for row in self.A]
            x = list(map(D, state.x))
            m, n = self.A.shape
            c = [
                [sum(a[j][i] * x[i] * a[k][i] for i in range(n)) for k in range(m)]
                for j in range(m)
            ]
            if energy_response:
                r = [[a[j][i] * x[i] for i in range(n)] for j in range(m)]
            else:
                r = (
                    [[D(v)] for v in rr]
                    if vector
                    else [[D(v) for v in row] for row in rr]
                )
            ans = _decimal_solve(c, r)
            result = np.array([[float(v) for v in row] for row in ans])
            return result[:, 0] if vector else result

    def response(self, state, db=None, dg=None):
        db = np.zeros(self.A.shape[0]) if db is None else _vector(db, len(self.A), "db")
        dg = np.zeros(len(self.g)) if dg is None else np.asarray(dg)
        dy = (
            self.solve_covariance(state, db)
            + self.solve_covariance(state, energy_response=True) @ dg
        )
        return dy, state.x * (self.A.T @ dy - dg)


class FluxModel:
    """Combine equilibrium populations with rate states given as rows of T."""

    def __init__(self, A, g, T, h, log_prefactor=0.0):
        self.eq = Equilibrium(A, g)
        self.T = np.atleast_2d(np.asarray(T, dtype=float))
        if self.T.ndim != 2 or not self.T.size or self.T.shape[1] != len(self.eq.A):
            raise ValueError("Rate-state shape mismatch")
        self.h = _vector(h, len(self.T), "h")
        self.log_prefactor = np.asarray(log_prefactor, dtype=float)
        if (
            self.log_prefactor.shape not in ((), self.h.shape)
            or not np.isfinite(self.log_prefactor).all()
            or not np.isfinite(self.T).all()
        ):
            raise ValueError(
                "Rate energies, stoichiometries and scalar or per-channel log prefactors must be finite"
            )

    def _channels(self, state, h, pivots):
        pref = np.broadcast_to(self.log_prefactor, h.shape)
        largest = max(
            np.max(abs(v)) for v in (self.h, self.eq.g, pref, h, state.y, self.T)
        )
        if largest <= 1e6:
            ell = self.T @ state.y - h + pref
            scale = abs(self.T) @ abs(state.y) + abs(h) + abs(pref)
            if np.all(abs(ell) >= 0.5 * scale) and max(scale) <= 1e6:
                peak = max(ell)
                raw = np.exp(ell - peak)
                total = float(raw.sum())
                return raw / total, float(peak + math.log(total))

        # Recover potentials from pivot concentrations before subtracting large offsets.
        with localcontext() as ctx:
            ctx.prec = 80 + math.ceil(math.log10(max(1, largest)))
            D = Decimal.from_float
            basis = [[D(float(v)) for v in row] for row in self.eq.A[:, pivots].T]
            rhs = [D(float(self.eq.g[i])) + D(float(state.x[i])).ln() for i in pivots]
            y = _decimal_solve(basis, rhs)
            logs = [
                sum(D(float(t)) * v for t, v in zip(row, y)) - D(float(e)) + D(float(p))
                for row, e, p in zip(self.T, self.h, pref)
            ]
            peak = max(logs)
            raw = [(v - peak).exp() for v in logs]
            total = sum(raw)
            return np.array([float(v / total) for v in raw]), float(peak + total.ln())

    def evaluate(self, b, db=None, y0=None):
        A, T = self.eq.A, self.T
        _, pivots = _rref(A, A.shape[1])
        gauge = fix_component_gauge(A, self.eq.g, T, self.h, pivots)
        shift = gauge["component_shift"]
        reduced = Equilibrium(A, gauge["g"])
        seed = None if y0 is None else np.asarray(y0, dtype=float) - shift
        try:
            st = reduced.solve(b, seed)
        except RuntimeError:
            st = reduced.solve(b)
        x = st.x
        w, log_rate = self._channels(st, gauge["h"], pivots)
        st.y += shift
        v = w @ T
        Q = self.eq.solve_covariance(st, energy_response=True)
        # Contract after solving to reduce cancellation near saturation.
        grad = v @ Q
        H = A.T @ Q - np.eye(len(x))
        Jflux = np.column_stack([T @ Q, -np.eye(len(w))])
        result = {
            "state": st,
            "log_rate": log_rate,
            "gradient": np.r_[grad, -w],
            "weights": w,
            "logx_jacobian": H,
        }
        if db is not None:
            q = self.eq.solve_covariance(st, _vector(db, len(A), "db"))
            tq = T @ q
            n = float(w @ tq)
            # derivative of C^{-1}db plus derivative of flux mixture weights.
            dCq = A @ ((x * (A.T @ q))[:, None] * H)
            dq = -self.eq.solve_covariance(st, dCq)
            result["order"] = n
            result["order_gradient"] = (w * (tq - n)) @ Jflux + np.r_[
                w @ T @ dq, np.zeros(len(w))
            ]
        return result

    def gauge_residual(self, gradient):
        """Componentwise conservation sum rule for a log-rate energy gradient."""
        gradient = np.asarray(gradient, dtype=float)
        split = self.eq.A.shape[1]
        if gradient.shape != (split + len(self.T),):
            raise ValueError("Wrong energy gradient shape")
        return self.eq.A @ gradient[:split] + self.T.T @ gradient[split:]

    def directional(self, b, dg, dh, db=None):
        r = self.evaluate(b)
        dy, _ = self.eq.response(r["state"], db, dg)
        return float(r["weights"] @ (self.T @ dy - np.asarray(dh)))


def hammett(model, b, dg_dsigma, dh_dsigma, db_dsigma=None):
    return model.directional(b, dg_dsigma, dh_dsigma, db_dsigma) / np.log(10.0)


def apparent_kie(model_H, b_H, model_D, b_D):
    return float(
        np.exp(model_H.evaluate(b_H)["log_rate"] - model_D.evaluate(b_D)["log_rate"])
    )


def path_attribution(A, T, b, g0, h0, g1, h1, points=64, *, log_prefactor=0.0):
    g0, h0, g1, h1 = map(np.asarray, [g0, h0, g1, h1])
    delta = np.r_[g1 - g0, h1 - h0]
    z, w = leggauss(points)
    parts = np.zeros(len(delta))
    for t, wt in zip((z + 1) / 2, w / 2):
        model = FluxModel(A, g0 + t * (g1 - g0), T, h0 + t * (h1 - h0), log_prefactor)
        parts += wt * model.evaluate(b)["gradient"] * delta
    exact = (
        FluxModel(A, g1, T, h1, log_prefactor).evaluate(b)["log_rate"]
        - FluxModel(A, g0, T, h0, log_prefactor).evaluate(b)["log_rate"]
    )
    return {
        "contributions": parts.tolist(),
        "integral": float(parts.sum()),
        "endpoint_difference": exact,
        "absolute_error": abs(float(parts.sum()) - exact),
        "quadrature_points": points,
    }


@dataclass
class RangeCertificate:
    observable: int
    lower: float
    upper: float
    proof: str

    def __post_init__(self):
        if not _index(self.observable):
            raise ValueError("observable must be a non-negative integer")
        if (
            not all(
                isinstance(v, (int, float, np.integer, np.floating))
                and math.isfinite(v)
                for v in (self.lower, self.upper)
            )
            or self.lower > self.upper
        ):
            raise ValueError("Expected finite lower <= upper")
        if not isinstance(self.proof, str) or not self.proof.strip():
            raise ValueError("A nonempty proof is required")


def fix_component_gauge(A, g, T, h, reference_indices):
    """Return formation energies with m independent reference species fixed to zero.

    The same component shift is applied to equilibrium and rate-state energies.
    Free coordinates exclude exactly these reference indices.
    """
    A, T = np.asarray(A, dtype=float), np.asarray(T, dtype=float)
    if A.ndim != 2 or T.ndim != 2 or T.shape[1] != len(A):
        raise ValueError("Incompatible component matrices")
    g, h = _vector(g, A.shape[1], "g"), _vector(h, len(T), "h")
    refs = np.asarray(reference_indices, dtype=object)
    if refs.ndim != 1 or not all(_index(i) for i in refs):
        raise ValueError("Reference indices must be non-negative integers")
    if len(refs) != A.shape[0] or len(set(refs)) != len(refs):
        raise ValueError("Choose one independent species reference per component")
    if np.any(refs >= A.shape[1]):
        raise ValueError("Reference index out of range")
    refs = refs.astype(int)
    system, pivots = _rref(np.column_stack((A[:, refs].T, g[refs])), len(refs))
    if len(pivots) != len(refs):
        raise np.linalg.LinAlgError("Singular reference basis")
    exact = [row[-1] for row in system]
    with localcontext() as ctx:
        magnitude = max(1.0, np.max(abs(g)), np.max(abs(h), initial=0.0))
        ctx.prec = max(100, math.ceil(math.log10(magnitude)) + 90)
        shift = [Decimal(v.numerator) / Decimal(v.denominator) for v in exact]

        def reduce_energies(values, columns):
            return np.array(
                [
                    float(
                        Decimal.from_float(float(value))
                        - sum(
                            Decimal.from_float(float(a)) * d for a, d in zip(col, shift)
                        )
                    )
                    for value, col in zip(values, columns)
                ]
            )

        g_reduced = reduce_energies(g, A.T)
        h_reduced = reduce_energies(h, T)
    return {
        "g": g_reduced,
        "h": h_reduced,
        "component_shift": np.array(list(map(float, shift))),
        "free_indices": [i for i in range(len(g)) if i not in refs],
    }


def linear_component_certificate(A, T, component_index, observable_index=0):
    """Find the order of a free component with concentration-independent prefactors."""
    A = np.asarray(A, dtype=float)
    T = np.atleast_2d(np.asarray(T, dtype=float))
    j = component_index
    cols = np.flatnonzero(A[j] != 0)
    if len(cols) != 1:
        return None
    col = cols[0]
    if A[j, col] != 1 or np.count_nonzero(A[:, col]) != 1:
        return None
    powers = T[:, j]
    if not np.all(powers == powers[0]):
        return None
    n = float(powers[0])
    return RangeCertificate(
        observable_index,
        n,
        n,
        f"Only the free species carries this component. Its activity equals the total "
        f"and all rate states have exponent {n}.",
    )


class IntervalProblem:
    """Search for feasible shifts. Returned minima are numerical upper bounds.

    The status "impossible" requires a range certificate that excludes a target.
    An unsuccessful numerical search returns "not_found".
    """

    def __init__(self, fun, n, lo, hi, certificates=()):
        self.fun = fun
        if not _index(n) or n < 1:
            raise ValueError("n must be a positive integer")
        self.n = int(n)
        self.lo = _vector(lo, None, "lo").copy()
        self.hi = _vector(hi, self.lo.size, "hi").copy()
        self.certificates = tuple(certificates)
        if any(c.observable >= self.lo.size for c in self.certificates):
            raise ValueError("Certificate observable out of range")
        if np.any(self.lo > self.hi):
            raise ValueError("Each lower bound must be at most its upper bound")

    def structural(self):
        for c in self.certificates:
            if c.upper < self.lo[c.observable] or c.lower > self.hi[c.observable]:
                return {
                    "status": "impossible",
                    "delta_min": None,
                    "delta_rms": None,
                    "certificate": c.__dict__,
                }

    def _evaluate(self, x):
        y, J = self.fun(x)
        y, J = np.asarray(y, dtype=float), np.asarray(J, dtype=float)
        if y.shape != self.lo.shape:
            raise ValueError(f"Observables must have shape {self.lo.shape}")
        expected = (self.lo.size, self.n)
        if J.shape != expected:
            raise ValueError(f"Jacobian must have shape {expected}")
        return y, J

    def constraints(self, x):
        y, J = self._evaluate(x)
        return np.r_[y - self.lo, self.hi - y], np.vstack([J, -J])

    def violation(self, x):
        y, _ = self._evaluate(x)
        if not np.isfinite(y).all():
            return float("inf")
        return float(np.maximum(np.maximum(self.lo - y, y - self.hi), 0.0).max())

    def solve(
        self,
        starts=4,
        seed=17,
        maxiter=250,
        initial=None,
        bisect_steps=0,
        search_bound=40.0,
    ):
        for name, value, minimum in (
            ("starts", starts, 1),
            ("maxiter", maxiter, 1),
            ("bisect_steps", bisect_steps, 0),
        ):
            if not _index(value) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if (
            not isinstance(search_bound, (int, float, np.integer, np.floating))
            or isinstance(search_bound, bool)
            or not math.isfinite(search_bound)
            or search_bound <= 0
        ):
            raise ValueError("search_bound must be finite and positive")
        search_bound = float(search_bound)
        n = self.n
        seeds = [np.zeros(n) if initial is None else _vector(initial, n, "initial")]
        structural = self.structural()
        if structural:
            return structural
        rng = np.random.default_rng(seed)
        tries = []
        solutions = []
        if initial is not None and len(seeds) < starts:
            seeds.append(np.zeros(n))
        seeds += [rng.normal(0, 3, n) for _ in range(max(0, starts - len(seeds)))]

        # Move optimizer boundaries slightly into nonzero-width intervals.
        # Verification always uses the original closed intervals.
        margin = np.minimum(1e-8, (self.hi - self.lo) / 4)
        tightening = np.tile(margin, 2)

        def inner(x):
            c, jacobian = self.constraints(x)
            return c - tightening, jacobian

        def keep(x):
            if np.max(abs(x)) <= search_bound and self.violation(x) == 0.0:
                solutions.append(np.r_[x, np.max(abs(x))])

        def con(z):
            c, _J = inner(z[:n])
            return np.r_[c, z[-1] - z[:n], z[-1] + z[:n]]

        def jac(z):
            c, J = inner(z[:n])
            return np.vstack(
                [
                    np.column_stack([J, np.zeros(len(c))]),
                    np.column_stack([-np.eye(n), np.ones(n)]),
                    np.column_stack([np.eye(n), np.ones(n)]),
                ]
            )

        best_attempt = None
        for x in seeds:
            keep(x)

            def feasibility(v, jac=False):
                c, J = inner(v)
                return J * (c < 0)[:, None] if jac else np.minimum(c, 0)

            warm = least_squares(
                feasibility,
                np.clip(x, -search_bound, search_bound),
                jac=lambda v: feasibility(v, True),
                bounds=(-search_bound, search_bound),
                max_nfev=maxiter,
                ftol=1e-10,
                xtol=1e-10,
                gtol=1e-9,
            )
            x = warm.x
            keep(x)
            warm_violation = self.violation(x)
            if best_attempt is None or warm_violation < best_attempt["max_violation"]:
                best_attempt = {
                    "max_violation": warm_violation,
                    "shifts": x.tolist(),
                    "observables": self._evaluate(x)[0].tolist(),
                }
            res = minimize(
                lambda z: z[-1],
                np.r_[x, max(abs(x), default=0)],
                jac=lambda z: np.r_[np.zeros(n), 1.0],
                constraints={"type": "ineq", "fun": con, "jac": jac},
                bounds=[(-search_bound, search_bound)] * n + [(0, search_bound)],
                method="SLSQP",
                options={"ftol": 2e-10, "maxiter": maxiter},
            )
            violation = self.violation(res.x[:n])
            tries.append(
                {
                    "success": bool(res.success),
                    "message": res.message,
                    "iterations": res.nit,
                    "violation": violation,
                    "objective": float(res.x[-1]),
                }
            )
            keep(res.x[:n])
        if not solutions:
            return {
                "status": "not_found",
                "delta_min": None,
                "delta_rms": None,
                "starts": tries,
                "best_attempt": best_attempt,
                "numerical_search_bound": search_bound,
            }
        z = min(solutions, key=lambda z: z[-1])
        x = z[:n]
        upper = float(max(abs(x)))
        rms_solutions = [zz[:n] for zz in solutions]
        for zz in solutions:
            res = minimize(
                lambda v: float(v @ v / (2 * n)),
                zz[:n],
                jac=lambda v: v / n,
                constraints={
                    "type": "ineq",
                    "fun": lambda v: inner(v)[0],
                    "jac": lambda v: inner(v)[1],
                },
                bounds=[(-search_bound, search_bound)] * n,
                method="SLSQP",
                options={"ftol": 1e-11, "maxiter": maxiter},
            )
            if self.violation(res.x) == 0.0:
                rms_solutions.append(res.x)
        rms = min(rms_solutions, key=lambda v: v @ v)
        history = []
        low = 0.0
        high = upper
        candidate = x.copy()
        for _ in range(bisect_steps):
            mid = (low + high) / 2

            def slack(v):
                c, J = inner(v)
                neg = np.minimum(c, 0)
                return float(neg @ neg / 2), J.T @ neg

            fit = minimize(
                slack,
                np.clip(candidate, -mid, mid),
                jac=True,
                bounds=[(-mid, mid)] * n,
                method="L-BFGS-B",
                options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": maxiter},
            )
            violation = self.violation(fit.x)
            history.append(
                {"delta": mid, "violation": violation, "feasible": violation == 0.0}
            )
            if violation == 0.0:
                high = mid
                candidate = fit.x
            else:
                low = mid
        if float(np.max(abs(candidate))) < upper:
            x = candidate
            upper = float(np.max(abs(x)))
            if float(x @ x) < float(rms @ rms):
                rms = x
        if self.violation(x) != 0.0 or self.violation(rms) != 0.0:
            raise RuntimeError(
                "Solution violates the target intervals on repeat evaluation"
            )
        return {
            "status": "found",
            "delta_min": upper,
            "delta_rms": float(np.sqrt(np.mean(rms * rms))),
            "rms_at_minimax": float(np.sqrt(np.mean(x * x))),
            "shifts": x.tolist(),
            "rms_shifts": rms.tolist(),
            "observables": self._evaluate(x)[0].tolist(),
            "max_violation": self.violation(x),
            "rms_max_violation": self.violation(rms),
            "starts": tries,
            "slack_bisection": history,
            "numerical_search_bound": search_bound,
        }


def main(argv=None, prog="scmd kinetics"):
    from .cli import _run

    return _run(_main, argv, prog)


def _main(argv, prog):
    from .cli import emit, output_options

    p = argparse.ArgumentParser(prog=prog, description=__doc__)
    p.add_argument("model", help="JSON with A,g,T,h,b and optional db")
    output_options(p)
    a = p.parse_args(argv)
    d = json.loads(Path(a.model).read_text())
    if not isinstance(d, dict):
        raise TypeError("Expected a JSON object")
    for key in ("A", "g", "T", "h", "b"):
        if key not in d:
            raise ValueError(f"Missing required JSON key: {key}")
    r = FluxModel(d["A"], d["g"], d["T"], d["h"], d.get("log_prefactor", 0)).evaluate(
        d["b"], d.get("db")
    )
    s = r.pop("state")
    r.update(balance_residual=s.residual, concentrations=s.x.tolist())
    r = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in r.items()}
    summary = f"{len(s.x)} species | log rate {r['log_rate']:.9g}"
    if len(s.x) <= 4:
        summary += " | concentrations " + ", ".join(f"{c:.8f}" for c in s.x)
    if -700 < r["log_rate"] < 700:
        summary += f" | rate {math.exp(r['log_rate']):.8g}"
    if "order" in r:
        summary += f" | reaction order {r['order']:.8g}"
    emit(a, r, summary + f" | balance residual {s.residual:.3g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
