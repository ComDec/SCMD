# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The SCMD Authors
"""Analytical surface area and CDS derivatives from caller-supplied radii and tensions.

Each Gaussian factor is the exact single-ball exterior convolution. Molecular
areas use products of these factors on numerical Lebedev grids.
"""

import math

import numpy as np
from scipy.special import erfc

from ._lebedev import LEBEDEV_NGRID, MakeAngularGrid

B = 0.529177210903
KC = 627.5094740631
MIN_WIDTH = 1e-4
MAX_LENGTH = 1e100
SERIES_CUTOFF = 0.05


class Jet:
    """Scalar value and its Cartesian derivatives."""

    def __init__(self, v, g, h):
        self.v = float(v)
        self.g = g
        self.h = h

    def __add__(self, other):
        if not isinstance(other, Jet):
            return Jet(self.v + other, self.g, self.h)
        return Jet(self.v + other.v, self.g + other.g, self.h + other.h)

    __radd__ = __add__

    def __mul__(self, other):
        if not isinstance(other, Jet):
            return Jet(self.v * other, self.g * other, self.h * other)
        grad = self.g * other.v + other.g * self.v
        hess = self.h * other.v + other.h * self.v
        if self.h.size:
            hess = hess + np.outer(self.g, other.g) + np.outer(other.g, self.g)
        return Jet(self.v * other.v, grad, hess)

    __rmul__ = __mul__

    def __pow__(self, power):
        """Differentiate a coordination power.

        At zero coordination, the fractional-power branch requires vanishing first derivatives.
        """
        v = self.v
        if power == 1:
            return Jet(v, self.g.copy(), self.h.copy())
        if v == 0 and 1 < power < 2 and not np.all(self.g == 0):
            raise ValueError(
                "Fractional powers between 1 and 2 require zero gradient at zero"
            )
        if power == 0 or (v == 0 and power > 1 and power != 2):
            return Jet(float(power == 0), np.zeros_like(self.g), np.zeros_like(self.h))
        if v < 0 and not float(power).is_integer():
            raise ValueError("Fractional powers require nonnegative values")
        if v == 0 and power < 1:
            raise ValueError("Singular derivative at zero")
        first = power * v ** (power - 1)
        hess = first * self.h
        if self.h.size and np.any(self.g):
            if 0 < v < 1e-100 and 0 < power < 2:
                # Scale each factor before the outer product to avoid both
                # overflow of v**(p-2) and underflow of the gradient product.
                scaled = (self.g / math.sqrt(v)) * v ** ((power - 1) / 2)
                hess += power * (power - 1) * np.outer(scaled, scaled)
            else:
                hess += (
                    power * (power - 1) * v ** (power - 2) * np.outer(self.g, self.g)
                )
        return Jet(v**power, first * self.g, hess)


def switch(d, r, z, kind):
    """f, df/dd, d2f/dd2. Quintic spans [r-z,r+z].

    The Gaussian switch uses a Taylor series near the sphere center.
    """
    d, r = _radial_domain(d, r, z)
    if kind == "erf_radial":
        u = (d - r) / z
        e = np.exp(-u * u) / np.sqrt(np.pi)
        return 0.5 * erfc(-u), e / z, -2 * u * e / z**2
    if kind == "quintic":
        t = np.clip((d - r + z) / (2 * z), 0, 1)
        f = t**3 * (10 + t * (-15 + 6 * t))
        p = 30 * t**2 * (1 - t) ** 2 / (2 * z)
        q = 60 * t * (1 - t) * (1 - 2 * t) / (4 * z * z)
        return f, p, q
    if kind != "gaussian":
        raise ValueError(kind)
    return _gaussian_switch(d, r, z)


def gaussian_series(d, r, z):
    """Even Taylor series through d^16; r,z in Angstrom.

    c[2k] = exp(-a^2)/sqrt(pi) *
       (2 H[2k-1](a)/(2k)! + H[2k+1](a)/(2k+1)!), a=r/z.
    Thus f''(0)=8 r^3 exp(-(r/z)^2)/(3 sqrt(pi) z^5).
    Used for d/z <= 0.05 to avoid cancellation near the center.
    The exponentially small terms evaluate to zero below the float64 underflow limit.
    """
    d, r = np.broadcast_arrays(np.asarray(d, float), np.asarray(r, float))
    a = r / z
    t = d / z
    # Hermite terms are negligible once a > 40 in the series domain.
    a = np.minimum(a, 40.0)
    e = np.exp(-a * a) / np.sqrt(np.pi)
    hs = [np.ones_like(a), 2 * a]
    for n in range(1, 17):
        hs.append(2 * a * hs[-1] - 2 * n * hs[-2])
    f = erfc(a) + 2 * a * e
    p = np.zeros_like(a)
    q = np.zeros_like(a)
    for k in range(1, 9):
        c = e * (
            2 * hs[2 * k - 1] / math.factorial(2 * k)
            + hs[2 * k + 1] / math.factorial(2 * k + 1)
        )
        f = f + c * t ** (2 * k)
        p = p + (2 * k) * c * t ** (2 * k - 1) / z
        q = q + (2 * k) * (2 * k - 1) * c * t ** (2 * k - 2) / z**2
    return f, p, q


def gaussian_direct(d, r, z):
    """Closed-form exterior probability and analytical radial derivatives."""
    d, r = np.broadcast_arrays(np.asarray(d, float), np.asarray(r, float))
    a = (d + r) / z
    b = (d - r) / z
    ea = np.exp(-a * a)
    eb = np.exp(-b * b)
    # expm1 avoids subtraction of nearly equal exponentials near the centre.
    D = eb * (-np.expm1(-4 * d * r / z**2))
    Dp = (-2 * b * eb + 2 * a * ea) / z
    Dpp = ((4 * b * b - 2) * eb - (4 * a * a - 2) * ea) / z**2
    sq = np.sqrt(np.pi)
    f = 0.5 * (erfc(-b) + erfc(a)) + z / (2 * sq) * D / d
    p = D / (sq * z) + z / (2 * sq) * (Dp / d - D / d**2)
    q = Dp / (sq * z) + z / (2 * sq) * (Dpp / d - 2 * Dp / d**2 + 2 * D / d**3)
    return f, p, q


def _radial_domain(d, r, z):
    d, r = np.broadcast_arrays(np.asarray(d, float), np.asarray(r, float))
    if (
        not np.isfinite(z)
        or not MIN_WIDTH <= z <= MAX_LENGTH
        or not np.isfinite(d).all()
        or np.any((d < 0) | (d > MAX_LENGTH))
        or not np.isfinite(r).all()
        or np.any((r <= 0) | (r > MAX_LENGTH))
    ):
        raise ValueError(
            "Invalid radial domain: require d >= 0, r > 0, zeta >= 1e-4 A and lengths up to 1e100 A"
        )
    return d, r


def gaussian_switch(d, r, z):
    return _gaussian_switch(*_radial_domain(d, r, z), z)


def _gaussian_switch(d, r, z):
    small = d <= SERIES_CUTOFF * z
    out = [np.empty_like(d) for _ in range(3)]
    for mask, fn in [(small, gaussian_series), (~small, gaussian_direct)]:
        if np.any(mask):
            for target, value in zip(out, fn(d[mask], r[mask], z)):
                target[mask] = value
    return tuple(out)


def validate_grid(ng):
    if (
        isinstance(ng, (bool, np.bool_))
        or not isinstance(ng, (int, np.integer))
        or ng <= 1
        or ng not in LEBEDEV_NGRID
    ):
        raise ValueError(
            f"ng must be a supported Lebedev point count greater than 1; got {ng!r}"
        )


def areas(radii, x, zeta=0.10, ng=5810, kind="gaussian", order=2):
    """SASA and its Cartesian derivatives in angstrom units."""
    validate_grid(ng)
    x, rad = validate_geometry(x, radii, zeta, kind, order)
    n = len(x)
    dim = 3 * n
    grid = MakeAngularGrid(ng)
    out = []
    for i in range(n):
        # Spheres more than twelve widths away have negligible overlap.
        separation = np.linalg.norm(x - x[i], axis=1)
        active = separation <= rad[i] + rad + 12 * zeta
        active[i] = False
        js = np.flatnonzero(active)
        points = x[i] + rad[i] * grid[:, :3]
        vec = points[:, None, :] - x[js]
        d = np.linalg.norm(vec, axis=2)
        if kind == "erf_radial" and order and np.any(d == 0):
            raise ValueError(
                "erf_radial has no Cartesian derivative at a sampled sphere center"
            )
        f, fp, fpp = switch(d, rad[js][None, :], zeta, kind)
        # Skip vanishing factors before dividing by them.
        keep = np.all(f > 1e-300, axis=1)
        f = f[keep]
        fp = fp[keep]
        fpp = fpp[keep]
        vec = vec[keep]
        d = d[keep]
        weights = 4 * np.pi * rad[i] ** 2 * grid[keep, 3] * np.prod(f, axis=1)
        val = np.sum(weights)
        if not order:
            out.append(Jet(val, np.zeros(0), np.zeros((0, 0))))
            continue
        u = np.divide(
            vec, d[:, :, None], out=np.zeros_like(vec), where=d[:, :, None] != 0
        )
        ld = fp / f
        columns = (
            3
            * np.r_[
                i,
                js,
            ].reshape(-1, 1)
            + np.arange(3)
        ).ravel()
        g = np.zeros((len(weights), len(columns)))
        for k, j in enumerate(js):
            term = ld[:, k, None] * u[:, k, :]
            g[:, :3] += term
            g[:, 3 * k + 3 : 3 * k + 6] -= term
        grad = np.zeros(dim)
        grad[columns] = weights @ g
        hess = np.zeros((dim, dim)) if order == 2 else np.zeros((0, 0))
        if order == 2:
            ldd = fpp / f - ld**2
            local = (g.T * weights) @ g
            for k, j in enumerate(js):
                uu = u[:, k, :, None] * u[:, k, None, :]
                tang = np.divide(
                    ld[:, k], d[:, k], out=ldd[:, k].copy(), where=d[:, k] != 0
                )
                hh = np.einsum(
                    "p,pab->ab",
                    weights,
                    ldd[:, k, None, None] * uu + tang[:, None, None] * (np.eye(3) - uu),
                )
                si = slice(0, 3)
                sj = slice(3 * k + 3, 3 * k + 6)
                local[si, si] += hh
                local[sj, sj] += hh
                local[si, sj] -= hh
                local[sj, si] -= hh
            hess[np.ix_(columns, columns)] = local
        out.append(Jet(val, grad, hess))
    return out


def validate_geometry(coords_A, radii_A, zeta, kind, order):
    """Validate the geometry and return coordinates and radii in angstroms."""
    x = np.asarray(coords_A, dtype=float)
    radii = np.asarray(radii_A, dtype=float)
    if order not in (0, 1, 2):
        raise ValueError("order must be 0, 1 or 2")
    if radii.ndim != 1 or not len(radii) or x.shape != (len(radii), 3):
        raise ValueError("Expected N positive radii and N Cartesian coordinate triples")
    if not np.isfinite(x).all() or np.any(np.abs(x) > MAX_LENGTH / 4):
        raise ValueError("Invalid coordinates")
    _radial_domain(0.0, radii, zeta)
    if kind not in ("gaussian", "quintic", "erf_radial"):
        raise ValueError("Unknown surface switch: " + str(kind))
    if zeta >= min(radii):
        raise ValueError("Width must be smaller than every sphere radius")
    ii, jj = np.tril_indices(len(radii), -1)
    if np.any(np.linalg.norm(x[ii] - x[jj], axis=1) < 1e-10):
        raise ValueError("Coincident atom centres")
    return x, radii


def evaluate(
    radii_A, coords_bohr, tension_jets, zeta=0.10, ng=5810, kind="gaussian", order=2
):
    """Evaluate in Eh/Bohr units. Supply cal/mol/A^2 tensions and A-based derivatives.

    Pass constant tensions as scalars or geometry-dependent tensions as Jets.
    """
    x = np.asarray(coords_bohr, dtype=float) * B
    aa = areas(radii_A, x, zeta, ng, kind, order)
    ss = list(tension_jets)
    if len(ss) != len(aa):
        raise ValueError("Expected one tension per sphere")
    dim = x.size
    ss = [
        s
        if isinstance(s, Jet)
        else Jet(s, np.zeros(dim), np.zeros((dim, dim)) if order == 2 else None)
        for s in ss
    ]
    if any(not np.isfinite(s.v) for s in ss):
        raise ValueError("Nonfinite sphere tension")
    for s in ss:
        if order >= 1 and (np.shape(s.g) != (dim,) or not np.isfinite(s.g).all()):
            raise ValueError(f"Expected finite tension gradient of shape ({dim},)")
        if order == 2 and (np.shape(s.h) != (dim, dim) or not np.isfinite(s.h).all()):
            raise ValueError(f"Expected finite tension Hessian of shape ({dim}, {dim})")
    energy = sum(a.v * s.v for a, s in zip(aa, ss)) / (1000 * KC)
    if order == 0:
        return energy
    gradient = sum(a.g * s.v + s.g * a.v for a, s in zip(aa, ss)) * B / (1000 * KC)
    if order == 1:
        return energy, gradient.reshape(-1, 3)
    hessian = (
        sum(
            a.h * s.v + s.h * a.v + np.outer(a.g, s.g) + np.outer(s.g, a.g)
            for a, s in zip(aa, ss)
        )
        * B
        * B
        / (1000 * KC)
    )
    return energy, gradient.reshape(-1, 3), hessian
