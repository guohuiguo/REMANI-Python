"""
Python port of remani_planner/traj_utils/include/traj_utils/root_finder.hpp.

Engineering note
----------------
The C++ file implements closed-form cubic/quartic solvers plus a Sturm-sequence
root isolation path.  For the Python system port we keep the public API used by
poly_traj_utils.py, but use NumPy's companion-matrix root solver for robustness
and maintainability.  This is sufficient for the REMANI trajectory utilities,
where these functions are used mainly to check polynomial speed/acceleration
extrema on a bounded interval.

Coefficient convention
----------------------
All public functions use the same convention as the C++ code:
    coeffs[0] * x^n + coeffs[1] * x^(n-1) + ... + coeffs[-1]
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np

HIGHEST_ORDER = 64
DBL_EPSILON = np.finfo(float).eps


def _trim_leading_zeros(coeffs: np.ndarray, eps: float = DBL_EPSILON) -> np.ndarray:
    coeffs = np.asarray(coeffs, dtype=float).reshape(-1)
    if coeffs.size == 0:
        return coeffs
    idx = 0
    while idx < coeffs.size and abs(coeffs[idx]) < eps:
        idx += 1
    if idx == coeffs.size:
        return np.zeros(1, dtype=float)
    return coeffs[idx:]


def poly_conv(l_coef: np.ndarray, r_coef: np.ndarray) -> np.ndarray:
    """Convolution/product of two polynomials in descending-power convention."""
    return np.convolve(np.asarray(l_coef, dtype=float), np.asarray(r_coef, dtype=float))


def poly_sqr(coef: np.ndarray) -> np.ndarray:
    """Self-convolution of a polynomial."""
    coef = np.asarray(coef, dtype=float).reshape(-1)
    return np.convolve(coef, coef)


def poly_val(coeffs: np.ndarray, x: float, numerical_stability: bool = True) -> float:
    """Evaluate polynomial with descending-power coefficients.

    The C++ version avoids Horner near roots for numerical reasons.  We keep the
    same option: stable mode uses explicit powers; fast mode uses Horner.
    """
    coeffs = np.asarray(coeffs, dtype=float).reshape(-1)
    order = coeffs.size - 1
    if order < 0:
        return 0.0
    if abs(x) < DBL_EPSILON:
        return float(coeffs[-1])
    if x == 1.0:
        return float(coeffs.sum())
    if numerical_stability:
        # Explicit powers in ascending order to match the C++ root_finder.hpp path.
        ret = 0.0
        xn = 1.0
        for i in range(order, -1, -1):
            ret += float(coeffs[i]) * xn
            xn *= x
        return float(ret)
    return float(np.polyval(coeffs, x))


def solve_polynomial(
    coeffs: np.ndarray,
    lbound: float,
    ubound: float,
    tol: float,
    isolation: bool = True,
) -> set[float]:
    """Return real roots inside the open interval (lbound, ubound).

    The parameter ``isolation`` is accepted for API compatibility with the C++
    function; this Python port uses NumPy roots for both modes.
    """
    coeffs = _trim_leading_zeros(np.asarray(coeffs, dtype=float).reshape(-1))
    if coeffs.size <= 1:
        return set()

    # Remove trailing zeros: x=0 is a root with multiplicity.  Preserve it if
    # inside the interval, then solve the reduced polynomial.
    roots: set[float] = set()
    while coeffs.size > 1 and abs(coeffs[-1]) < tol:
        if lbound < 0.0 < ubound:
            roots.add(0.0)
        coeffs = coeffs[:-1]

    if coeffs.size <= 1:
        return roots

    vals = np.roots(coeffs)
    for z in vals:
        if abs(float(np.imag(z))) <= max(tol, 1e-9):
            r = float(np.real(z))
            if lbound < r < ubound:
                # Coalesce nearly identical roots.
                if not any(abs(r - old) <= max(tol, 1e-8) for old in roots):
                    roots.add(r)
    return roots


def count_roots(coeffs: np.ndarray, l: float, r: float) -> int:
    """Count distinct real roots in (l, r)."""
    tol = 1e-9
    return len(solve_polynomial(coeffs, l, r, tol, isolation=False))


# C++-style aliases -----------------------------------------------------------
polyConv = poly_conv
polySqr = poly_sqr
polyVal = poly_val
solvePolynomial = solve_polynomial
countRoots = count_roots
