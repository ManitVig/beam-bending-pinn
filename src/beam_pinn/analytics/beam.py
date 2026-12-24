"""Closed-form Euler-Bernoulli / Timoshenko fields for a clamped cantilever.

Conventions (matching the FEA model):
    x in [0, L] from the clamped end; y measured from the neutral axis,
    y in [-H/2, +H/2]; load P applied in the -y direction at x = L.

Sign conventions for the exact fields:
    u_y < 0 (beam deflects downward)
    u_x > 0 on the top fibre (y > 0): the top is in tension under a downward
    tip load, so it elongates.
    sigma_xx > 0 on the top fibre (tension), max at the clamp (x = 0).
"""

from __future__ import annotations

import numpy as np


def section_props(E: float, nu: float, t: float, H: float):
    I = t * H**3 / 12.0
    A = t * H
    G = E / (2.0 * (1.0 + nu))
    return I, A, G


def tip_deflection_eb(P: float, L: float, E: float, I: float) -> float:
    """Euler-Bernoulli tip deflection magnitude (bending only)."""
    return P * L**3 / (3.0 * E * I)


def tip_deflection_tim(P: float, L: float, E: float, I: float,
                       G: float, A: float, kappa: float = 5.0 / 6.0) -> float:
    """Timoshenko tip deflection magnitude (bending + shear)."""
    return tip_deflection_eb(P, L, E, I) + P * L / (kappa * G * A)


def u_x_exact(x, y, P: float, L: float, E: float, I: float) -> np.ndarray:
    """Axial displacement.  u_x = P y x (2L - x) / (2 E I)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return P * y * x * (2.0 * L - x) / (2.0 * E * I)


def u_y_exact(x, P: float, L: float, E: float, I: float) -> np.ndarray:
    """Transverse displacement (downward, so negative).

    u_y = -P x^2 (3L - x) / (6 E I)   (Euler-Bernoulli; shear term is small
    for L/H = 10 and is added only to the tip value via tip_deflection_tim).
    """
    x = np.asarray(x, dtype=float)
    return -P * x**2 * (3.0 * L - x) / (6.0 * E * I)


def sigma_xx_exact(x, y, P: float, L: float, I: float) -> np.ndarray:
    """Bending stress.  sigma_xx = P (L - x) y / I  (tension on top, y > 0)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return P * (L - x) * y / I


def rel_l2(pred: np.ndarray, truth: np.ndarray) -> float:
    """Relative L2 error: ||pred - truth||_2 / ||truth||_2."""
    pred = np.asarray(pred, dtype=float)
    truth = np.asarray(truth, dtype=float)
    denom = np.linalg.norm(truth)
    if denom == 0.0:
        return float("nan")
    return float(np.linalg.norm(pred - truth) / denom)