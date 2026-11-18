"""The parameter heuristics of the OSQP section, and the bounds behind them.

Constants of the relaxed inexact proximal point method (Proposition
``prop:relaxed-inexact-ppm``), with relaxation ``theta`` and
``0 < sigma < min(1, (2 - theta)/theta)``:

    c_{sigma,theta} = theta (2/(1 + sigma) - theta),
    G_{sigma,theta} = (sigma + theta)/(1 - sigma),
    D_{sigma,theta} = (1 + sigma)^2 C_0 G_{sigma,theta}^2 / sigma^2.

**Selecting rho and tau** (paragraph "Selecting rho and tau for total GMRES
work"): the leading term of the total inner work is

    W(rho, tau) = d_H^2(rho, tau) / (c_{sigma,theta} delta^2)
                  * (s + log D_{sigma,theta} / log(1/alpha)),

with ``alpha`` and ``C_0`` of the inner solver at ``(rho, tau)``
(``solvers.constants``), ``delta = min(eps_h/sqrt(tau), sqrt(rho) eps_p)``
so that every pair certifies the same ``||h|| <= eps_h`` and
``||A x - z|| <= eps_p``, and, from ``W_0 = 0``,

    d_H^2 = tau ||x*||^2 + rho ||A x* - y*/rho||^2
          = tau a + rho b - 2 c + e / rho,

``a = ||x*||^2``, ``b = ||z*||^2``, ``c = <z*, y*>``, ``e = ||y*||^2``
(``Distance``; one solution, so an upper bound on the distance to the set).
``search`` minimizes ``W`` over a grid in ``(log rho, log tau)`` and refines
the best point by Nelder-Mead.  The four numbers come either from the
reference solution (``oracle``) or from a low-accuracy run of the method
itself (``pilot``, ``run.pilot_distance``), which is what a user could do.

**sigma*:** for fixed ``(rho, tau, s, theta)`` only ``c_{sigma,theta}`` and
``D_{sigma,theta}`` depend on ``sigma``, so the minimizer of ``W`` over
``sigma`` minimizes ``(s log(1/alpha) + log D_{sigma,theta}) / c_{sigma,theta}``
(the relaxed analog of ``g`` in Proposition
``prop:optimal-sigma-gradient-descent-inside-ppm``, with the deterministic
constant ``chi = s log(1/alpha)``).  It is found
numerically on ``(0, min(1, (2-theta)/theta))``.

**s*:** Lemma ``lem:check-frequency-s-star`` with ``D_{sigma,theta}`` in place
of ``D_sigma`` (Proposition ``prop:relaxed-inexact-ppm`` allows this
replacement), in its ``K_up -> infinity`` form as in the earlier studies
(``theory.b_star_asymptotic``): ``s* = sqrt(c_test (1 + log D) / (c_in log(1/alpha)))``,
then the better of ``floor(s*)`` and ``ceil(s*)`` under the lemma's cost per
outer iteration (``stride_best``), and the unrelaxed integer minimizer of
Remark ``rem:b-star-remark`` (``stride_exact``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from . import solvers
from .qp import LassoQP

# The (log10 rho, log10 tau) box of the search and its grid density.
LOG_BOX = (-4.0, 4.0)
GRID_PER_DECADE = 8


def sigma_limit(theta: float) -> float:
    """``min(1, (2 - theta)/theta)``: ``sigma`` must lie strictly below it."""
    return min(1.0, (2.0 - theta) / theta)


def c_relaxed(sigma: float, theta: float) -> float:
    return theta * (2.0 / (1.0 + sigma) - theta)


def g_relaxed(sigma: float, theta: float) -> float:
    return (sigma + theta) / (1.0 - sigma)


def h_relaxed(sigma: float, theta: float) -> float:
    return 1.0 + theta / (1.0 - sigma)


def log_d(sigma: float, theta: float, c0: float) -> float:
    """``log D_{sigma,theta}``; infinite at ``sigma = 0`` and ``sigma >= 1``."""
    if sigma <= 0.0 or sigma >= 1.0:
        return math.inf
    return (
        math.log(c0)
        + 2.0 * math.log1p(sigma)
        + 2.0 * math.log(g_relaxed(sigma, theta))
        - 2.0 * math.log(sigma)
    )


def delta_for(rho: float, tau: float, eps_h: float, eps_p: float) -> float:
    """``min(eps_h / sqrt(tau), sqrt(rho) eps_p)``."""
    return min(eps_h / math.sqrt(tau), math.sqrt(rho) * eps_p)


@dataclass
class Distance:
    """``||x*||^2``, ``||z*||^2``, ``<z*, y*>``, ``||y*||^2``: ``d_H^2`` from zero."""

    a: float
    b: float
    c: float
    e: float
    source: str = "oracle"

    @classmethod
    def from_pair(cls, qp: LassoQP, x: np.ndarray, y: np.ndarray, source: str):
        """From a primal-dual pair; ``z = A x`` (no product counted: off the clock)."""
        before = qp.products
        z = qp.A(x)
        qp.products = before
        return cls(float(x @ x), float(z @ z), float(z @ y), float(y @ y), source)

    def squared(self, rho: float, tau: float) -> float:
        return max(tau * self.a + rho * self.b - 2.0 * self.c + self.e / rho, 0.0)


def per_outer(
    sigma: float, theta: float, stride: int, alpha: float, c0: float
) -> float:
    """``s + log D_{sigma,theta} / log(1/alpha)``: inner work per outer iteration."""
    return stride + log_d(sigma, theta, c0) / math.log(1.0 / alpha)


def outer_bound(distance2: float, sigma: float, theta: float, delta: float) -> float:
    """``d_H^2 / (c_{sigma,theta} delta^2)``: the outer bound of the relaxed method."""
    return distance2 / (c_relaxed(sigma, theta) * delta**2)


def work(
    qp: LassoQP,
    solver: str,
    rho: float,
    tau: float,
    sigma: float,
    theta: float,
    stride: int,
    eps: float,
    distance: Distance,
) -> float:
    """``W(rho, tau)`` of ``eq:osqp-parameter-work-objective``."""
    alpha, c0 = solvers.constants(qp, solver, rho, tau)
    if not (0.0 < alpha < 1.0):
        return math.inf
    delta = delta_for(rho, tau, eps, eps)
    return outer_bound(distance.squared(rho, tau), sigma, theta, delta) * per_outer(
        sigma, theta, stride, alpha, c0
    )


@dataclass
class Choice:
    rho: float
    tau: float
    work: float
    seconds: float = 0.0


def search(
    qp: LassoQP,
    solver: str,
    sigma: float,
    theta: float,
    stride: int,
    eps: float,
    distance: Distance,
) -> tuple[Choice, np.ndarray, np.ndarray, np.ndarray]:
    """Minimize ``W`` over ``(log rho, log tau)``: grid, then Nelder-Mead.

    Returns the choice and the grid ``(log10 rho, log10 tau, W)`` for figures.
    """
    low, high = LOG_BOX
    points = int(round((high - low) * GRID_PER_DECADE)) + 1
    axis = np.linspace(low, high, points)
    values = np.empty((points, points))
    for i, lr in enumerate(axis):
        for j, lt in enumerate(axis):
            values[i, j] = work(
                qp, solver, 10.0**lr, 10.0**lt, sigma, theta, stride, eps, distance
            )
    i, j = np.unravel_index(np.argmin(values), values.shape)

    def objective(point):
        lr, lt = np.clip(point, low, high)
        value = work(
            qp, solver, 10.0**lr, 10.0**lt, sigma, theta, stride, eps, distance
        )
        return math.log(value) if 0.0 < value < math.inf else 1e300

    refined = minimize(
        objective,
        x0=np.array([axis[i], axis[j]]),
        method="Nelder-Mead",
        options=dict(xatol=1e-4, fatol=1e-10, maxiter=2000),
    )
    lr, lt = np.clip(refined.x, low, high)
    best = work(qp, solver, 10.0**lr, 10.0**lt, sigma, theta, stride, eps, distance)
    if not best <= values[i, j]:
        lr, lt, best = axis[i], axis[j], values[i, j]
    return Choice(10.0**lr, 10.0**lt, best), axis, axis, values


def sigma_star(alpha: float, c0: float, theta: float, stride: int) -> float:
    """The minimizer over ``sigma`` of ``(s log(1/alpha) + log D) / c_{sigma,theta}``.

    Found on a logarithmic grid over ``(0, min(1, (2-theta)/theta))``, then
    refined by bounded Brent between the neighbors of the best grid point.
    """
    limit = sigma_limit(theta)
    chi = stride * math.log(1.0 / alpha)

    def f(log_sigma: float) -> float:
        sigma = math.exp(log_sigma)
        if sigma >= limit:
            return math.inf
        c = c_relaxed(sigma, theta)
        return (chi + log_d(sigma, theta, c0)) / c if c > 0.0 else math.inf

    grid = np.linspace(math.log(1e-8), math.log(limit * (1.0 - 1e-9)), 400)
    values = [f(v) for v in grid]
    k = int(np.argmin(values))
    lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
    found = minimize_scalar(
        f, bounds=(lo, hi), method="bounded", options=dict(xatol=1e-12)
    )
    best = found.x if found.fun <= values[k] else grid[k]
    return float(math.exp(best))


def stride_cost(
    stride: int,
    c_in: float,
    c_test: float,
    sigma: float,
    theta: float,
    alpha: float,
    c0: float,
    relaxed: bool = True,
) -> float:
    """Lemma 4.2's cost per outer iteration, ``c_in W + c_test (1 + W/s)``.

    ``W = s + 1/log(1/alpha) + log D / log(1/alpha)`` (relaxed) or
    ``s/(1 - alpha^s) + log D / log(1/alpha)`` (Remark 4.4).
    """
    inverse = math.log(1.0 / alpha)
    base = stride + 1.0 / inverse if relaxed else stride / (1.0 - alpha**stride)
    w = base + log_d(sigma, theta, c0) / inverse
    return c_in * w + c_test * (1.0 + w / stride)


def stride_star(
    c_in: float, c_test: float, sigma: float, theta: float, alpha: float, c0: float
) -> float:
    """``sqrt(c_test (1 + log D_{sigma,theta}) / (c_in log(1/alpha)))``."""
    return math.sqrt(
        c_test * (1.0 + log_d(sigma, theta, c0)) / (c_in * math.log(1.0 / alpha))
    )


def stride_best(c_in, c_test, sigma, theta, alpha, c0) -> int:
    value = stride_star(c_in, c_test, sigma, theta, alpha, c0)
    candidates = {max(1, math.floor(value)), max(1, math.ceil(value))}
    return min(
        candidates,
        key=lambda s: stride_cost(s, c_in, c_test, sigma, theta, alpha, c0),
    )


def stride_exact(c_in, c_test, sigma, theta, alpha, c0, limit: int = 1000) -> int:
    costs = [
        stride_cost(s, c_in, c_test, sigma, theta, alpha, c0, relaxed=False)
        for s in range(1, limit + 1)
    ]
    return 1 + int(np.argmin(costs))


def sigma_and_stride(alpha, c0, theta, c_in, c_test, rounds: int = 20):
    """``sigma*`` and ``s*`` at fixed ``(rho, tau)``: each at the other's value.

    Starts from ``s = 1`` and alternates ``sigma* | s`` and ``s* | sigma``
    until neither changes (both are cheap, closed-form or one-dimensional).
    """
    stride = 1
    sigma = sigma_star(alpha, c0, theta, stride)
    for _ in range(rounds):
        new_stride = stride_best(c_in, c_test, sigma, theta, alpha, c0)
        new_sigma = sigma_star(alpha, c0, theta, new_stride)
        if new_stride == stride and abs(new_sigma - sigma) <= 1e-12:
            break
        stride, sigma = new_stride, new_sigma
    return sigma, stride
