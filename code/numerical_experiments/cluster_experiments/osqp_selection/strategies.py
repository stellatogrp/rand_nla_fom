"""How the parameters of inexact OSQP are chosen: a priori, separately, jointly.

The parameters are ``(rho, tau)``, the inexactness ``sigma``, the stride
``s``, and the relaxation ``theta`` (``Parameters``).  Everything is derived
from two bounds of ``tex/General_inexactness.tex``, with the constants of
the relaxed inexact method (``inexact_osqp.heuristics``):

    K(rho, tau, sigma, theta) = d_H^2(rho, tau) / (c_{sigma,theta} delta^2),
    delta = min(eps / sqrt(tau), sqrt(rho) eps),

the outer bound, and per outer iteration

    N = s + log D_{sigma,theta} / log(1/alpha)          inner iterations,
    c_in w + c_test (1 + w / s),  w = N + 1 / log(1/alpha)       seconds,

with ``(alpha, C_0)`` of the inner solver at ``(rho, tau)``, ``c_in`` the
cost of an inner iteration, and ``c_test`` that of a check.  Their products
are

``work``
    ``W = K N``, the leading term of the total inner work
    (``eq:osqp-parameter-work-objective``), in inner iterations;
``cost``
    ``T = K (c_in w + c_test (1 + w / s))``, the leading term of the total
    cost of Lemma ``lem:check-frequency-s-star`` with ``K_up = K``, in
    seconds.

The paper states three rules, one per block of parameters:

``rho_tau``
    ``(rho, tau)`` minimizes ``W`` at fixed ``(sigma, s)``
    (``heuristics.search``, a grid in ``(log rho, log tau)`` refined by
    Nelder-Mead);
``sigma_only``
    ``sigma*`` minimizes ``W`` over ``sigma`` at fixed ``(rho, tau, s)``
    (``heuristics.sigma_star``);
``stride_only``
    ``s*`` minimizes the cost per outer iteration at fixed
    ``(rho, tau, sigma)`` (``heuristics.stride_best``: Lemma
    ``lem:check-frequency-s-star``, the better neighboring integer).

and the strategies combine them:

``separate``
    The three rules one after another, once: ``(rho, tau)`` at the a priori
    ``(sigma, s)``, then ``sigma*`` at that pair and the a priori ``s``, then
    ``s*`` at that pair and ``sigma*``.
``alternating``
    The rules repeated until nothing changes (``inexact_osqp.run.joint``,
    the ``all_*`` rows of the earlier campaign ``inexact_osqp_v2``).
``joint``
    One optimization: ``(rho, tau, sigma, s)`` minimize the single objective
    ``T`` together.  With ``free_theta`` the relaxation is a fifth variable.

``joint`` minimizes over a grid in ``(log rho, log tau, log sigma)`` (and
``theta``), with the integer stride minimized exactly at every point, and
refines the best point by Nelder-Mead.  ``T`` is convex in ``s``, so the
better of ``floor(s*)`` and ``ceil(s*)`` is its integer minimizer.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import minimize

from inexact_osqp import heuristics as H
from inexact_osqp import run as runner
from inexact_osqp import solvers
from inexact_osqp.qp import LassoQP

# The grid of the joint search: points per decade of rho and of tau, points
# of sigma (logarithmic, from SIGMA_FLOOR to its limit), and the values of a
# free theta.
JOINT_PER_DECADE = 4
SIGMA_POINTS = 48
SIGMA_FLOOR = 1e-6
THETA_GRID = tuple(round(0.1 * k, 1) for k in range(1, 20))
nan = float("nan")


@dataclass(frozen=True)
class Parameters:
    """One choice of every parameter of the method."""

    rho: float
    tau: float
    sigma: float
    stride: int
    theta: float


@dataclass(frozen=True)
class Costs:
    """Seconds of one inner iteration and of one check, timed on the instance."""

    c_in: float
    c_test: float


def predicted(
    qp: LassoQP,
    solver: str,
    p: Parameters,
    eps: float,
    distance: H.Distance,
    costs: Costs | None = None,
) -> dict:
    """The bounds at ``p``: ``outer`` (``K``), ``work`` (``W``), ``cost`` (``T``).

    Infinite where the constants give no contraction or ``sigma`` is outside
    ``(0, min(1, (2 - theta)/theta))``; ``cost`` is ``nan`` without ``costs``.
    """
    alpha, c0 = solvers.constants(qp, solver, p.rho, p.tau)
    admissible = 0.0 < p.theta < 2.0 and 0.0 < p.sigma < H.sigma_limit(p.theta)
    if not (0.0 < alpha < 1.0) or not admissible:
        return dict(outer=math.inf, work=math.inf, cost=math.inf)
    delta = H.delta_for(p.rho, p.tau, eps, eps)
    outer = H.outer_bound(distance.squared(p.rho, p.tau), p.sigma, p.theta, delta)
    work = outer * H.per_outer(p.sigma, p.theta, p.stride, alpha, c0)
    cost = (
        outer
        * H.stride_cost(p.stride, costs.c_in, costs.c_test, p.sigma, p.theta, alpha, c0)
        if costs is not None
        else nan
    )
    return dict(outer=outer, work=work, cost=cost)


def rho_tau(
    qp: LassoQP, solver: str, base: Parameters, eps: float, distance: H.Distance
) -> tuple[Parameters, np.ndarray, np.ndarray]:
    """``(rho, tau)`` by the paper's rule at the ``sigma`` and stride of ``base``.

    Also the search grid ``(axis, W)`` of ``heuristics.search``, for figures.
    """
    choice, axis, _, values = H.search(
        qp, solver, base.sigma, base.theta, base.stride, eps, distance
    )
    return replace(base, rho=choice.rho, tau=choice.tau), axis, values


def sigma_only(qp: LassoQP, solver: str, base: Parameters) -> Parameters:
    """``sigma*`` at the pair and stride of ``base``."""
    alpha, c0 = solvers.constants(qp, solver, base.rho, base.tau)
    return replace(base, sigma=H.sigma_star(alpha, c0, base.theta, base.stride))


def stride_only(qp: LassoQP, solver: str, base: Parameters, costs: Costs) -> Parameters:
    """``s*`` at the pair and ``sigma`` of ``base``."""
    alpha, c0 = solvers.constants(qp, solver, base.rho, base.tau)
    stride = H.stride_best(costs.c_in, costs.c_test, base.sigma, base.theta, alpha, c0)
    return replace(base, stride=stride)


def separate(
    qp: LassoQP,
    solver: str,
    base: Parameters,
    eps: float,
    distance: H.Distance,
    costs: Costs,
) -> Parameters:
    """The three rules one after another, each at the values chosen so far."""
    chosen, _, _ = rho_tau(qp, solver, base, eps, distance)
    chosen = sigma_only(qp, solver, chosen)
    return stride_only(qp, solver, chosen, costs)


def alternating(
    qp: LassoQP,
    solver: str,
    base: Parameters,
    eps: float,
    distance: H.Distance,
    costs: Costs,
) -> tuple[Parameters, int]:
    """The rules repeated to a fixed point (``inexact_osqp.run.joint``); rounds.

    The earlier campaign's ``all_*`` rows, called unchanged: it starts from
    the ``sigma`` of ``base`` and the stride 1.
    """
    arguments = argparse.Namespace(grid_sigma=base.sigma, theta=base.theta, eps=eps)
    rho, tau, sigma, stride, rounds = runner.joint(
        qp, solver, arguments, distance, costs.c_in, costs.c_test
    )
    return Parameters(rho, tau, sigma, int(stride), base.theta), rounds


def _with_stride(
    qp: LassoQP,
    solver: str,
    rho: float,
    tau: float,
    sigma: float,
    theta: float,
    costs: Costs,
) -> Parameters:
    """``(rho, tau, sigma, theta)`` with the stride that minimizes ``T`` there."""
    alpha, c0 = solvers.constants(qp, solver, rho, tau)
    stride = 1
    admissible = 0.0 < theta < 2.0 and 0.0 < sigma < H.sigma_limit(theta)
    if 0.0 < alpha < 1.0 and admissible:
        stride = H.stride_best(costs.c_in, costs.c_test, sigma, theta, alpha, c0)
    return Parameters(rho, tau, sigma, stride, theta)


def joint(
    qp: LassoQP,
    solver: str,
    base: Parameters,
    eps: float,
    distance: H.Distance,
    costs: Costs,
    free_theta: bool = False,
) -> Parameters:
    """Minimize the cost ``T`` over ``(rho, tau, sigma, s)`` at once.

    ``theta`` is that of ``base``, or with ``free_theta`` a fifth variable in
    ``(0, 2)``.  Nothing else of ``base`` is used.
    """
    low, high = H.LOG_BOX
    axis = np.linspace(low, high, int(round((high - low) * JOINT_PER_DECADE)) + 1)
    size = len(axis)
    # Per pair: K c_{sigma,theta} = d_H^2 / delta^2, log(1/alpha), log C_0.
    scale = np.full((size, size), math.inf)
    inverse = np.ones((size, size))
    log_c0 = np.zeros((size, size))
    for i, log_rho in enumerate(axis):
        for j, log_tau in enumerate(axis):
            rho, tau = 10.0**log_rho, 10.0**log_tau
            alpha, c0 = solvers.constants(qp, solver, rho, tau)
            if not (0.0 < alpha < 1.0):
                continue
            delta = H.delta_for(rho, tau, eps, eps)
            scale[i, j] = distance.squared(rho, tau) / delta**2
            inverse[i, j] = math.log(1.0 / alpha)
            log_c0[i, j] = math.log(c0)
    best_value, best_point = math.inf, None
    for theta in THETA_GRID if free_theta else (base.theta,):
        limit = H.sigma_limit(theta)
        sigmas = np.exp(
            np.linspace(
                math.log(SIGMA_FLOOR), math.log(limit * (1.0 - 1e-9)), SIGMA_POINTS
            )
        )
        c = theta * (2.0 / (1.0 + sigmas) - theta)
        log_d = (
            2.0 * np.log1p(sigmas)
            + 2.0 * np.log((sigmas + theta) / (1.0 - sigmas))
            - 2.0 * np.log(sigmas)
        )
        # (1 + log D) / log(1/alpha): the stride-free part of w.
        rest = (1.0 + log_c0[:, :, None] + log_d[None, None, :]) / inverse[:, :, None]
        star = np.sqrt(costs.c_test * rest / costs.c_in)

        def per_outer(stride, rest=rest):
            return costs.c_in * (stride + rest) + costs.c_test * (2.0 + rest / stride)

        per = np.minimum(
            per_outer(np.maximum(1.0, np.floor(star))),
            per_outer(np.maximum(1.0, np.ceil(star))),
        )
        with np.errstate(invalid="ignore"):
            total = scale[:, :, None] / c[None, None, :] * per
        total = np.where(np.isfinite(total), total, math.inf)
        i, j, k = np.unravel_index(np.argmin(total), total.shape)
        if total[i, j, k] < best_value:
            best_value = float(total[i, j, k])
            best_point = (axis[i], axis[j], math.log(sigmas[k]), theta)
    if best_point is None:
        raise ValueError("the cost bound is infinite on the whole search grid")

    def at(point) -> Parameters:
        log_rho, log_tau = np.clip(point[:2], low, high)
        theta = float(point[3]) if free_theta else base.theta
        return _with_stride(
            qp, solver, 10.0**log_rho, 10.0**log_tau, math.exp(point[2]), theta, costs
        )

    def objective(point) -> float:
        value = predicted(qp, solver, at(point), eps, distance, costs)["cost"]
        return math.log(value) if 0.0 < value < math.inf else 1e300

    start = np.array(best_point if free_theta else best_point[:3])
    refined = minimize(
        objective,
        x0=start,
        method="Nelder-Mead",
        options=dict(xatol=1e-5, fatol=1e-12, maxiter=4000),
    )
    candidates = [at(start), at(refined.x)]
    return min(
        candidates,
        key=lambda p: predicted(qp, solver, p, eps, distance, costs)["cost"],
    )
