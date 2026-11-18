"""The certificate of a returned point and the theory checks of one run.

``theory_checks`` compares a trace with the results the OSQP section relies
on, against the reference fixed point ``W* = (x*, A x* - y*/rho)``:

* the relaxed one-step decrease (Proposition ``prop:relaxed-inexact-ppm``),
  ``||W_{k+1} - W*||_H^2 <= ||W_k - W*||_H^2 - c_{s,theta} ||zeta_k||_H^2``,
  with ``s = sigma`` for an update accepted by the relative test and the
  achieved ratio ``||e_k||_H / ||e_k - zeta_k||_H`` otherwise
  (``decrease_violation``: the largest excess relative to ``||W_0 - W*||_H^2``);
* the update bound of Lemma ``lem:exact-inexact-graph-pair-inequalities``,
  ``(1 - s) ||e - zeta||_H <= ||zeta||_H <= (1 + s) ||e - zeta||_H``
  (``ratio_violation``, relative to ``||e - zeta||_H``);
* the outer bound ``K_delta <= floor(||W_0 - W*||_H^2 / (c_{sigma,theta} delta^2))``
  (``outer_bound``, ``outer_ratio``);
* with ``||R(W_k)||_H`` from the exact solves of the diagnostics and verified
  contraction constants, the per-step bound of Theorem
  ``thm:deterministic-inner-work``,
  ``N_k <= s ceil(log+ beta_k / (s log(1/alpha)))`` with
  ``beta_k = (1+sigma)^2 C_0 ||e^0_k||_H^2 / (sigma^2 max(||R(W_k)||_H^2, delta^2))``
  (``per_step_violations``, ``per_step_max_ratio``), and its total bound with
  ``D_{sigma,theta}`` (``total_bound``, ``total_ratio``).

Violations are at most rounding error when the theory holds.  An exact solve
that the diagnostics could not certify (``Diagnostics.residual`` returns
``nan``) leaves its step unchecked: ``per_step_checked`` counts the steps
that were, ``residual_failures`` the others, and without ``||R(W_0)||`` the
total bound is not evaluated.
"""

from __future__ import annotations

import math

import numpy as np

from . import heuristics as H
from .drs import Trace
from .qp import LassoQP

nan = float("nan")
# How an outer iteration ended with an update of W (the others: "terminal",
# or the name of the budget that stopped the run).
ACCEPTING = ("relative", "exact", "stalled")


def _log_plus(value: float) -> float:
    return max(0.0, math.log(value)) if value > 0.0 else 0.0


def theory_checks(
    trace: Trace,
    sigma: float,
    theta: float,
    stride: int,
    delta: float,
    alpha: float,
    c0: float,
    relative: bool,
) -> dict:
    updates = [k for k, how in enumerate(trace.accepted_by) if how in ACCEPTING]
    accepted = [k for k in updates if k + 1 < len(trace.dist)]
    dist = trace.dist
    have_dist = bool(dist) and not math.isnan(dist[0])
    decrease = ratio = 0.0
    largest = 0.0
    for k in accepted:
        how = trace.accepted_by[k]
        if how == "relative":
            s = sigma
        else:
            s = trace.e[k] / trace.p[k] if trace.p[k] > 0.0 else 0.0
        largest = max(largest, s)
        if trace.p[k] > 0.0:
            ratio = max(
                ratio,
                ((1.0 - s) * trace.p[k] - trace.zeta[k]) / trace.p[k],
                (trace.zeta[k] - (1.0 + s) * trace.p[k]) / trace.p[k],
            )
        if have_dist and s < H.sigma_limit(theta):
            gap = (
                dist[k + 1] ** 2
                - dist[k] ** 2
                + H.c_relaxed(s, theta) * trace.zeta[k] ** 2
            )
            decrease = max(decrease, gap / dist[0] ** 2)
    k_delta = len(updates)
    dist0 = dist[0] if have_dist else nan
    use = sigma if relative else largest
    bound = nan
    if have_dist and 0.0 < H.c_relaxed(use, theta):
        bound = math.floor(dist0**2 / (H.c_relaxed(use, theta) * delta**2))
    row = dict(
        initial_distance=dist0,
        decrease_violation=decrease if have_dist else nan,
        ratio_violation=ratio,
        k_delta=k_delta,
        outer_bound=bound,
        outer_ratio=k_delta / bound if bound and bound > 0 else nan,
        per_step_violations=nan,
        per_step_max_ratio=nan,
        per_step_checked=0,
        residual_failures=sum(1 for r in trace.residual if not math.isfinite(r)),
        beta0=nan,
        total_bound=nan,
        total_ratio=nan,
    )
    residual = trace.residual
    if not (
        relative
        and sigma > 0.0
        and 0.0 < alpha < 1.0
        and residual
        and not math.isnan(residual[0])
    ):
        return row
    inverse = math.log(1.0 / alpha)
    violations, worst, checked = 0, 0.0, 0
    betas = []
    for k, steps in enumerate(trace.steps):
        if k >= len(residual):
            break
        if not math.isfinite(residual[k]):
            # An exact solve the diagnostics could not certify: this step is
            # not checked (never compared against a bound built on nan).
            betas.append(nan)
            continue
        checked += 1
        beta = (
            (1.0 + sigma) ** 2
            * c0
            * trace.e0[k] ** 2
            / (sigma**2 * max(residual[k] ** 2, delta**2))
        )
        betas.append(beta)
        allowed = stride * math.ceil(_log_plus(beta) / (stride * inverse))
        if steps > allowed:
            violations += 1
        if allowed > 0:
            worst = max(worst, steps / allowed)
        elif steps > 0:
            worst = math.inf
    total = (
        stride * math.ceil(_log_plus(betas[0]) / (stride * inverse))
        + k_delta * (stride + H.log_d(sigma, theta, c0) / inverse)
        + math.log(max(residual[0] ** 2, delta**2) / delta**2) / inverse
    )
    row.update(
        per_step_violations=violations,
        per_step_max_ratio=worst,
        per_step_checked=checked,
        beta0=betas[0],
        total_bound=total,
        total_ratio=sum(trace.steps) / total if total > 0 else nan,
    )
    return row


def residuals(qp: LassoQP, x, y) -> tuple[float, float]:
    """``(||Px + q + A'y||, ||Ax - Pi(Ax)||)``: the common certificate alone.

    Two products, counted (it is the stopping check of the OSQP rows, timed
    and counted as an inexact run's checks are).
    """
    Ax = qp.A(x)
    h = qp.P(x) + qp.q + qp.At(y)
    return float(np.linalg.norm(h)), float(np.linalg.norm(Ax - qp.project(Ax)))


def certificate(
    qp: LassoQP, x, y, zbar=None, rho: float | None = None, reference=None
) -> dict:
    """The returned point against the QP and the LASSO (off the clock).

    The common certificate, the same quantities for every method:

    ``h_residual``
        ``||P x + q + A'y||`` with the multiplier ``y`` the method returns
        (``nu`` for inexact OSQP, OSQP's ``y``), in the Euclidean norm;
    ``primal_residual``
        ``||A x - Pi(A x)||``, the Euclidean distance of ``A x`` to the
        constraint set.

    A run passes it when both are at most ``eps``.  Inexact OSQP's terminal
    test bounds ``||A x - zbar||`` with ``zbar = Pi(A x + nu/rho)``, which is
    at least the distance (``terminal_primal``), so its runs pass whenever
    they stop by the terminal test.  ``dual_residual`` uses the multiplier
    ``nu + rho (A x - zbar)``, which lies in the normal cone at ``zbar``
    (``V`` of ``eq:osqp-graph-points``); for OSQP, whose ``y`` already lies
    in the normal cone at its own ``z``, it equals ``h_residual``.  The LASSO
    columns (objective error, natural residual, solution error) need no
    multiplier and compare every method directly.
    """
    reference = reference or {}
    before = qp.products
    Ax = qp.A(x)
    h = qp.P(x) + qp.q + qp.At(y)
    if zbar is not None:
        projected = y + rho * (Ax - zbar)
        dual = float(np.linalg.norm(qp.P(x) + qp.q + qp.At(projected)))
        terminal = float(np.linalg.norm(Ax - zbar))
    else:
        dual = float(np.linalg.norm(h))
        terminal = nan
    qp.products = before
    d = qp.d
    beta = x[:d] - x[d : 2 * d]
    value = qp.lasso_objective(x)
    star = reference.get("value", nan)
    beta_star = reference.get("beta")
    return dict(
        h_residual=float(np.linalg.norm(h)),
        primal_residual=float(np.linalg.norm(Ax - qp.project(Ax))),
        terminal_primal=terminal,
        dual_residual=dual,
        bound_violation=float(np.linalg.norm(np.minimum(x[: 2 * d], 0.0))),
        lasso_residual=qp.lasso_residual(x),
        lasso_objective=value,
        objective_error=abs(value - star) / max(abs(star), 1.0),
        solution_error=(
            float(
                np.linalg.norm(beta - beta_star) / max(np.linalg.norm(beta_star), 1.0)
            )
            if beta_star is not None
            else nan
        ),
        support=int(np.count_nonzero(np.abs(beta) > 1e-8)),
    )
