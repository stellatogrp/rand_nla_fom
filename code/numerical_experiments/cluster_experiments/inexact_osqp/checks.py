"""The certificate of a returned point and the theory checks of one run.

``theory_checks`` compares a trace with the results the OSQP section relies
on, against the reference fixed point ``W* = (x*, A x* - y*/rho)``:

* the relaxed one-step decrease (Proposition ``prop:relaxed-inexact-ppm``),
  ``||W_{k+1} - W*||_H^2 <= ||W_k - W*||_H^2 - c_{s,theta} ||zeta_k||_H^2``,
  with ``s = sigma`` for an update accepted by the relative test and the
  achieved ratio ``||e_k||_H / ||e_k - zeta_k||_H`` otherwise
  (``decrease_violation``: the largest excess relative to ``||W_0 - W*||_H^2``;
  ``decrease_eligible`` accepted updates, ``decrease_checked`` of them with
  both distances, ``decrease_outside`` with ``s`` beyond the theorem's range,
  which are not checked; a pass needs every eligible update checked);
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
    dist = trace.dist
    have_dist = bool(dist) and math.isfinite(dist[0])
    limit = H.sigma_limit(theta)
    # The decrease is checked update by update; every accepted update is
    # eligible, and a pass needs all of them checked (summarize): an update
    # without the distance after it, or outside the theorem's range of s
    # (decrease_outside), leaves the check incomplete, never passed.
    decrease, ratio = nan, 0.0
    checked = outside = violations_of_assumptions = 0
    largest = 0.0
    for k in updates:
        how = trace.accepted_by[k]
        if how == "relative":
            s = sigma
        else:
            s = trace.e[k] / trace.p[k] if trace.p[k] > 0.0 else 0.0
        largest = max(largest, s)
        # The outer and work bounds assume every update met the relative test
        # at sigma (relative runs) or lies in the theorem's range (the others):
        # a stalled update that did not invalidates them for the whole run.
        if (relative and s > sigma * (1.0 + 1e-12)) or s >= limit:
            violations_of_assumptions += 1
        if trace.p[k] > 0.0 and s < 1.0:
            ratio = max(
                ratio,
                ((1.0 - s) * trace.p[k] - trace.zeta[k]) / trace.p[k],
                (trace.zeta[k] - (1.0 + s) * trace.p[k]) / trace.p[k],
            )
        if s >= limit:
            outside += 1
            continue
        if not (
            have_dist
            and k + 1 < len(dist)
            and math.isfinite(dist[k])
            and math.isfinite(dist[k + 1])
        ):
            continue
        gap = (
            dist[k + 1] ** 2 - dist[k] ** 2 + H.c_relaxed(s, theta) * trace.zeta[k] ** 2
        )
        decrease = (
            gap / dist[0] ** 2 if checked == 0 else max(decrease, gap / dist[0] ** 2)
        )
        checked += 1
    k_delta = len(updates)
    dist0 = dist[0] if have_dist else nan
    use = sigma if relative else largest
    bound = nan
    if have_dist and violations_of_assumptions == 0 and 0.0 < H.c_relaxed(use, theta):
        bound = math.floor(dist0**2 / (H.c_relaxed(use, theta) * delta**2))
    row = dict(
        initial_distance=dist0,
        decrease_violation=decrease,
        decrease_eligible=len(updates),
        decrease_checked=checked,
        decrease_outside=outside,
        assumption_violations=violations_of_assumptions,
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
        and violations_of_assumptions == 0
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


def certificate(
    qp: LassoQP, x, y, zbar=None, rho: float | None = None, reference=None
) -> dict:
    """The returned point against the QP and the LASSO (off the clock).

    The common certificate, the same test for every method and every
    parameter (``LassoQP.kkt_residuals``, the natural-map KKT residual):
    with the multiplier the method certifies, ``m`` (``nu + rho (Ax - zbar)``
    for inexact OSQP, which lies in the normal cone at ``zbar``, the ``V`` of
    ``eq:osqp-graph-points``; OSQP's ``y``),

    ``dual_residual``
        ``||Px + q + A'm||``;
    ``primal_residual``
        ``||Ax - Pi(Ax + m)||``: zero exactly when ``Ax`` is feasible and
        ``m`` is in the normal cone there.

    A run passes when both are at most ``eps``, whatever ``rho`` and ``tau``
    were.  The paper's terminal quantities are
    kept apart: ``h_residual = ||Px + q + A'nu||`` and ``terminal_primal =
    ||Ax - zbar||`` (inexact OSQP only; with ``nu`` outside the normal cone
    they can be small while the KKT residual is ``rho`` times larger, which
    is why the runs are gated on the common test).  The LASSO columns
    (objective error, natural residual, solution error) need no multiplier.
    """
    reference = reference or {}
    before = qp.products
    Ax = qp.A(x)
    if zbar is not None:
        h = float(np.linalg.norm(qp.P(x) + qp.q + qp.At(y)))
        terminal = float(np.linalg.norm(Ax - zbar))
        multiplier = y + rho * (Ax - zbar)
    else:
        h = terminal = nan
        multiplier = y
    dual, primal = qp.kkt_residuals(x, multiplier)
    qp.products = before
    d = qp.d
    beta = x[:d] - x[d : 2 * d]
    value = qp.lasso_objective(x)
    star = reference.get("value", nan)
    beta_star = reference.get("beta")
    return dict(
        dual_residual=dual,
        primal_residual=primal,
        h_residual=h,
        terminal_primal=terminal,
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
