"""Inexact OSQP: the reordered relaxed Douglas-Rachford method of the paper.

``tex/General_inexactness.tex``, subsection "OSQP with an inexact quadratic
solve" (``sec:osqp``).  The state is ``W = (w_x, w_z)``, the norm is
``||(a, c)||_H^2 = tau ||a||^2 + rho ||c||^2``, and for an approximate KKT
pair ``(x, nu)`` of the quadratic subproblem

    h = P x + q + A'nu,          zbar = Pi_Z(A x + nu/rho),
    zeta = (h/tau, A x - zbar),  e = (x + h/tau - w_x, A x - nu/rho - w_z),
    e - zeta = (x - w_x, zbar - nu/rho - w_z).

A check stops the method if ``||zeta||_H <= delta`` (terminal test), accepts
the pair if ``||e||_H <= sigma ||e - zeta||_H`` (relative test), and otherwise
runs ``stride`` more inner iterations.  An accepted pair updates

    w_x <- w_x - theta h / tau,   w_z <- w_z - theta (A x - zbar),

and the next subproblem starts from it (the graph warm start).  A check
computes ``A x`` and ``A'nu`` (two products); the Schur solvers reconstruct
``nu = rho (A x - w_z)`` from the same ``A x``.

``exact_tolerance`` replaces the relative test by ``||e||_H <= tolerance *
||c_hat||`` (``c_hat`` the rescaled right-hand side), the near-exact
baseline: OSQP's own iteration, reordered, with the linear system solved to
rounding.  An inner solver that cannot make progress (its Krylov space holds
the solution) has its pair accepted as ``stalled``.

With ``gate_eps`` the terminal test alone does not stop the method: the
common KKT test of every method must also pass (``solve``), and the deadline
is checked before any acceptance.

The clock counts the algorithm (inner solver setup, checks, the KKT test,
inner iterations, updates) and must stay within ``time_limit``.  The
diagnostics (``Diagnostics``: the distance to the reference fixed point and
``||R(W_k)||_H`` by a certified exact solve) run with the clock paused and
their products uncounted; ``run.run_one`` uses them only in an untimed
replay.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse.linalg as spla

from . import solvers
from .qp import LassoQP

Array = np.ndarray
nan = float("nan")
EXACT_RTOL = 1e-13
# A diagnostic exact solve is accepted when its recomputed residual is within
# this fraction of the right-hand side (CG's own status is not trusted).
EXACT_ACCEPT = 1e-12
EXACT_ITERATIONS = 5_000
EXACT_RETRY_ITERATIONS = 50_000
# The smallest terminal tolerance a KKT-gated run may tighten to.
MIN_DELTA = 1e-300


@dataclass
class Trace:
    """One run: per outer iteration lists (index ``k``) and totals."""

    converged: bool = False
    stopped_by: str = ""
    seconds: float = 0.0
    setup_seconds: float = 0.0
    setup_products: int = 0
    inner_steps: int = 0
    products: int = 0
    restarts: int = 0
    tightenings: int = 0  # terminal tests overruled by the common KKT test
    kkt_tests: int = 0  # evaluations of the common KKT test (one product each)
    delta_final: float = nan  # the terminal tolerance in force at the end
    zeta: list = field(default_factory=list)  # ||zeta_k||_H at the last check
    e: list = field(default_factory=list)  # ||e_k||_H at the last check
    p: list = field(default_factory=list)  # ||e_k - zeta_k||_H
    e0: list = field(default_factory=list)  # ||e||_H at the first check (warm start)
    steps: list = field(default_factory=list)  # inner iterations N_k
    checks: list = field(default_factory=list)
    accepted_by: list = field(default_factory=list)
    elapsed: list = field(default_factory=list)
    dist: list = field(default_factory=list)  # ||W_k - W*||_H
    residual: list = field(default_factory=list)  # ||R(W_k)||_H
    dual_residual: list = field(default_factory=list)  # ||h_k||
    primal_residual: list = field(default_factory=list)  # ||A x_k - zbar_k||
    x: Array | None = None
    nu: Array | None = None
    zbar: Array | None = None
    h: Array | None = None
    w_x: Array | None = None
    w_z: Array | None = None


@dataclass
class Check:
    """The quantities of one check at ``(x, nu)`` (module docstring)."""

    nu: Array
    h: Array
    zbar: Array
    primal: Array
    r_x: Array
    r_z: Array
    zeta: float
    e: float
    p: float


def check(qp: LassoQP, x, nu, w_x, w_z, rho: float, tau: float) -> Check:
    """One check: two products (``A x`` and ``A'nu``); ``nu = None`` is rebuilt."""
    Ax = qp.A(x)
    if nu is None:
        nu = rho * (Ax - w_z)
    h = qp.P(x) + qp.q + qp.At(nu)
    zbar = qp.project(Ax + nu / rho)
    primal = Ax - zbar
    r_x = h + tau * (x - w_x)
    r_z = Ax - nu / rho - w_z
    dx = x - w_x
    dz = zbar - nu / rho - w_z
    return Check(
        nu=nu,
        h=h,
        zbar=zbar,
        primal=primal,
        r_x=r_x,
        r_z=r_z,
        zeta=math.sqrt((h @ h) / tau + rho * (primal @ primal)),
        e=math.sqrt((r_x @ r_x) / tau + rho * (r_z @ r_z)),
        p=math.sqrt(tau * (dx @ dx) + rho * (dz @ dz)),
    )


def kkt_test(qp: LassoQP, c: Check, rho: float) -> tuple[float, float]:
    """The common KKT test (``LassoQP.kkt_residuals``) at a checked pair.

    With the multiplier ``m = nu + rho (Ax - zbar)``, which lies in the normal
    cone at ``zbar``: ``(||Px + q + A'm||, ||Ax - Pi(Ax + m)||)``.  It reuses
    the check's ``h = Px + q + A'nu``, ``Ax - zbar``, and ``zbar``, so it
    costs one product with ``A'`` (counted), and equals
    ``qp.kkt_residuals(x, m)`` (tested).
    """
    multiplier = c.nu + rho * c.primal
    Ax = c.primal + c.zbar
    dual = c.h + rho * qp.At(c.primal)
    natural = Ax - qp.project(Ax + multiplier)
    return float(np.linalg.norm(dual)), float(np.linalg.norm(natural))


class Diagnostics:
    """Off-the-clock quantities: ``||W - W*||_H`` and ``||R(W)||_H``."""

    def __init__(self, qp: LassoQP, rho: float, tau: float, x_star, y_star, exact):
        self.qp, self.rho, self.tau = qp, rho, tau
        self.exact = exact
        if x_star is not None:
            before = qp.products
            self.w_star = (x_star, qp.A(x_star) - y_star / rho)
            qp.products = before
        else:
            self.w_star = None
        self.x_last = None
        self.failures = 0

    def distance(self, w_x: Array, w_z: Array) -> float:
        if self.w_star is None:
            return nan
        dx = w_x - self.w_star[0]
        dz = w_z - self.w_star[1]
        return math.sqrt(self.tau * (dx @ dx) + self.rho * (dz @ dz))

    def residual(self, w_x: Array, w_z: Array) -> float:
        """``||R(W)||_H = ||zeta||_H`` at the exact solution of the subproblem.

        The subproblem is solved by conjugate gradients on the Schur
        complement to ``EXACT_RTOL``, and the solution is accepted only if its
        own residual, recomputed, is within ``EXACT_ACCEPT`` relative to the
        right-hand side (CG's status is not trusted alone).  Otherwise one
        retry from that point with ``EXACT_RETRY_ITERATIONS``; if it also
        fails, the value is ``nan`` and ``failures`` counts it, so that the
        checks built on it are reported unavailable instead of computed from
        an inexact solve.
        """
        if not self.exact:
            return nan
        qp, rho, tau = self.qp, self.rho, self.tau
        before = qp.products

        def apply(v):
            return qp.P(v) + tau * v + rho * qp.At(qp.A(v))

        operator = spla.LinearOperator((qp.n, qp.n), matvec=apply, dtype=float)
        rhs = tau * w_x - qp.q + rho * qp.At(w_z)
        scale = max(float(np.linalg.norm(rhs)), np.finfo(float).tiny)
        x = self.x_last if self.x_last is not None else np.zeros(qp.n)
        accurate = False
        for iterations in (EXACT_ITERATIONS, EXACT_RETRY_ITERATIONS):
            x, _ = spla.cg(
                operator, rhs, x0=x, rtol=EXACT_RTOL, atol=0.0, maxiter=iterations
            )
            if np.linalg.norm(apply(x) - rhs) <= EXACT_ACCEPT * scale:
                accurate = True
                break
        if not accurate:
            qp.products = before
            self.failures += 1
            self.x_last = None
            return nan
        self.x_last = x
        Ax = qp.A(x)
        nu = rho * (Ax - w_z)
        h = qp.P(x) + qp.q + qp.At(nu)
        primal = Ax - qp.project(Ax + nu / rho)
        qp.products = before
        return math.sqrt((h @ h) / tau + rho * (primal @ primal))


def solve(
    qp: LassoQP,
    solver: str,
    rho: float,
    tau: float,
    theta: float,
    sigma: float,
    stride: int,
    delta: float,
    *,
    exact_tolerance: float | None = None,
    max_outer: int = 50_000,
    max_inner: int = 1_000_000,
    max_inner_per_outer: int = 100_000,
    time_limit: float = 600.0,
    rank: int = 128,
    seed: int = 0,
    diagnostics: Diagnostics | None = None,
    gate_eps: float | None = None,
    restart: int = solvers.RESTART,
    kkt_every: int = 1,
    start: tuple[Array, Array, Array, Array] | None = None,
) -> Trace:
    """Run inexact OSQP from ``W_0 = 0`` (see the module docstring).

    ``start = (w_x, w_z, x, nu)`` replaces the zero state and the zero first
    inner iterate (copied, never modified); without it nothing changes.

    With ``gate_eps``, the common KKT test of every method (``kkt_test``,
    both residuals ``<= gate_eps``) decides convergence, evaluated at a
    cadence that does not depend on ``rho``, ``tau``, or ``delta``: at every
    ``kkt_every``-th accepted pair (``run_osqp`` tests OSQP every
    ``kkt_every`` iterations) and at every pass of the paper's terminal
    test.  The run
    stops at its first pass (``accepted_by`` ``kkt``, or ``terminal`` if the
    terminal test passed too).  When the terminal test passes but the KKT
    test does not, ``delta`` drops to ``min(delta / max(10, 2 * miss),
    zeta / 2)`` and the run goes on (``tightenings``, ``delta_final``).
    """
    trace = Trace()
    trace.delta_final = delta
    start_products = qp.products
    clock = time.perf_counter()
    inner = solvers.make(solver, qp, rho, tau, rank=rank, seed=seed, restart=restart)
    trace.setup_seconds = time.perf_counter() - clock
    trace.setup_products = inner.setup_products
    paused = 0.0
    n, mc = qp.n, qp.mc
    w_x, w_z = np.zeros(n), np.zeros(mc)
    x, nu = np.zeros(n), np.zeros(mc)
    if start is not None:
        w_x, w_z, x, nu = (np.array(v, dtype=float) for v in start)
        if (w_x.shape, w_z.shape, x.shape, nu.shape) != ((n,), (mc,), (n,), (mc,)):
            raise ValueError("start must be (w_x, w_z, x, nu) of sizes n, mc, n, mc")
    updates_done = 0
    if min(kkt_every, stride, max_outer, max_inner, max_inner_per_outer) < 1:
        raise ValueError("kkt_every, stride, and the budgets must be positive")
    if not time_limit > 0.0:
        raise ValueError("the time limit must be positive")

    def pause_for(function, *args):
        nonlocal paused
        began = time.perf_counter()
        value = function(*args)
        paused += time.perf_counter() - began
        return value

    def now() -> float:
        return time.perf_counter() - clock - paused

    for _ in range(max_outer):
        if diagnostics is not None:
            trace.dist.append(pause_for(diagnostics.distance, w_x, w_z))
            trace.residual.append(pause_for(diagnostics.residual, w_x, w_z))
        steps_before = inner.steps
        checks = 0
        begun = False
        reference = None
        while True:
            c = check(qp, x, nu, w_x, w_z, rho, tau)
            nu, h, primal, zbar = c.nu, c.h, c.primal, c.zbar
            zeta, e_norm, p_norm = c.zeta, c.e, c.p
            checks += 1
            if checks == 1:
                trace.e0.append(e_norm)
            accepted_by = stop = ""
            if now() >= time_limit:
                # The deadline comes first: a check that ends after it accepts
                # nothing, not even the terminal test, as run_osqp checks the
                # deadline before the certificate.
                stop = "time_limit"
            else:
                terminal = zeta <= delta
                if exact_tolerance is None:
                    update = "relative" if e_norm <= sigma * p_norm else ""
                else:
                    if reference is None:
                        reference = math.sqrt(
                            tau * float((w_x - qp.q / tau) @ (w_x - qp.q / tau))
                            + rho * float(w_z @ w_z)
                        )
                    exact_enough = e_norm <= exact_tolerance * max(reference, 1.0)
                    update = "exact" if exact_enough else ""
                # The common test's cadence: every kkt_every-th accepted pair
                # (as OSQP is tested every kkt_every iterations), and every
                # pass of the paper's terminal test.
                due = bool(update) and (updates_done + 1) % kkt_every == 0
                if gate_eps is None:
                    accepted_by = "terminal" if terminal else update
                elif not (terminal or due):
                    accepted_by = update
                else:
                    # The common KKT test, at its cadence, independent of rho,
                    # tau, and delta (on the clock, one product).  The run stops
                    # at its first pass.
                    dual_norm, primal_norm = kkt_test(qp, c, rho)
                    trace.kkt_tests += 1
                    miss = max(dual_norm, primal_norm) / gate_eps
                    if now() >= time_limit:
                        # A pass that ends after the deadline is censored.
                        stop = "time_limit"
                    elif math.isfinite(miss) and miss <= 1.0:
                        accepted_by = "terminal" if terminal else "kkt"
                    else:
                        if terminal:
                            # The paper's test passed without the common one:
                            # tighten below this zeta, so that the run goes on
                            # (zeta = 0 implies a zero KKT residual).
                            delta = min(delta / max(10.0, 2.0 * miss), 0.5 * zeta)
                            trace.tightenings += 1
                            if not delta >= MIN_DELTA:
                                stop = "tolerance_not_met"
                        if not stop:
                            accepted_by = update  # an update, or more inner work
            # The inner budgets: what is left of the run's and of this outer
            # iteration's.  An advance never exceeds them (the last stride is
            # cut short), so every run, whatever its stride, does at most the
            # same inner work; a check after the last permitted step may still
            # accept, as it is within the budget.
            left_total = max_inner - (trace.inner_steps + inner.steps - steps_before)
            left_outer = max_inner_per_outer - (inner.steps - steps_before)
            if not (accepted_by or stop):
                if left_total <= 0:
                    stop = "inner_limit"
                elif left_outer <= 0:
                    stop = "inner_per_outer_limit"
            if accepted_by or stop:
                break
            if not begun:
                inner.begin(w_x, w_z, x, nu, c.r_x, c.r_z)
                begun = True
            before = inner.steps
            # One step at a time, the deadline checked before each, so that no
            # stride runs past the time limit (the steps are those of one
            # advance of the whole stride; the checks keep their cadence).
            for _ in range(min(stride, left_total, left_outer)):
                if now() >= time_limit:
                    stop = "time_limit"
                    break
                progress = inner.steps
                inner.advance(1)
                if inner.steps == progress:
                    break  # the Krylov space holds the solution
            if stop:
                break
            if inner.steps == before:
                accepted_by = "stalled"
                break
            x, nu = inner.pair()
        steps = inner.steps - steps_before
        trace.inner_steps += steps
        trace.steps.append(steps)
        trace.checks.append(checks)
        trace.zeta.append(zeta)
        trace.e.append(e_norm)
        trace.p.append(p_norm)
        trace.accepted_by.append(accepted_by or stop)
        trace.dual_residual.append(float(pause_for(np.linalg.norm, h)))
        trace.primal_residual.append(float(pause_for(np.linalg.norm, primal)))
        trace.elapsed.append(now())
        if accepted_by in ("terminal", "kkt"):
            # "kkt": the common test passed at an accepted pair before the
            # paper's terminal test; the run stops there, without an update.
            trace.converged = True
            trace.stopped_by = "converged"
            break
        if stop:
            trace.stopped_by = stop
            break
        w_x = w_x - (theta / tau) * h
        w_z = w_z - theta * primal
        updates_done += 1
        if now() >= time_limit:
            trace.stopped_by = "time_limit"
            break
    else:
        trace.stopped_by = "outer_limit"
    if diagnostics is not None:
        # The distance of the final state too, so that dist[k + 1] exists for
        # every update, also the last one of a run stopped right after it.
        trace.dist.append(pause_for(diagnostics.distance, w_x, w_z))
    trace.seconds = now()
    trace.products = qp.products - start_products
    trace.restarts = inner.restarts
    trace.delta_final = delta
    trace.x, trace.nu, trace.zbar, trace.h = x, nu, zbar, h
    trace.w_x, trace.w_z = w_x, w_z
    return trace
