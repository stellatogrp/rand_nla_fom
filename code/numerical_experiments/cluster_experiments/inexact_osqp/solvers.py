"""Inner solvers of the quadratic subproblem of inexact OSQP, and their constants.

At the reordered DRS state ``W = (w_x, w_z)`` the quadratic subproblem is the
KKT system (``tex/General_inexactness.tex``, ``eq:osqp-kkt-system``)

    [[P + tau I, A'], [A, -I/rho]] (x, nu) = (tau w_x - q, w_z),

whose residual ``r = (r_x, r_z)`` is the DRS error ``e = (r_x/tau, r_z)``
with ``||e||_H^2 = ||r_x||^2/tau + rho ||r_z||^2``.  Every solver here keeps
its own unknowns and returns the pair ``(x, nu)`` at each check:

``gmres_kkt``
    GMRES on the rescaled system ``K_hat (sqrt(tau) x, nu/sqrt(rho)) = c_hat``
    (``eq:osqp-gmres-system``), whose residual norm is ``||e||_H``;
    constants ``C_0 = 1`` and ``alpha = 1 - Lambda^{-2}`` with
    ``Lambda = 1 + ||P||/tau + sqrt(rho/tau) ||A||`` (``eq:osqp-gmres-contraction``).
``gmres_schur``
    GMRES on the Schur complement ``Q x = c_k``, ``Q = P + tau I + rho A'A``
    (``eq:osqp-schur-system``), then ``nu = rho (A x - w_z)``;
    ``C_0 = 4 (1 + rho ||A||^2/tau)``, ``alpha = ((sqrt k - 1)/(sqrt k + 1))^2``,
    ``k = kappa(Q)``.
``cg_schur``
    Conjugate gradients on ``Q x = c_k``.  The energy-norm bound
    ``||x_j - x*||_Q <= 2 alpha^{j/2} ||x_0 - x*||_Q`` gives
    ``||Q x_j - c|| <= 2 sqrt(k) alpha^{j/2} ||Q x_0 - c||``, so the constants of
    ``gmres_schur`` with ``C_0`` multiplied by ``k`` (the same argument as the
    ``cg`` constants of the earlier studies, ``(alpha, 4 kappa)``).
``nystrom_schur``
    Preconditioned conjugate gradients on ``Q x = c_k`` with the randomized
    Nystrom preconditioner of Frangella, Tropp, and Udell (2023) built from a
    rank-``r`` sketch of ``P + rho A'A`` (setup charged to the run).  No
    contraction constants are claimed (``contraction = none``), as for
    Nystrom-PCG in the earlier studies, so ``sigma*``, ``s*``, and the
    ``(rho, tau)`` heuristic are not defined for it.

GMRES restarts at Krylov dimension 200, as in the earlier studies; a restart
is counted in ``restarts`` (the Schur bound is for unrestarted GMRES).  The
first check of an outer iteration tests the previously accepted pair as it is
(the graph warm start of the paper); the Schur solvers then start from its
``x``.  Every product with ``A`` or ``A'`` is counted by the problem
(``LassoQP.products``); ``steps`` counts inner iterations.
"""

from __future__ import annotations

import math

import numpy as np
import scipy.linalg

from .qp import LassoQP

Array = np.ndarray
RESTART = 200
SOLVERS = ("gmres_kkt", "gmres_schur", "cg_schur", "nystrom_schur")
# Solvers with verified deterministic contraction constants.
WITH_CONSTANTS = ("gmres_kkt", "gmres_schur", "cg_schur")


# The GMRES of the earlier studies (``studies/inner.py``, ``Gmres``), copied
# unchanged so that this package does not depend on which version of
# ``studies`` a cluster copy holds.
class Gmres:
    """GMRES on ``(H + cI) x = rhs``, one Arnoldi step at a time.

    ``apply`` maps ``v`` to ``(H + cI) v``.  ``start`` begins a cycle at ``x0``
    given its residual ``rhs - (H + cI) x0``, which the caller already has, so
    ``solution`` costs one triangular solve and one product with the basis.
    """

    def __init__(self, apply, n: int, restart: int = RESTART):
        self.apply = apply
        self.n = n
        self.restart = restart
        self.V = np.empty((min(restart + 1, 16), n))
        self.R = np.zeros((restart + 1, restart))
        self.cs = np.empty(restart)
        self.sn = np.empty(restart)
        self.g = np.zeros(restart + 1)
        self.products = 0
        self.j = 0
        self.exhausted = True
        self.x0 = np.zeros(n)

    def start(self, x0: Array, rhs: Array | None, residual: Array) -> None:
        self.x0 = x0
        self.j = 0
        beta = float(np.linalg.norm(residual))
        self.g[:] = 0.0
        self.g[0] = beta
        # A zero residual leaves nothing to do: the cycle is already exhausted.
        self.exhausted = beta == 0.0
        if not self.exhausted:
            self.V[0] = residual / beta

    @property
    def full(self) -> bool:
        """No further step is possible in this cycle (restart or breakdown)."""
        return self.exhausted or self.j == self.restart

    def step(self, hx: Array | None = None) -> None:
        """One Arnoldi step: one product with ``H + cI`` and the orthogonalization."""
        j = self.j
        V = self.V[: j + 1]
        u = self.apply(V[j])
        self.products += 1
        h = V @ u
        u -= h @ V
        correction = V @ u
        u -= correction @ V
        h += correction
        norm = float(np.linalg.norm(u))
        column = np.append(h, norm)
        for i in range(j):
            first = self.cs[i] * column[i] + self.sn[i] * column[i + 1]
            column[i + 1] = -self.sn[i] * column[i] + self.cs[i] * column[i + 1]
            column[i] = first
        radius = float(np.hypot(column[j], column[j + 1]))
        self.cs[j] = column[j] / radius
        self.sn[j] = column[j + 1] / radius
        column[j] = radius
        self.R[: j + 1, j] = column[: j + 1]
        self.g[j + 1] = -self.sn[j] * self.g[j]
        self.g[j] = self.cs[j] * self.g[j]
        self.j = j + 1
        # Happy breakdown: the Krylov space is invariant and holds the solution.
        if norm <= 1e-14 * radius:
            self.exhausted = True
        else:
            self._reserve(j + 2)
            self.V[j + 1] = u / norm

    def _reserve(self, rows: int) -> None:
        """Room for ``rows`` basis vectors, keeping the ``j`` already built."""
        if rows <= len(self.V):
            return
        size = min(self.restart + 1, max(rows, 2 * len(self.V)))
        grown = np.empty((size, self.n))
        grown[: self.j] = self.V[: self.j]
        self.V = grown

    def solution(self) -> Array:
        """The iterate minimizing the residual over ``x0`` plus the Krylov space."""
        if self.j == 0:
            return self.x0
        y = scipy.linalg.solve_triangular(self.R[: self.j, : self.j], self.g[: self.j])
        return self.x0 + y @ self.V[: self.j]


def bound_holds(solver: str, restarts: int) -> bool:
    """Whether ``constants`` bound a run of ``solver`` with ``restarts`` restarts.

    The KKT-system bound holds step by step, so for restarted GMRES too (the
    paper: "full GMRES or restarted GMRES with any positive restart length");
    the Schur-complement bound of ``gmres_schur`` is the Chebyshev bound of
    *unrestarted* GMRES, and a restart voids it (applied cycle by cycle it
    gains a factor per cycle).  CG does not restart.  A run of
    ``gmres_schur`` that restarted is labeled ``restarted`` and its inner-work
    bounds are not checked.
    """
    if solver not in WITH_CONSTANTS:
        return False
    return not (solver == "gmres_schur" and restarts > 0)


def constants(qp: LassoQP, solver: str, rho: float, tau: float) -> tuple[float, float]:
    """``(alpha, C_0)`` with ``||e^j||_H^2 <= C_0 alpha^j ||e^0||_H^2``.

    ``(nan, nan)`` for a solver without verified constants.
    """
    if solver == "gmres_kkt":
        big = 1.0 + qp.norm_P / tau + math.sqrt(rho / tau) * qp.norm_A
        return 1.0 - big**-2, 1.0
    if solver in ("gmres_schur", "cg_schur"):
        kappa = schur_condition(qp, rho, tau)
        root = math.sqrt(kappa)
        alpha = ((root - 1.0) / (root + 1.0)) ** 2
        c0 = 4.0 * (1.0 + rho * qp.norm_A**2 / tau)
        if solver == "cg_schur":
            c0 *= kappa
        return alpha, c0
    return math.nan, math.nan


def schur_condition(qp: LassoQP, rho: float, tau: float) -> float:
    """``kappa(P + tau I + rho A'A) = (tau + lambda_max) / (tau + lambda_min)``."""
    lam_min, lam_max = qp.schur_spectrum(rho)
    return (tau + lam_max) / (tau + lam_min)


class Inner:
    """The interface the outer loop uses (see the module docstring)."""

    name = "base"

    def __init__(self, qp: LassoQP, rho: float, tau: float):
        self.qp, self.rho, self.tau = qp, rho, tau
        self.steps = 0
        self.restarts = 0
        self.setup_products = 0

    def begin(self, w_x: Array, w_z: Array, x: Array, nu: Array, r_x, r_z) -> None:
        """A new subproblem at ``W``, from ``(x, nu)`` with KKT residual ``r``."""
        raise NotImplementedError

    def advance(self, steps: int) -> None:
        raise NotImplementedError

    def pair(self) -> tuple[Array, Array | None]:
        """The current ``(x, nu)``; ``nu = None`` stands for ``rho (A x - w_z)``."""
        raise NotImplementedError


class GmresKKT(Inner):
    """GMRES on the rescaled KKT system ``K_hat xi = c_hat``."""

    name = "gmres_kkt"

    def __init__(self, qp: LassoQP, rho: float, tau: float, restart: int = RESTART):
        super().__init__(qp, rho, tau)
        self.n = qp.n
        self.scale = math.sqrt(rho / tau)
        self.gmres = Gmres(self._apply, qp.n + qp.mc, restart)

    def _apply(self, xi: Array) -> Array:
        qp, n = self.qp, self.n
        a, c = xi[:n], xi[n:]
        top = a + qp.P(a) / self.tau + self.scale * qp.At(c)
        bottom = c - self.scale * qp.A(a)
        return np.concatenate((top, bottom))

    def _rhs(self) -> Array:
        qp = self.qp
        return np.concatenate(
            (
                math.sqrt(self.tau) * self.w_x - qp.q / math.sqrt(self.tau),
                -math.sqrt(self.rho) * self.w_z,
            )
        )

    def begin(self, w_x, w_z, x, nu, r_x, r_z) -> None:
        self.w_x, self.w_z = w_x, w_z
        xi = np.concatenate((math.sqrt(self.tau) * x, nu / math.sqrt(self.rho)))
        # c_hat - K_hat xi = -(r_x / sqrt(tau), -sqrt(rho) r_z).
        residual = np.concatenate(
            (-r_x / math.sqrt(self.tau), math.sqrt(self.rho) * r_z)
        )
        self.gmres.start(xi, None, residual)

    def advance(self, steps: int) -> None:
        for _ in range(steps):
            if self.gmres.full:
                if self.gmres.exhausted and self.gmres.j < self.gmres.restart:
                    return  # the Krylov space holds the solution
                xi = self.gmres.solution()
                self.gmres.start(xi, None, self._rhs() - self._apply(xi))
                self.restarts += 1
            self.gmres.step()
            self.steps += 1

    def pair(self):
        xi = self.gmres.solution()
        n = self.n
        return xi[:n] / math.sqrt(self.tau), xi[n:] * math.sqrt(self.rho)


class SchurInner(Inner):
    """Common parts of the Schur complement solvers: ``Q``, ``c_k``, the start."""

    def _apply(self, x: Array) -> Array:
        qp = self.qp
        return qp.P(x) + self.tau * x + self.rho * qp.At(qp.A(x))

    def _rhs(self) -> Array:
        return self.tau * self.w_x - self.qp.q + self.rho * self.qp.At(self.w_z)

    def _start_residual(self, x: Array, Ax: Array) -> Array:
        """``c_k - Q x`` from the known ``A x``: one product with ``A'``."""
        qp = self.qp
        return -(
            qp.P(x) + self.tau * (x - self.w_x) + qp.q + self.rho * qp.At(Ax - self.w_z)
        )


class GmresSchur(SchurInner):
    name = "gmres_schur"

    def __init__(self, qp: LassoQP, rho: float, tau: float, restart: int = RESTART):
        super().__init__(qp, rho, tau)
        self.gmres = Gmres(self._apply, qp.n, restart)
        self.started = False

    def begin(self, w_x, w_z, x, nu, r_x, r_z) -> None:
        self.w_x, self.w_z = w_x, w_z
        self.x0, self.nu0 = x, nu
        # A x = r_z + nu/rho + w_z, from the check's residual.
        self.Ax0 = r_z + nu / self.rho + w_z
        self.started = False

    def advance(self, steps: int) -> None:
        if not self.started:
            self.gmres.start(self.x0, None, self._start_residual(self.x0, self.Ax0))
            self.started = True
        for _ in range(steps):
            if self.gmres.full:
                if self.gmres.exhausted and self.gmres.j < self.gmres.restart:
                    return
                x = self.gmres.solution()
                self.gmres.start(x, None, self._rhs() - self._apply(x))
                self.restarts += 1
            self.gmres.step()
            self.steps += 1

    def pair(self):
        if not self.started:
            return self.x0, self.nu0
        return self.gmres.solution(), None


class CgSchur(SchurInner):
    """Conjugate gradients on ``Q x = c_k``, optionally preconditioned."""

    name = "cg_schur"

    def __init__(self, qp: LassoQP, rho: float, tau: float):
        super().__init__(qp, rho, tau)
        self.started = False

    def precondition(self, r: Array) -> Array:
        return r

    def begin(self, w_x, w_z, x, nu, r_x, r_z) -> None:
        self.w_x, self.w_z = w_x, w_z
        self.x, self.nu0 = x.copy(), nu
        self.Ax0 = r_z + nu / self.rho + w_z
        self.started = False

    def advance(self, steps: int) -> None:
        if not self.started:
            self.r = self._start_residual(self.x, self.Ax0)
            self.z = self.precondition(self.r)
            self.p = self.z.copy()
            self.rz = float(self.r @ self.z)
            self.started = True
        for _ in range(steps):
            if self.rz == 0.0:
                return
            Qp = self._apply(self.p)
            curvature = float(self.p @ Qp)
            if curvature <= 0.0:
                return
            step = self.rz / curvature
            self.x += step * self.p
            self.r -= step * Qp
            self.z = self.precondition(self.r)
            rz = float(self.r @ self.z)
            self.p = self.z + (rz / self.rz) * self.p
            self.rz = rz
            self.steps += 1

    def pair(self):
        if not self.started:
            return self.x, self.nu0
        return self.x.copy(), None


class NystromSchur(CgSchur):
    """PCG with the Nystrom preconditioner of ``P + rho A'A`` and shift ``tau``.

    Algorithm 2.1 (stable Nystrom approximation) and equation (5.3) of
    Frangella, Tropp, and Udell, "Randomized Nystrom preconditioning",
    SIAM J. Matrix Anal. Appl. 44(2), 2023: with ``M ~ U diag(lam) U'``,
    ``P^{-1} = (lam_r + tau) U (diag(lam) + tau)^{-1} U' + (I - U U')``.
    The sketch takes one block product with ``A`` and with ``A'`` (``rank``
    products each).
    """

    name = "nystrom_schur"

    def __init__(self, qp: LassoQP, rho: float, tau: float, rank: int, seed: int):
        super().__init__(qp, rho, tau)
        before = qp.products
        rng = np.random.default_rng(seed)
        omega, _ = np.linalg.qr(rng.standard_normal((qp.n, rank)))
        Y = qp.P(omega) + rho * qp.At_dense_block(qp.A_dense_block(omega))
        shift = math.sqrt(qp.n) * np.finfo(float).eps * float(np.linalg.norm(Y, 2))
        Y += shift * omega
        core = omega.T @ Y
        core = 0.5 * (core + core.T)
        factor = np.linalg.cholesky(core)  # lower; NumPy, not SciPy (Accelerate)
        B = scipy.linalg.solve_triangular(factor, Y.T, lower=True).T
        U, singular, _ = np.linalg.svd(B, full_matrices=False)
        self.U = U
        self.lam = np.maximum(singular**2 - shift, 0.0)
        self.setup_products = qp.products - before

    def precondition(self, r: Array) -> Array:
        coefficients = self.U.T @ r
        scaled = (self.lam[-1] + self.tau) / (self.lam + self.tau) * coefficients
        return r + self.U @ (scaled - coefficients)


def make(
    solver: str,
    qp: LassoQP,
    rho: float,
    tau: float,
    rank: int = 128,
    seed=0,
    restart: int = RESTART,
):
    if solver == "gmres_kkt":
        return GmresKKT(qp, rho, tau, restart)
    if solver == "gmres_schur":
        return GmresSchur(qp, rho, tau, restart)
    if solver == "cg_schur":
        return CgSchur(qp, rho, tau)
    if solver == "nystrom_schur":
        return NystromSchur(qp, rho, tau, rank, seed)
    raise ValueError(f"unknown inner solver {solver!r}")
