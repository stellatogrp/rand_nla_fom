"""The LASSO as the quadratic program that OSQP solves, applied matrix-free.

The LASSO ``min_beta 1/2 ||D beta - b||^2 + lambda ||beta||_1`` is lifted, as
for the earlier OSQP baselines (``experiments.baselines.qp_data``), to the QP

    minimize    1/2 x'Px + q'x
    subject to  l <= Ax <= u

in ``x = (u, v, r)`` with ``beta = u - v`` and the residual ``r = D beta - b``:

    P = diag(0, 0, I_m),   q = (lambda 1, lambda 1, 0),
    A = [[D, -D, -I_m], [I_d, 0, 0], [0, I_d, 0]],
    l = (b, 0, 0),         u = (b, inf, inf).

So ``n = 2d + m`` variables and ``m + 2d`` constraint rows, the first ``m``
equalities.  Only products with ``D`` and ``D'`` are used; ``products``
counts them (one product with ``A`` or ``A'`` is one product with ``D`` or
``D'``).

Everything the parameter heuristic needs about the spectrum has a closed form
in ``||D||``.  With ``s = (u + v)/sqrt 2`` and ``t = (u - v)/sqrt 2`` the form
``x'(P + rho A'A)x`` is ``rho ||s||^2`` plus, for every singular value
``sigma_i`` of ``D``, the two-by-two block
``[[rho (2 sigma_i^2 + 1), -sqrt 2 rho sigma_i], [-sqrt 2 rho sigma_i, 1 + rho]]``,
plus ``1 + rho`` on the residuals orthogonal to the range of ``D``
(``rho`` on the null space of ``D`` for a wide design).  The larger root of
the block increases with ``sigma_i``; the smaller one increases with it when
``rho < 1`` and decreases (toward 1, from ``rho``) when ``rho > 1``, so

    lambda_max(P + rho A'A) = larger root at sigma_max,
    lambda_min(P + rho A'A) = rho if rho <= 1, else the smaller root at sigma_max,

and ``||A||^2 = s + 1 + sqrt((s + 1)^2 - 1)`` with ``s = ||D||^2``.
``tests/test_inexact_osqp.py`` checks these against dense eigenvalues.
"""

from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

Array = np.ndarray


def _start(size: int) -> Array:
    """The fixed start vector of every Lanczos run (as ``studies.problems``)."""
    return np.random.default_rng(20_261_105).standard_normal(size)


def design_norm(D) -> float:
    """``||D||_2`` by Lanczos (``svds``) from a fixed start, or densely when tiny."""
    rows, cols = D.shape
    if min(rows, cols) <= 2:
        return float(np.linalg.norm(D.toarray(), 2))
    value = spla.svds(
        sp.csr_matrix(D), k=1, v0=_start(min(rows, cols)), return_singular_vectors=False
    )
    return float(value[0])


def _block_roots(rho: float, s: float) -> tuple[float, float]:
    """The two eigenvalues of the block ``[[rho(2s+1), -sqrt(2s) rho], [., 1+rho]]``.

    ``s`` is a squared singular value of ``D``.  The smaller root is computed
    as ``det / larger`` to avoid cancellation.
    """
    trace = rho * (2.0 * s + 1.0) + 1.0 + rho
    det = rho * (2.0 * s + 1.0 + rho)
    larger = 0.5 * (trace + math.sqrt(max(trace * trace - 4.0 * det, 0.0)))
    return det / larger, larger


class LassoQP:
    """The lifted LASSO QP of the module docstring, with operation counts."""

    def __init__(self, D, b: Array, lam: float, norm_D: float | None = None):
        self.D = sp.csr_matrix(D, dtype=float)
        self.Dt = self.D.T.tocsr()
        self.b = np.asarray(b, dtype=float)
        self.lam = float(lam)
        self.m, self.d = self.D.shape
        self.n = 2 * self.d + self.m
        self.mc = self.m + 2 * self.d
        self.q = np.concatenate((np.full(2 * self.d, self.lam), np.zeros(self.m)))
        self.lower = np.concatenate((self.b, np.zeros(2 * self.d)))
        self.upper = np.concatenate((self.b, np.full(2 * self.d, np.inf)))
        self.norm_D = design_norm(self.D) if norm_D is None else float(norm_D)
        s = self.norm_D**2
        self.norm_A = math.sqrt(s + 1.0 + math.sqrt((s + 1.0) ** 2 - 1.0))
        self.norm_P = 1.0
        self.products = 0

    # -- operators -----------------------------------------------------------

    def split(self, x: Array) -> tuple[Array, Array, Array]:
        d = self.d
        return x[:d], x[d : 2 * d], x[2 * d :]

    def A(self, x: Array) -> Array:
        """``A x = (D(u - v) - r, u, v)``: one product with ``D``."""
        u, v, r = self.split(x)
        self.products += 1
        return np.concatenate((self.D @ (u - v) - r, u, v))

    def At(self, y: Array) -> Array:
        """``A'y = (D'y_e + y_u, -D'y_e + y_v, -y_e)``: one product with ``D'``."""
        m, d = self.m, self.d
        ye, yu, yv = y[:m], y[m : m + d], y[m + d :]
        self.products += 1
        g = self.Dt @ ye
        return np.concatenate((g + yu, yv - g, -ye))

    def P(self, x: Array) -> Array:
        out = np.zeros_like(x)
        out[2 * self.d :] = x[2 * self.d :]
        return out

    def project(self, z: Array) -> Array:
        """The projection onto ``{l <= z <= u}``: ``b``, then nonnegative parts."""
        out = np.maximum(z, 0.0)
        out[: self.m] = self.b
        return out

    def A_dense_block(self, X: Array) -> Array:
        """``A X`` for a block of columns (one product with ``D`` per column)."""
        d = self.d
        self.products += X.shape[1]
        return np.vstack(
            (self.D @ (X[:d] - X[d : 2 * d]) - X[2 * d :], X[:d], X[d : 2 * d])
        )

    def At_dense_block(self, Y: Array) -> Array:
        m, d = self.m, self.d
        self.products += Y.shape[1]
        G = self.Dt @ Y[:m]
        return np.vstack((G + Y[m : m + d], Y[m + d :] - G, -Y[:m]))

    # -- spectrum ------------------------------------------------------------

    def schur_spectrum(self, rho: float) -> tuple[float, float]:
        """``(lambda_min, lambda_max)`` of ``P + rho A'A`` (module docstring)."""
        s = self.norm_D**2
        small, large = _block_roots(rho, s)
        lam_max = max(large, 1.0 + rho if self.m > self.d else rho)
        lam_min = rho if rho <= 1.0 else min(small, rho)
        return lam_min, lam_max

    # -- the common KKT certificate -------------------------------------------

    def kkt_residuals(self, x: Array, y: Array) -> tuple[float, float]:
        """The natural-map KKT residual ``(||Px + q + A'y||, ||Ax - Pi(Ax + y)||)``.

        The common, parameter-independent optimality test of every method
        (two products, counted).  Both vanish exactly at the KKT points of the
        QP: ``Pi(v) = z`` if and only if ``v - z`` is in the normal cone at
        ``z`` (the characterization of the projection), so ``Ax = Pi(Ax + y)``
        if and only if ``Ax`` is feasible and ``y`` is in the normal cone
        there.  The second residual measures primal feasibility and the
        normal-cone (complementarity and sign) conditions together,
        continuously, with the unit step for every method instead of each
        method's ``rho``.  If ``y`` is in the normal cone at some feasible
        ``z``, it is at most ``2 ||Ax - z||`` (``Pi`` is nonexpansive and
        ``Pi(z + y) = z``).
        """
        Ax = self.A(x)
        dual = self.P(x) + self.q + self.At(y)
        return (
            float(np.linalg.norm(dual)),
            float(np.linalg.norm(Ax - self.project(Ax + y))),
        )

    # -- solutions and certificates ------------------------------------------

    def objective(self, x: Array) -> float:
        r = x[2 * self.d :]
        return float(0.5 * r @ r + self.q @ x)

    def solution(self, beta: Array) -> tuple[Array, Array]:
        """The primal-dual pair ``(x*, y*)`` of the QP from a LASSO solution ``beta``.

        The KKT conditions give ``r = D beta - b``, ``y_e = r``,
        ``y_u = -lambda - D'r``, ``y_v = -lambda + D'r`` (both nonpositive and
        complementary to ``u = beta_+`` and ``v = beta_-`` at a LASSO solution).
        No product is counted: this runs off the clock.
        """
        beta = np.asarray(beta, dtype=float)
        r = self.D @ beta - self.b
        g = self.Dt @ r
        x = np.concatenate((np.maximum(beta, 0.0), np.maximum(-beta, 0.0), r))
        y = np.concatenate((r, -self.lam - g, -self.lam + g))
        return x, y

    def lasso_residual(self, x: Array) -> float:
        """``||beta - soft(beta - grad, lambda)||`` at ``beta = u - v``.

        The natural residual of the LASSO, as ``truth_stationarity`` of the
        earlier studies.
        """
        u, v, _ = self.split(x)
        beta = u - v
        grad = self.Dt @ (self.D @ beta - self.b)
        shifted = beta - grad
        soft = np.sign(shifted) * np.maximum(np.abs(shifted) - self.lam, 0.0)
        return float(np.linalg.norm(beta - soft))

    def lasso_objective(self, x: Array) -> float:
        u, v, _ = self.split(x)
        beta = u - v
        r = self.D @ beta - self.b
        return float(0.5 * r @ r + self.lam * np.abs(beta).sum())

    def dense(self) -> tuple[Array, Array, Array]:
        """``(P, A, q)`` as dense arrays (small instances, tests only)."""
        m, d = self.m, self.d
        D = self.D.toarray()
        P = np.diag(np.concatenate((np.zeros(2 * d), np.ones(m))))
        A = np.vstack(
            (
                np.hstack((D, -D, -np.eye(m))),
                np.hstack((np.eye(d), np.zeros((d, d + m)))),
                np.hstack((np.zeros((d, d)), np.eye(d), np.zeros((d, m)))),
            )
        )
        return P, A, self.q.copy()

    def osqp_data(self):
        """``(P, q, A, l, u)`` as SciPy sparse data for the OSQP package."""
        m, d = self.m, self.d
        P = sp.diags(np.r_[np.zeros(2 * d), np.ones(m)], format="csc")
        eq = sp.hstack([self.D, -self.D, -sp.eye(m)], format="csc")
        bounds = sp.hstack([sp.eye(2 * d), sp.csc_matrix((2 * d, m))], format="csc")
        A = sp.vstack([eq, bounds], format="csc")
        return P, self.q.copy(), A, self.lower.copy(), self.upper.copy()
