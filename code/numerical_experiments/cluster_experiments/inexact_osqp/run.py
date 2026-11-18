"""Inexact OSQP on the LASSO instances of the earlier studies.

One invocation is one study: a LASSO design (default: the ``random_normal``
design of ``studies_v1`` and ``studies_v2``, 100,000 by 50,000), an inner
solver, the relaxation ``theta``, the tolerance ``eps``, and a list of seeds
(instances).  On every instance the configurations below run:

| Label (group) | ``(rho, tau)`` | ``sigma`` | ``s`` |
| --- | --- | --- | --- |
| ``exact`` (``exact``) | oracle | near-exact solve | 1 |
| ``osqp`` (``osqp``) | OSQP's own, adaptive and scaled | direct | |
| ``osqp_untouched`` (``osqp``) | OSQP's own; its own stop first | direct | |
| ``osqp_fixed`` (``osqp``) | oracle, fixed, unscaled | direct | |
| ``grid_rho<r>_tau<t>`` (``grid``) | the grid | grid sigma | 1 |
| ``rho_tau_oracle`` (``rho_tau``) | oracle | grid sigma | 1 |
| ``rho_tau_pilot`` (``rho_tau``) | pilot | grid sigma | 1 |
| ``sigma<v>`` (``sigma``) | oracle | ``--sigmas`` | 1 |
| ``sigma_star`` (``sigma``) | oracle | ``sigma*`` | 1 |
| ``stride<v>`` (``stride``) | oracle | grid sigma | ``--strides`` |
| ``stride_star`` (``stride``) | oracle | grid sigma | ``s*`` |
| ``all_oracle`` (``all``) | joint, reference distance | joint | joint |
| ``all_pilot`` (``all``) | joint, pilot distance | joint | joint |

*Grid sigma* is ``--grid-sigma``.  The heuristics are those of ``heuristics`` (``W`` of
``eq:osqp-parameter-work-objective``; ``sigma*`` and ``s*`` with the relaxed
constants).  The *oracle choice* minimizes ``W`` at ``--grid-sigma`` and
``s = 1`` with the initial distance from the reference solution; the *pilot*
version takes the distance from a low-accuracy run of the same method at
``rho = tau = 1`` (``--pilot-eps``), charged to that row's
``heuristic_seconds``.  ``all_*`` alternates the ``(rho, tau)`` search at the
current ``(sigma, s)`` with ``sigma*`` and ``s*`` at the current
``(rho, tau)`` until nothing changes.  ``s*`` needs the costs ``c_in`` of an
inner iteration and ``c_test`` of a check, timed on the instance at the oracle
choice (``--calibration-repetitions``), as in the earlier studies.  A solver
without verified constants (``nystrom_schur``) uses the choice made for
``cg_schur`` and runs no ``sigma_star``, ``stride_star``, ``rho_tau_*``, or
``all_*`` rows.  Every ``sigma`` must satisfy
``sigma < min(1, (2-theta)/theta)``; grid values beyond it are dropped (and
recorded in ``settings.json``).

Every inexact run starts from ``W_0 = 0`` with the paper's terminal test
``||zeta||_H <= delta``, ``delta = min(eps/sqrt(tau), sqrt(rho) eps)``
(``||h|| <= eps`` and ``||A x - zbar|| <= eps`` with ``nu``, the paper's
criterion), and stops there or at a budget.  But every run, of every
method, counts as converged only when the common KKT
test holds (``LassoQP.kkt_residuals``, the natural-map residual: with the
multiplier ``y`` the method certifies, ``||Px + q + A'y|| <= eps`` and
``||Ax - Pi(Ax + y)|| <= eps`` in Euclidean norms, whatever ``rho`` and
``tau``).
Inexact OSQP goes on with a tighter ``delta`` when its terminal test passes
but the KKT test does not (``tightenings``).  The OSQP package rows (direct
QDLDL solve) run OSQP's iteration in chunks of ``--kkt-every`` iterations
with the common test after each (``run_osqp``): ``osqp`` from the start,
with OSQP's own infinity-norm test off; ``osqp_untouched`` only after OSQP
has stopped itself, by its own test, short of the common one.
``osqp_fixed`` uses one scalar ``rho`` on every row (``osqp_options``).

Timing.  ``seconds`` is setup-inclusive algorithm time for every method (the
inner solver's setup, such as the Nystrom sketch; OSQP's factorization),
``solve_seconds`` without the setup, and ``total_seconds`` adds the
parameter selection, ``heuristic_seconds`` (see ``configurations``).  Every
method has the same budget: ``--time-limit`` seconds of setup-inclusive
algorithm time and ``--max-outer`` outer iterations (OSQP iterations); a
run that exhausts it is censored (``converged`` false), never dropped.  The
timed run computes no diagnostics and no reporting columns; the
theory checks come from an untimed replay of the same deterministic run with
the distance to the reference fixed point and ``||R(W_k)||_H`` by exact
solves (``--diagnostics``; by default every run but the grid), and
``replay_identical`` records that the replay retraced the timed run.

Outputs: ``<results-dir>/<name>/settings.json`` and, per instance, in
``<results-dir>/<name>/seed<k>/``: ``parameters.csv`` (the reference, the
heuristic choices, constants, calibration), ``landscape.csv`` (the predicted
``log10 W`` on the search grid at the oracle distance), ``runs.csv`` (one row
per run), ``histories.csv`` (one row per outer iteration, thinned), and
``settings.json`` (the provenance of the instance's tables, which
``read_tables`` checks against the study's before aggregating).  One
directory per instance lets one Slurm task run each seed of a study.  Runs
are appended as they finish and an interrupted study resumes; ``--force``
recomputes the given seeds of an unchanged study (changed settings or
sources need another ``--name``).  The reference solution is validated
(``validate_reference``) before anything is built on it.

    uv run python -m inexact_osqp.run --allow-local --rows 6000 --cols 3000 \\
        --solver gmres_schur --seeds 0 --name small_gmres_schur
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import scipy

from . import checks, drs, heuristics, solvers
from .qp import LassoQP

ROOT = Path(__file__).resolve().parent.parent
GROUPS = ("exact", "osqp", "grid", "rho_tau", "sigma", "stride", "all")
CALIBRATION_DEPTH = 10
CALIBRATION_WARMUP = 3
# The reference solution must be a KKT point of the QP to this fraction of
# eps (natural-map residual), so that its error is negligible in every
# quantity built on it; otherwise one retry with ten times the budget.
REFERENCE_FACTOR = 1e-3
REFERENCE_RETRY = dict(
    truth_tolerance=1e-13, truth_max_iterations=1_000_000, truth_time_limit=36_000.0
)
nan = float("nan")

KEY_FIELDS = ["study", "dataset", "rows", "cols", "seed", "label"]
RUN_FIELDS = KEY_FIELDS + [
    "group",
    "solver",
    "contraction",
    "theta",
    "sigma",
    "stride",
    "rho",
    "tau",
    "eps",
    "delta",
    "delta_final",
    "tightenings",
    "kkt_tests",
    "exact_tolerance",
    "converged",
    "stopped_by",
    "outer_iterations",
    "inner_steps",
    "checks",
    "products",
    "restarts",
    "seconds",
    "setup_seconds",
    "solve_seconds",
    "setup_products",
    "replay_identical",
    "heuristic_seconds",
    "total_seconds",
    "alpha",
    "c0",
    "kappa",
    "predicted_work",
    "final_zeta",
    "final_e",
    "final_p",
    # The returned point (checks.certificate).
    "h_residual",
    "primal_residual",
    "terminal_primal",
    "dual_residual",
    "bound_violation",
    "lasso_residual",
    "lasso_objective",
    "objective_error",
    "solution_error",
    "support",
    # The theory (checks.theory_checks).
    "initial_distance",
    "decrease_violation",
    "decrease_eligible",
    "decrease_checked",
    "decrease_outside",
    "assumption_violations",
    "ratio_violation",
    "k_delta",
    "outer_bound",
    "outer_ratio",
    "per_step_violations",
    "per_step_max_ratio",
    "per_step_checked",
    "residual_failures",
    "beta0",
    "total_bound",
    "total_ratio",
    "osqp_status",
    "osqp_rounds",
    "osqp_rho_updates",
    "osqp_own_stop",
    "osqp_eps_abs",
    "error",
    "timing_environment",
    "hostname",
    "cpu_model",
    "slurm_job_id",
    "python",
    "numpy",
    "scipy",
]
# Columns added after tables were first written (2026-11-18, the OSQP rows'
# diagnostics): a table without them is an earlier schema, not a cut-short
# append (``complete``).
LATER_FIELDS = {"runs": ("osqp_rho_updates", "osqp_own_stop")}
HISTORY_FIELDS = KEY_FIELDS + [
    "k",
    "zeta",
    "e",
    "p",
    "e0",
    "steps",
    "checks",
    "inner_total",
    "checks_total",
    "accepted_by",
    "elapsed",
    "dist",
    "residual",
    "h_norm",
    "primal_norm",
]
PARAMETER_FIELDS = [
    "study",
    "dataset",
    "rows",
    "cols",
    "seed",
    "m",
    "d",
    "n",
    "constraints",
    "nnz",
    "lam",
    "norm_D",
    "norm_A",
    "generation_seconds",
    "smoothness_seconds",
    "truth_seconds",
    "truth_status",
    "truth_stationarity",
    "truth_kkt_dual",
    "truth_kkt_primal",
    "truth_retried",
    "truth_value",
    "truth_support",
    "heuristic_solver",
    "timing_environment",
    "distance_a",
    "distance_b",
    "distance_c",
    "distance_e",
    "oracle_rho",
    "oracle_tau",
    "oracle_work",
    "oracle_alpha",
    "oracle_c0",
    "oracle_kappa",
    "search_seconds",
    "pilot_seconds",
    "pilot_status",
    "pilot_outer",
    "pilot_inner",
    "pilot_a",
    "pilot_b",
    "pilot_c",
    "pilot_e",
    "pilot_rho",
    "pilot_tau",
    "pilot_work",
    "pilot_search_seconds",
    "c_in",
    "c_test",
    "calibration_seconds",
    "pilot_c_in",
    "pilot_c_test",
    "pilot_calibration_seconds",
    "sigma_star",
    "sigma_star_seconds",
    "stride_star",
    "stride_best",
    "stride_exact",
    "all_oracle_rho",
    "all_oracle_tau",
    "all_oracle_sigma",
    "all_oracle_stride",
    "all_oracle_rounds",
    "all_oracle_seconds",
    "all_pilot_rho",
    "all_pilot_tau",
    "all_pilot_sigma",
    "all_pilot_stride",
    "all_pilot_rounds",
    "all_pilot_seconds",
]


# -- provenance ---------------------------------------------------------------


def source_hash() -> str:
    """SHA-256 of this package and of ``studies/problems.py``, which builds the LASSO.

    ``studies/problems.py`` imports the sealed engine ``releases/regression_v9``
    (checksummed in its own release), which draws the design and response.
    """
    digest = hashlib.sha256()
    paths = sorted(Path(__file__).parent.glob("*.py"))
    paths += [ROOT / "studies" / "problems.py"]
    for path in paths:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def cpu_model() -> str:
    path = Path("/proc/cpuinfo")
    if path.exists():
        for line in path.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


# -- arguments ----------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inexact OSQP on the LASSO instances of the earlier studies.",
        fromfile_prefix_chars="@",
    )
    parser.add_argument(
        "--dataset-spec", type=Path, default=ROOT / "datasets" / "random.json"
    )
    parser.add_argument("--dataset", default="random_normal")
    parser.add_argument(
        "--orientation", choices=("native", "transpose"), default="native"
    )
    parser.add_argument("--rows", type=int, help="override a random_sparse source")
    parser.add_argument("--cols", type=int, help="override a random_sparse source")
    parser.add_argument("--lambda-ratio", type=float, default=0.01)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--solver", choices=solvers.SOLVERS, default="gmres_schur")
    parser.add_argument("--rank", type=int, default=128, help="Nystrom sketch rank")
    parser.add_argument(
        "--kkt-every",
        type=int,
        default=25,
        help="cadence of the common KKT test for every method: every this "
        "many accepted pairs (inexact OSQP, and at its terminal test) or OSQP "
        "iterations (OSQP's own termination-check interval by default)",
    )
    parser.add_argument(
        "--restart",
        type=int,
        default=solvers.RESTART,
        help="GMRES restart length (a memory guard; a gmres_schur run that "
        "restarts is labeled 'restarted' and its inner-work bounds unchecked)",
    )
    parser.add_argument("--theta", type=float, default=1.6, help="relaxation")
    parser.add_argument(
        "--eps", type=float, default=1e-8, help="eps_h = eps_p of the stopping rule"
    )
    parser.add_argument(
        "--grid-rhos", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0, 100.0]
    )
    parser.add_argument(
        "--grid-taus", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0, 100.0]
    )
    parser.add_argument(
        "--grid-sigma",
        type=float,
        default=0.1,
        help="sigma of the grid, of the (rho, tau) choice, and of the stride sweep",
    )
    parser.add_argument(
        "--sigmas",
        type=float,
        nargs="+",
        default=[0.01, 0.03, 0.1, 0.2, 0.5, 0.9],
    )
    parser.add_argument("--strides", type=int, nargs="+", default=[1, 2, 5, 10, 20])
    parser.add_argument("--near-exact-tolerance", type=float, default=1e-12)
    parser.add_argument("--pilot-eps", type=float, default=1e-2)
    parser.add_argument("--pilot-rho", type=float, default=1.0)
    parser.add_argument("--pilot-tau", type=float, default=1.0)
    parser.add_argument("--calibration-repetitions", type=int, default=30)
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS))
    parser.add_argument(
        "--diagnostics",
        choices=("none", "sweeps", "all"),
        default="sweeps",
        help="replay runs untimed for the theory checks (distance to the "
        "reference fixed point, ||R(W_k)||_H by exact solves): no run, every "
        "run but the grid, or all",
    )
    parser.add_argument("--max-outer", type=int, default=50_000)
    parser.add_argument("--max-inner", type=int, default=1_000_000)
    parser.add_argument("--max-inner-per-outer", type=int, default=100_000)
    parser.add_argument(
        "--time-limit", type=float, default=600.0, help="seconds per run"
    )
    parser.add_argument("--history-rows", type=int, default=400)
    parser.add_argument(
        "--results-dir", type=Path, default=Path("results/inexact_osqp")
    )
    parser.add_argument("--name", default=None, help="study name (default: derived)")
    parser.add_argument("--force", action="store_true", help="recompute the study")
    parser.add_argument(
        "--allow-local",
        action="store_true",
        help="compute outside a Slurm allocation (workstations, never login nodes)",
    )
    return parser


def matrix_source(args) -> dict:
    catalog = json.loads(Path(args.dataset_spec).read_text())
    if args.dataset not in catalog:
        raise SystemExit(f"{args.dataset!r} is not in {args.dataset_spec}")
    spec = dict(catalog[args.dataset])
    for key in ("rows", "cols"):
        if getattr(args, key) is not None:
            if spec.get("kind") != "random_sparse":
                raise SystemExit(f"--{key} applies to random_sparse sources only")
            spec[key] = int(getattr(args, key))
    return spec


def study_name(args, spec: dict) -> str:
    if args.name:
        return args.name
    size = f"{spec.get('rows', 'native')}x{spec.get('cols', 'native')}"
    return f"lasso_{args.dataset}_{size}_{args.solver}_theta{args.theta:g}"


def admissible_sigmas(args) -> list[float]:
    limit = heuristics.sigma_limit(args.theta)
    return [s for s in args.sigmas if 0.0 < s < limit]


# -- one instance ----------------------------------------------------------------


def validate_reference(qp: LassoQP, beta, eps: float) -> dict:
    """Whether a LASSO solution gives a KKT point of the QP to ``REFERENCE_FACTOR eps``.

    ``qp.solution`` builds ``(x*, y*)`` from ``beta`` (the multiplier in closed
    form, so the dual residual vanishes by construction); the natural-map
    residual ``||Ax* - Pi(Ax* + y*)||`` then measures the LASSO optimality of
    ``beta`` (signs and complementarity of the split), independently of how the
    reference was computed and of its own status flag.  Off the clock.
    """
    x, y = qp.solution(beta)
    before = qp.products
    dual, primal = qp.kkt_residuals(x, y)
    qp.products = before
    return dict(
        ok=bool(max(dual, primal) <= REFERENCE_FACTOR * eps),
        dual=dual,
        primal=primal,
    )


class Setup:
    """The instance, its QP, the reference, and the heuristic choices."""

    def __init__(self, args, seed: int, spec: dict, stored: dict | None):
        from studies.problems import Instance

        self.args, self.seed = args, seed
        started = time.perf_counter()
        instance = Instance(
            "lasso",
            seed,
            dict(
                dataset=args.dataset,
                orientation=args.orientation,
                matrix_source=spec,
                lambda_ratio=args.lambda_ratio,
                data_dir=str(args.data_dir),
            ),
        )
        problem = instance.problem
        generation = time.perf_counter() - started
        started = time.perf_counter()
        smoothness = instance.smoothness()  # 2 ||D||^2, by Lanczos
        smoothness_seconds = time.perf_counter() - started
        self.qp = LassoQP(
            problem.A,
            problem.target,
            problem.regularization,
            norm_D=math.sqrt(smoothness / 2.0),
        )
        d = problem.A.shape[1]
        # The reference must be a KKT point of the QP to well below eps: it is
        # W* of the theory checks, the oracle distance, and the error columns.
        truth, retried = instance.ground_truth({}, smoothness), False
        valid = validate_reference(self.qp, truth.x[:d] - truth.x[d:], args.eps)
        if not valid["ok"]:
            truth, retried = instance.ground_truth(REFERENCE_RETRY, smoothness), True
            valid = validate_reference(self.qp, truth.x[:d] - truth.x[d:], args.eps)
        if not valid["ok"]:
            raise SystemExit(
                f"seed {seed}: the reference solution fails validation (status "
                f"{truth.status}, natural-map KKT residuals {valid['dual']:.2e}, "
                f"{valid['primal']:.2e} > {REFERENCE_FACTOR:g} eps) after a "
                "retry with ten times the budget; no result depending on it is "
                "written for this instance"
            )
        self.beta_star = truth.x[:d] - truth.x[d:]
        self.x_star, self.y_star = self.qp.solution(self.beta_star)
        self.reference = dict(value=truth.value, beta=self.beta_star)
        self.oracle = heuristics.Distance.from_pair(
            self.qp, self.x_star, self.y_star, "oracle"
        )
        self.heuristic_solver = (
            args.solver if args.solver in solvers.WITH_CONSTANTS else "cg_schur"
        )
        self.landscape = None
        if stored is not None:
            self.parameters = stored
            return
        qp = self.qp
        self.parameters = dict(
            m=qp.m,
            d=qp.d,
            n=qp.n,
            constraints=qp.mc,
            nnz=int(qp.D.nnz),
            lam=qp.lam,
            norm_D=qp.norm_D,
            norm_A=qp.norm_A,
            generation_seconds=generation,
            smoothness_seconds=smoothness_seconds,
            truth_seconds=truth.seconds,
            truth_status=truth.status,
            truth_stationarity=truth.stationarity,
            truth_kkt_dual=valid["dual"],
            truth_kkt_primal=valid["primal"],
            truth_retried=retried,
            truth_value=truth.value,
            truth_support=int(np.count_nonzero(self.beta_star)),
            heuristic_solver=self.heuristic_solver,
            timing_environment=timing_environment(),
            distance_a=self.oracle.a,
            distance_b=self.oracle.b,
            distance_c=self.oracle.c,
            distance_e=self.oracle.e,
        )
        self._choose()

    # The heuristic choices, stored so that a resumed study reuses them.
    def _choose(self) -> None:
        args, qp, p = self.args, self.qp, self.parameters
        solver = self.heuristic_solver
        theta, sigma_g = args.theta, args.grid_sigma
        started = time.perf_counter()
        choice, axis, _, values = heuristics.search(
            qp, solver, sigma_g, theta, 1, args.eps, self.oracle
        )
        search_seconds = time.perf_counter() - started
        self.landscape = (axis, values)
        alpha, c0 = solvers.constants(qp, solver, choice.rho, choice.tau)
        p.update(
            oracle_rho=choice.rho,
            oracle_tau=choice.tau,
            oracle_work=choice.work,
            oracle_alpha=alpha,
            oracle_c0=c0,
            oracle_kappa=solvers.schur_condition(qp, choice.rho, choice.tau),
            search_seconds=search_seconds,
        )
        pilot = pilot_distance(qp, solver, args)
        p.update(pilot)
        distance = heuristics.Distance(
            pilot["pilot_a"], pilot["pilot_b"], pilot["pilot_c"], pilot["pilot_e"]
        )
        started = time.perf_counter()
        pilot_choice, *_ = heuristics.search(
            qp, solver, sigma_g, theta, 1, args.eps, distance
        )
        p.update(
            pilot_rho=pilot_choice.rho,
            pilot_tau=pilot_choice.tau,
            pilot_work=pilot_choice.work,
            pilot_search_seconds=time.perf_counter() - started,
        )
        started = time.perf_counter()
        c_in, c_test = calibrate(qp, args, choice.rho, choice.tau)
        p.update(
            c_in=c_in, c_test=c_test, calibration_seconds=time.perf_counter() - started
        )
        started = time.perf_counter()
        p["sigma_star"] = heuristics.sigma_star(alpha, c0, theta, 1)
        p["sigma_star_seconds"] = time.perf_counter() - started
        p["stride_star"] = heuristics.stride_star(
            c_in, c_test, sigma_g, theta, alpha, c0
        )
        p["stride_best"] = heuristics.stride_best(
            c_in, c_test, sigma_g, theta, alpha, c0
        )
        p["stride_exact"] = heuristics.stride_exact(
            c_in, c_test, sigma_g, theta, alpha, c0
        )
        # The practical (pilot) path uses nothing from the reference solution:
        # its costs are timed at its own pair.
        started = time.perf_counter()
        pilot_c_in, pilot_c_test = calibrate(
            qp, args, pilot_choice.rho, pilot_choice.tau
        )
        p.update(
            pilot_c_in=pilot_c_in,
            pilot_c_test=pilot_c_test,
            pilot_calibration_seconds=time.perf_counter() - started,
        )
        for tag, dist, costs in (
            ("oracle", self.oracle, (c_in, c_test)),
            ("pilot", distance, (pilot_c_in, pilot_c_test)),
        ):
            started = time.perf_counter()
            rho, tau, sigma, stride, rounds = joint(qp, solver, args, dist, *costs)
            p.update(
                {
                    f"all_{tag}_rho": rho,
                    f"all_{tag}_tau": tau,
                    f"all_{tag}_sigma": sigma,
                    f"all_{tag}_stride": stride,
                    f"all_{tag}_rounds": rounds,
                    f"all_{tag}_seconds": time.perf_counter() - started,
                }
            )


def pilot_distance(qp: LassoQP, solver: str, args) -> dict:
    """The four numbers of ``d_H^2`` from a low-accuracy run of the method."""
    rho, tau = args.pilot_rho, args.pilot_tau
    started = time.perf_counter()
    trace = drs.solve(
        qp,
        solver,
        rho,
        tau,
        args.theta,
        args.grid_sigma,
        1,
        heuristics.delta_for(rho, tau, args.pilot_eps, args.pilot_eps),
        max_outer=args.max_outer,
        max_inner=args.max_inner,
        max_inner_per_outer=args.max_inner_per_outer,
        time_limit=args.time_limit,
    )
    Ax = qp.A(trace.x)
    y = trace.nu + rho * (Ax - trace.zbar)
    distance = heuristics.Distance.from_pair(qp, trace.x, y, "pilot")
    return dict(
        pilot_seconds=time.perf_counter() - started,
        pilot_status=trace.stopped_by,
        pilot_outer=len(trace.steps),
        pilot_inner=trace.inner_steps,
        pilot_a=distance.a,
        pilot_b=distance.b,
        pilot_c=distance.c,
        pilot_e=distance.e,
    )


def calibrate(qp: LassoQP, args, rho: float, tau: float) -> tuple[float, float]:
    """Median seconds of one inner iteration (``c_in``) and one check (``c_test``).

    The inner iterations are timed ``CALIBRATION_DEPTH`` at a time after the
    first step of a solve (which, for the Schur solvers, also forms the start
    residual), from random pairs at ``W = 0``.  A check is what the loop of
    ``drs.solve`` does after every stride: the iterate is formed from the
    inner solver (``inner.pair()``: for GMRES a triangular solve and a product
    with the Krylov basis, which grows with its dimension) and checked
    (``drs.check``); it is timed right after the inner iterations, at the same
    Krylov dimension.  Each cost is sampled ``repetitions + 3`` times and the
    first three are discarded as warm-up, as in the earlier studies.
    Products are not counted.
    """
    before = qp.products
    rng = np.random.default_rng(12345)
    inner = solvers.make(
        args.solver, qp, rho, tau, rank=args.rank, seed=0, restart=args.restart
    )
    w_x, w_z = np.zeros(qp.n), np.zeros(qp.mc)
    steps, tests = [], []
    for repetition in range(args.calibration_repetitions + CALIBRATION_WARMUP):
        if repetition == CALIBRATION_WARMUP:
            steps, tests = [], []
        x = rng.standard_normal(qp.n)
        nu = rng.standard_normal(qp.mc)
        c = drs.check(qp, x, nu, w_x, w_z, rho, tau)
        inner.begin(w_x, w_z, x, nu, c.r_x, c.r_z)
        inner.advance(1)
        count = inner.steps
        began = time.perf_counter()
        inner.advance(CALIBRATION_DEPTH)
        elapsed = time.perf_counter() - began
        if inner.steps == count:
            continue  # the subproblem was solved: nothing to time
        steps.append(elapsed / (inner.steps - count))
        began = time.perf_counter()
        x_k, nu_k = inner.pair()
        drs.check(qp, x_k, nu_k, w_x, w_z, rho, tau)
        tests.append(time.perf_counter() - began)
    qp.products = before
    return statistics.median(steps), statistics.median(tests)


def joint(qp, solver, args, distance, c_in, c_test, rounds: int = 10):
    """All three heuristics: alternate ``(rho, tau) | (sigma, s)`` and back."""
    sigma, stride = args.grid_sigma, 1
    rho = tau = nan
    for count in range(1, rounds + 1):
        choice, *_ = heuristics.search(
            qp, solver, sigma, args.theta, stride, args.eps, distance
        )
        alpha, c0 = solvers.constants(qp, solver, choice.rho, choice.tau)
        new_sigma, new_stride = heuristics.sigma_and_stride(
            alpha, c0, args.theta, c_in, c_test
        )
        same = (
            math.isclose(choice.rho, rho, rel_tol=1e-6)
            and math.isclose(choice.tau, tau, rel_tol=1e-6)
            and new_stride == stride
            and math.isclose(new_sigma, sigma, rel_tol=1e-9)
        )
        rho, tau, sigma, stride = choice.rho, choice.tau, new_sigma, new_stride
        if same:
            return rho, tau, sigma, stride, count
    return rho, tau, sigma, stride, rounds


# -- configurations ------------------------------------------------------------


def configurations(args, p: dict) -> list[dict]:
    """The runs of one instance, in the order of the module docstring.

    ``heuristic_seconds`` charges a run the time of every parameter it uses
    that a heuristic computed: ``||D||`` by Lanczos (``smoothness_seconds``;
    the constants and the spectrum of the Schur complement need it) and the
    ``(rho, tau)`` search for every run at the oracle pair (``exact``,
    ``osqp_fixed``, the sweeps, ``sigma*``, ``s*``), plus ``sigma*``'s own
    time, the calibration behind ``s*``, and the pilot run and its own search
    and calibration for the pilot rows.  The grid, ``osqp``, and
    ``osqp_untouched`` use fixed values and are charged nothing.  The
    reference solution behind the *oracle* distance is not charged: those
    rows are labeled oracle, and the pilot rows are the practical version.
    """
    constants = args.solver in solvers.WITH_CONSTANTS
    sigma_g = args.grid_sigma
    rho, tau = float(p["oracle_rho"]), float(p["oracle_tau"])
    norm = float(p["smoothness_seconds"])
    pair = norm + float(p["search_seconds"])
    pilot = norm + float(p["pilot_seconds"]) + float(p["pilot_search_seconds"])
    base = dict(rho=rho, tau=tau, sigma=sigma_g, stride=1, heuristic_seconds=pair)
    configs = []
    if "exact" in args.groups:
        configs.append(dict(base, label="exact", group="exact", sigma=0.0, exact=True))
    if "osqp" in args.groups:
        configs.append(
            dict(
                base, label="osqp", group="osqp", osqp="default", heuristic_seconds=0.0
            )
        )
        configs.append(
            dict(
                base,
                label="osqp_untouched",
                group="osqp",
                osqp="untouched",
                heuristic_seconds=0.0,
            )
        )
        configs.append(dict(base, label="osqp_fixed", group="osqp", osqp="fixed"))
    if "grid" in args.groups:
        for r in args.grid_rhos:
            for t in args.grid_taus:
                configs.append(
                    dict(
                        base,
                        label=f"grid_rho{r:g}_tau{t:g}",
                        group="grid",
                        rho=r,
                        tau=t,
                        heuristic_seconds=0.0,
                    )
                )
    if "rho_tau" in args.groups and constants:
        configs.append(dict(base, label="rho_tau_oracle", group="rho_tau"))
        configs.append(
            dict(
                base,
                label="rho_tau_pilot",
                group="rho_tau",
                rho=float(p["pilot_rho"]),
                tau=float(p["pilot_tau"]),
                heuristic_seconds=pilot,
            )
        )
    if "sigma" in args.groups:
        for sigma in admissible_sigmas(args):
            configs.append(
                dict(base, label=f"sigma{sigma:g}", group="sigma", sigma=sigma)
            )
        if constants:
            configs.append(
                dict(
                    base,
                    label="sigma_star",
                    group="sigma",
                    sigma=float(p["sigma_star"]),
                    heuristic_seconds=pair + float(p["sigma_star_seconds"]),
                )
            )
    if "stride" in args.groups:
        for stride in args.strides:
            configs.append(
                dict(base, label=f"stride{stride}", group="stride", stride=stride)
            )
        if constants:
            configs.append(
                dict(
                    base,
                    label="stride_star",
                    group="stride",
                    stride=int(p["stride_best"]),
                    heuristic_seconds=pair + float(p["calibration_seconds"]),
                )
            )
    if "all" in args.groups and constants:
        # The joint path calibrates at the pair of the first search (oracle or
        # pilot), so that search is a prerequisite and is charged, besides the
        # searches of the alternation itself (all_<tag>_seconds).
        for tag, start, calibration in (
            ("oracle", pair, float(p["calibration_seconds"])),
            ("pilot", pilot, float(p["pilot_calibration_seconds"])),
        ):
            configs.append(
                dict(
                    base,
                    label=f"all_{tag}",
                    group="all",
                    rho=float(p[f"all_{tag}_rho"]),
                    tau=float(p[f"all_{tag}_tau"]),
                    sigma=float(p[f"all_{tag}_sigma"]),
                    stride=int(p[f"all_{tag}_stride"]),
                    heuristic_seconds=start
                    + float(p[f"all_{tag}_seconds"])
                    + calibration,
                )
            )
    return configs


def _thin(count: int, limit: int) -> list[int]:
    """At most ``limit`` indices: the first quarter in full, then evenly spaced."""
    if count <= limit:
        return list(range(count))
    head = limit // 4
    spaced = np.linspace(head, count - 1, limit - head).round().astype(int)
    return sorted(set(range(head)) | set(spaced.tolist()))


TIMING_THREADS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def timing_environment() -> str:
    """What a wall-clock time depends on besides the algorithm.

    The host, its CPU model, the BLAS thread settings, and the numerical
    libraries.  All timed quantities of one instance (its runs, calibration,
    and parameter selection) must share it: ``main`` refuses to resume an
    instance in another environment, and the summaries and figures compute
    no time ratio across environments.
    """
    threads = ",".join(f"{name}={os.environ.get(name, '')}" for name in TIMING_THREADS)
    return (
        f"{platform.node()}|{cpu_model()}|{threads}|numpy={np.__version__}"
        f"|scipy={scipy.__version__}"
    )


def provenance() -> dict:
    return dict(
        timing_environment=timing_environment(),
        hostname=platform.node(),
        cpu_model=cpu_model(),
        slurm_job_id=os.environ.get("SLURM_JOB_ID", "local"),
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
    )


def osqp_options(args, config: dict) -> dict:
    """The settings of an OSQP row (``osqp``, ``osqp_untouched``, ``osqp_fixed``).

    Every row asks OSQP for the target, ``eps_abs = eps`` and
    ``eps_rel = 0``, within the shared budgets (``--max-outer`` iterations,
    ``--time-limit`` seconds, setup-inclusive: OSQP counts its setup against
    the first solve's limit, and ``run_osqp`` also enforces it itself).

    ``osqp_untouched`` changes nothing else: OSQP's iteration-based adaptive
    ``rho`` (every 50 iterations in OSQP 1.1), Ruiz scaling, ``rho`` vector,
    no polishing, and its own infinity-norm termination test every 25
    iterations, which decides its first stop.  ``osqp`` is the same
    iteration with OSQP's own test off (``check_termination = 0``): the
    common KKT test decides, every ``--kkt-every`` iterations, in chunks that
    reproduce one uninterrupted call, adaptive ``rho`` included
    (``osqp_chunk``, ``osqp_adapt``, tested).  ``osqp_fixed`` is OSQP's iteration at
    the given ``(rho, tau, theta)`` exactly as ``eq:osqp-consensus-updates``
    writes it: one scalar ``rho`` on every row (``rho_is_vec = False``; OSQP
    otherwise multiplies ``rho`` by ``10^3`` on equality rows), no
    adaptation, no scaling; the tests check its iterates against those
    updates.
    """
    options = dict(
        eps_abs=args.eps,
        eps_rel=0.0,
        time_limit=args.time_limit,
        verbose=False,
    )
    if config["osqp"] == "untouched":
        options.update(max_iter=args.max_outer)
        return options
    options.update(
        # The first chunk too is within the shared outer-iteration budget.
        max_iter=min(args.kkt_every, args.max_outer),
        check_termination=0,
        polishing=False,
    )
    if config["osqp"] == "fixed":
        options.update(
            rho=config["rho"],
            sigma=config["tau"],
            alpha=args.theta,
            adaptive_rho=False,
            scaling=0,
            rho_is_vec=False,
        )
    return options


def osqp_chunk(done: int, cadence: int, interval: int, left: int) -> int:
    """The next chunk of an OSQP call that has run ``done`` iterations.

    OSQP 1.1 (mode 1, its default) adapts ``rho`` at the iterations ``i`` of
    a call with ``i % interval == 0``, counting from 1 in every call, and
    ignores any change of the mode or the interval after its setup.  The
    chunk ends at the first of: the next multiple of ``cadence`` (the common
    test), the next multiple of ``interval`` (``rho``'s step; 0 when OSQP
    does not adapt), and the budget ``left``.  No chunk crosses a step: one
    that runs a whole interval ends with OSQP's own step, and after a
    shorter one that ends at a multiple of the interval ``run_osqp`` takes
    the step (``osqp_adapt``).  Any positive cadence works.
    """
    size = cadence - done % cadence
    if interval:
        size = min(size, interval - done % interval)
    return min(size, left)


def osqp_adapt(model, estimate: float) -> bool:
    """OSQP's adaptive-``rho`` step (``adapt_rho``) between two calls.

    OSQP takes its estimate at the current iterate (``info.rho_estimate``)
    as the new ``rho`` when it lies beyond ``adaptive_rho_tolerance`` times
    the current one, and refactors.  The current ``rho`` is the solver's own
    (``get_settings``; the Python-side ``settings`` keep the setup value).
    Returns whether ``rho`` changed.
    """
    live = model._solver.get_settings()
    rho, tolerance = float(live.rho), float(live.adaptive_rho_tolerance)
    if estimate > rho * tolerance or estimate < rho / tolerance:
        model.update_settings(rho=estimate)
        return True
    return False


def run_osqp(args, setup: Setup, config: dict, key: dict) -> tuple[dict, list]:
    """The OSQP package (direct QDLDL solve) on the same QP.

    The common KKT test (``LassoQP.kkt_residuals``) decides when OSQP has
    converged, as for the inexact runs, at a cadence of ``--kkt-every``
    iterations: OSQP runs in chunks of that many iterations, each call
    continuing from its own iterate (warm start, its adaptive-``rho``
    schedule kept by ``osqp_chunk`` and ``osqp_adapt``; the trajectory is that of one
    uninterrupted call, tested), and the test after each chunk stops it at
    its first pass, so it neither over-solves past the target by more than
    the cadence nor stops on its own infinity-norm test before it.
    ``osqp_untouched`` instead runs OSQP's own call first, which stops at
    OSQP's own test (``osqp_own_stop``; the common test then decides
    whether it converged there); if that stop fails the common test, OSQP
    is resumed from its iterate as one more call with its own test off, in
    the same chunks (tested against that call).  Every call and every test
    is charged; the reporting columns are computed after the clock stops.
    ``osqp_rounds`` counts the calls.

    The budget is the one of every run: ``--time-limit`` seconds from the
    start, setup included (an inexact run charges its inner solver's setup
    against the same limit), and ``--max-outer`` iterations.  A setup that
    alone exhausts it is censored like an inexact run that times out.
    """
    import osqp
    import scipy.sparse as sp

    qp = setup.qp
    options = osqp_options(args, config)
    row = dict(
        key,
        group="osqp",
        solver="osqp_qdldl",
        contraction="",
        theta=options.get("alpha", 1.6),
        sigma="",
        stride="",
        rho=options.get("rho", 0.1),
        tau=options.get("sigma", 1e-6),
        eps=args.eps,
        delta="",
        exact_tolerance="",
        heuristic_seconds=config["heuristic_seconds"],
        osqp_rounds=0,
        osqp_eps_abs=options["eps_abs"],
        **provenance(),
    )
    # The setup is everything OSQP needs and the inexact runs do not: the
    # explicit lifted matrices (D and -D, the identity blocks, CSC) and the
    # factorization.  All of it is on the clock and inside the error handler.
    started = time.perf_counter()
    try:
        P, q, A, lower, upper = qp.osqp_data()
        model = osqp.OSQP()
        model.setup(P=sp.triu(P, format="csc"), q=q, A=A, l=lower, u=upper, **options)
    except Exception as error:  # QDLDL integer overflow, memory
        seconds = time.perf_counter() - started
        row.update(
            converged=False,
            stopped_by="setup_failed",
            setup_seconds=seconds,
            solve_seconds=0.0,
            seconds=seconds,
            total_seconds=seconds + config["heuristic_seconds"],
            osqp_status=f"setup error {error}",
            error=str(error),
        )
        return row, []
    setup_seconds = time.perf_counter() - started
    deadline = started + args.time_limit
    solve_started = time.perf_counter()
    untouched = config["osqp"] == "untouched"
    # OSQP's adaptive rho as its solver holds it: off (0) or every
    # ``interval`` iterations of a call (1, its default).
    live = model._solver.get_settings()
    mode, interval = int(live.adaptive_rho), int(live.adaptive_rho_interval)
    if mode == 0:
        interval = 0
    elif mode != 1 or interval <= 0:
        # Not reachable from the command line: osqp_options sets neither.
        raise ValueError(f"OSQP adaptive_rho mode {mode}, interval {interval}")
    eps_abs, iterations, rounds, emulated = options["eps_abs"], 0, 0, 0
    # The iterations before the call the chunks reproduce: 0 for ``osqp``,
    # OSQP's own stop for ``osqp_untouched`` (its resumption).
    resumed_at, own_stop = 0, None
    status, stopped_by, result = "", "", None
    x = y = None
    if not untouched:
        model.update_settings(
            max_iter=osqp_chunk(0, args.kkt_every, interval, args.max_outer)
        )
    while setup_seconds < args.time_limit:
        result = model.solve(raise_error=False)
        rounds += 1
        ran = int(result.info.iter)
        iterations += ran
        status = result.info.status
        x, y = result.x, result.y
        first = untouched and rounds == 1
        if first and status == "solved":
            own_stop = iterations  # OSQP's own infinity-norm test stopped it
        if x is None or not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
            stopped_by = "solver_failed"
            break
        done = iterations - resumed_at
        # The common test at its cadence, counted from the start of the call
        # the chunks reproduce; at OSQP's own stop; where the budget ends.
        tested = first or done % args.kkt_every == 0 or iterations >= args.max_outer
        if tested:
            h_norm, primal_norm = qp.kkt_residuals(x, y)
            miss = max(h_norm, primal_norm) / args.eps
        remaining = deadline - time.perf_counter()
        if remaining < 0.0 or "time limit" in status:
            # Censored like an inexact run that reaches its time limit.
            stopped_by = "time_limit"
            break
        if tested and miss <= 1.0:
            stopped_by = "converged"
            break
        if iterations >= args.max_outer:
            stopped_by = "outer_limit"
            break
        if "infeasible" in status:
            stopped_by = "tolerance_not_met"
            break
        if first:
            # OSQP stopped itself short of the common test: resume it, as one
            # more call from its own iterate with its own test off, in chunks.
            resumed_at, done = iterations, 0
            model.update_settings(check_termination=0)
        elif interval and done % interval == 0 and ran < interval:
            # The call would take its rho step here (a refactorization when
            # rho changes), and this chunk was too short to reach it inside
            # OSQP: on the clock, and the deadline holds after it.
            emulated += osqp_adapt(model, result.info.rho_estimate)
            remaining = deadline - time.perf_counter()
            if remaining < 0.0:
                stopped_by = "time_limit"
                break
        # OSQP charges the time of the updates since its last call (a rho
        # step's refactorization, ``info.update_time``) against the next
        # call's limit, and ``remaining`` already excludes that time: give it
        # back, so that OSQP's own limit is exactly the time left.
        pending = float(model._solver.info.update_time)
        model.update_settings(
            time_limit=remaining + pending,
            max_iter=osqp_chunk(
                done, args.kkt_every, interval, args.max_outer - iterations
            ),
        )
    else:
        stopped_by = "time_limit"  # the setup alone spent the budget
    solve_seconds = time.perf_counter() - solve_started
    # Off the clock: the reporting columns, as for an inexact run.
    if x is not None and stopped_by != "solver_failed":
        row.update(checks.certificate(qp, x, y, reference=setup.reference))
    row.update(
        converged=stopped_by == "converged",
        stopped_by=stopped_by,
        outer_iterations=iterations,
        setup_seconds=setup_seconds,
        solve_seconds=solve_seconds,
        seconds=setup_seconds + solve_seconds,
        total_seconds=setup_seconds + solve_seconds + config["heuristic_seconds"],
        # The rho in use at the stop (the solver's own, after adaptation).
        rho=float(model._solver.get_settings().rho),
        osqp_status=status,
        osqp_rounds=rounds,
        # Refactorizations for a new rho: OSQP's own (cumulative over calls)
        # and the steps taken between chunks.
        osqp_rho_updates=(
            (int(result.info.rho_updates) if result is not None else 0) + emulated
        ),
        osqp_own_stop="" if own_stop is None else own_stop,
        osqp_eps_abs=eps_abs,
    )
    return row, []


INTERRUPTED = ("time_limit", "inner_limit", "inner_per_outer_limit")


def retraces(trace: drs.Trace, replay: drs.Trace) -> bool:
    """Whether the untimed replay followed the timed run.

    Every outer iteration must match in inner iterations and acceptance.  The
    last one may differ only if a budget interrupted it in the timed run
    (the replay, without a time limit, completes it); then it must not have
    done less work in the replay.
    """
    last = len(trace.steps) - 1
    if last < 0 or len(replay.steps) != len(trace.steps):
        return False
    if replay.steps[:last] != trace.steps[:last]:
        return False
    if replay.accepted_by[:last] != trace.accepted_by[:last]:
        return False
    if trace.accepted_by[last] in INTERRUPTED:
        return replay.steps[last] >= trace.steps[last]
    return (
        replay.steps[last] == trace.steps[last]
        and replay.accepted_by[last] == trace.accepted_by[last]
    )


def attach(trace: drs.Trace, replay: drs.Trace | None) -> drs.Trace:
    """The timed trace with the replay's distances and ``||R(W_k)||``.

    Only the states the timed run visited, ``W_0`` to ``W_last`` (identical in
    a replay that retraces it): nothing the replay did beyond the timed run's
    work (a final inner solve the time limit cut short) enters the checks.
    """
    observed = dataclasses.replace(trace, dist=[], residual=[])
    if replay is not None:
        count = len(trace.steps)
        # The state after the last iteration too, when that iteration is the
        # timed run's (not one a budget cut short and the replay completed).
        last = count - 1
        whole = (
            count > 0
            and replay.steps[last] == trace.steps[last]
            and replay.accepted_by[last] == trace.accepted_by[last]
        )
        observed.dist = list(replay.dist[: count + 1 if whole else count])
        observed.residual = list(replay.residual[:count])
    return observed


def run_one(args, setup: Setup, name: str, config: dict) -> tuple[dict, list]:
    qp = setup.qp
    key = dict(
        study=name,
        dataset=args.dataset,
        rows=qp.m,
        cols=qp.d,
        seed=setup.seed,
        label=config["label"],
    )
    if "osqp" in config:
        return run_osqp(args, setup, config, key)
    rho, tau = config["rho"], config["tau"]
    sigma, stride = config["sigma"], int(config["stride"])
    exact = config.get("exact", False)
    delta = heuristics.delta_for(rho, tau, args.eps, args.eps)
    common = dict(
        exact_tolerance=args.near_exact_tolerance if exact else None,
        max_inner=args.max_inner,
        max_inner_per_outer=args.max_inner_per_outer,
        rank=args.rank,
        seed=setup.seed,
        # Converged means the common KKT test of every method passed, not only
        # the paper's terminal test (drs.solve tightens delta until it does).
        gate_eps=args.eps,
        restart=args.restart,
        kkt_every=args.kkt_every,
    )
    solve = (qp, args.solver, rho, tau, args.theta, sigma, stride, delta)
    # The timed run computes nothing for the diagnostics, so that its clock
    # and caches see the algorithm alone, the same for every group.
    trace = drs.solve(
        *solve, max_outer=args.max_outer, time_limit=args.time_limit, **common
    )
    # The diagnostics replay the same deterministic run (same solver, seed,
    # and outer iterations, no time limit) with the distance to the reference
    # fixed point and, unless --diagnostics none, ||R(W_k)||_H.
    replay, identical = None, ""
    if args.diagnostics == "all" or (
        args.diagnostics == "sweeps" and config["group"] != "grid"
    ):
        diagnostics = drs.Diagnostics(
            qp, rho, tau, setup.x_star, setup.y_star, exact=True
        )
        replay = drs.solve(
            *solve,
            max_outer=len(trace.steps),
            time_limit=math.inf,
            diagnostics=diagnostics,
            **common,
        )
        identical = retraces(trace, replay)
    alpha, c0 = solvers.constants(qp, args.solver, rho, tau)
    # The inner-work bounds are checked only where the constants bound the run.
    if args.solver not in solvers.WITH_CONSTANTS:
        contraction = "none"
    elif not solvers.bound_holds(args.solver, trace.restarts):
        contraction = "restarted"
    else:
        contraction = "deterministic"
    predicted = (
        heuristics.work(
            qp, args.solver, rho, tau, sigma, args.theta, stride, args.eps, setup.oracle
        )
        if contraction != "none" and not exact
        else nan
    )
    row = dict(
        key,
        group=config["group"],
        solver=args.solver,
        contraction=contraction,
        theta=args.theta,
        sigma=sigma,
        stride=stride,
        rho=rho,
        tau=tau,
        eps=args.eps,
        delta=delta,
        delta_final=trace.delta_final,
        tightenings=trace.tightenings,
        kkt_tests=trace.kkt_tests,
        exact_tolerance=args.near_exact_tolerance if exact else "",
        converged=trace.converged,
        stopped_by=trace.stopped_by,
        outer_iterations=len(trace.steps),
        inner_steps=trace.inner_steps,
        checks=sum(trace.checks),
        products=trace.products,
        restarts=trace.restarts,
        seconds=trace.seconds,
        setup_seconds=trace.setup_seconds,
        solve_seconds=trace.seconds - trace.setup_seconds,
        setup_products=trace.setup_products,
        replay_identical=identical,
        heuristic_seconds=config["heuristic_seconds"],
        total_seconds=trace.seconds + config["heuristic_seconds"],
        alpha=alpha,
        c0=c0,
        kappa=solvers.schur_condition(qp, rho, tau),
        predicted_work=predicted,
        final_zeta=trace.zeta[-1] if trace.zeta else nan,
        final_e=trace.e[-1] if trace.e else nan,
        final_p=trace.p[-1] if trace.p else nan,
        osqp_status="",
        error="",
        **provenance(),
    )
    row.update(
        checks.certificate(qp, trace.x, trace.nu, trace.zbar, rho, setup.reference)
    )
    # The theory checks describe the timed run: its steps, acceptances, and
    # tolerance in force at the end (every earlier accepted iterate failed the
    # terminal test at it too).  A replay that retraced it only contributes the
    # distances and ||R(W_k)|| at the states W_k the timed run visited; without
    # one (the grid by default, or a replay that diverged) those checks are nan.
    observed = attach(trace, replay if identical is True else None)
    row.update(
        checks.theory_checks(
            observed,
            sigma,
            args.theta,
            stride,
            trace.delta_final,
            alpha,
            c0,
            relative=not exact and contraction == "deterministic",
        )
    )
    count = len(trace.steps)
    # Through outer iteration k inclusive, so thinned histories keep the totals.
    inner_total = np.cumsum(trace.steps).tolist()
    checks_total = np.cumsum(trace.checks).tolist()
    history = [
        dict(
            key,
            k=k,
            zeta=trace.zeta[k],
            e=trace.e[k],
            p=trace.p[k],
            e0=trace.e0[k],
            steps=trace.steps[k],
            checks=trace.checks[k],
            inner_total=inner_total[k],
            checks_total=checks_total[k],
            accepted_by=trace.accepted_by[k],
            elapsed=trace.elapsed[k],
            dist=observed.dist[k] if k < len(observed.dist) else nan,
            residual=observed.residual[k] if k < len(observed.residual) else nan,
            h_norm=trace.dual_residual[k],
            primal_norm=trace.primal_residual[k],
        )
        for k in _thin(count, args.history_rows)
    ]
    return row, history


# -- files -----------------------------------------------------------------------


def _append(path: Path, fields: list[str], rows: list[dict]) -> None:
    if not rows:
        return
    new = not path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())


def seed_paths(directory: Path, seed: int) -> dict[str, Path]:
    """The tables of one instance: ``<study>/seed<k>/<table>.csv``.

    One directory per instance, so that one Slurm task per seed never appends
    to a file another task writes.
    """
    folder = directory / f"seed{seed}"
    return {
        key: folder / f"{key}.csv"
        for key in ("runs", "histories", "parameters", "landscape")
    }


LANDSCAPE_FIELDS = ["seed", "log10_rho", "log10_tau", "log10_work"]


def table_fields(table: str) -> list[str]:
    """The columns every row of ``table`` has when it was written completely."""
    return dict(
        runs=RUN_FIELDS,
        histories=HISTORY_FIELDS,
        parameters=PARAMETER_FIELDS,
        landscape=LANDSCAPE_FIELDS,
    )[table]


def complete(row: dict, table: str) -> bool:
    """Whether a row was written in full (an append cut short leaves fields out).

    ``csv.DictReader`` gives ``None`` for the fields of its header that a
    short line lacks; the key fields must be present, and a ``runs`` row must
    say whether it converged.  A table written before a column of
    ``LATER_FIELDS`` existed has no such column in its header (the key is
    absent, not ``None``): its rows are complete and read that column as
    unavailable.
    """
    later = LATER_FIELDS.get(table, ())
    for field in table_fields(table):
        if field in later and field not in row:
            continue
        if row.get(field) is None:
            return False
    if row.get("seed") in ("", None):
        return False
    if table in ("runs", "histories") and not row.get("label"):
        return False
    return table != "runs" or row["converged"] in ("True", "False")


def _rewrite(path: Path, table: str, rows: list[dict]) -> None:
    """Replace a table by ``rows`` atomically."""
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=table_fields(table), extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def repair(paths: dict[str, Path], seed: int) -> dict[str, int]:
    """Make the tables of one instance consistent before a resume; rows dropped.

    An interruption can cut an append short (any table) or fall between the
    appends of one unit of work: a run's history is written before its
    ``runs.csv`` row, which commits the run, and the landscape before the
    parameters row, which commits the setup.  So, in this order: incomplete
    rows go; histories of runs not in ``runs.csv`` go (the run is redone, and
    its old rows would join the new trajectory); the landscape goes if the
    parameters row is missing (it is recomputed).  Every file is rewritten
    atomically, and only if something changes.
    """
    dropped = {}
    for table, path in paths.items():
        if not path.exists():
            continue
        rows = _read(path)
        kept = [r for r in rows if complete(r, table)]
        if table == "histories":
            done = {
                (r["seed"], r["label"])
                for r in _read(paths["runs"])
                if complete(r, "runs")
            }
            kept = [r for r in kept if (r["seed"], r["label"]) in done]
        if table == "landscape":
            committed = any(
                complete(r, "parameters") for r in _read(paths["parameters"])
            )
            kept = kept if committed else []
        if len(kept) != len(rows):
            _rewrite(path, table, kept)
            dropped[table] = len(rows) - len(kept)
    return dropped


def committed_histories(directory: Path) -> list[dict]:
    """The history rows of the runs in ``runs.csv`` (one trajectory per run)."""
    committed = {(r["seed"], r["label"]) for r in read_tables(directory, "runs")}
    return [
        r
        for r in read_tables(directory, "histories")
        if (r.get("seed"), r.get("label")) in committed
    ]


def seed_settings(directory: Path, seed: int) -> Path:
    """The settings (and source hash) the tables of one instance were made with."""
    return directory / f"seed{seed}" / "settings.json"


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def read_tables(directory: Path, table: str) -> list[dict]:
    """``table`` (``runs``, ``histories``, ...) of every instance of a study.

    Every instance must carry the study's settings and source hash
    (``seed<k>/settings.json`` equal to ``settings.json``): tables of
    incompatible experiments are never aggregated together.
    """
    study = directory / "settings.json"
    expected = json.loads(study.read_text()) if study.exists() else None
    rows = []
    for path in sorted(directory.glob(f"seed*/{table}.csv")):
        own = path.parent / "settings.json"
        if (
            expected is None
            or not own.exists()
            or json.loads(own.read_text()) != expected
        ):
            raise SystemExit(
                f"{path.parent} was not made with the settings and sources of "
                f"{study}; refusing to aggregate incompatible experiments"
            )
        found = _read(path)
        kept = [r for r in found if complete(r, table)]
        if len(kept) < len(found):
            # An append cut short: the measurement is lost, not a result.
            print(
                f"warning: {len(found) - len(kept)} incomplete rows skipped in "
                f"{path} (an interrupted write; resume the study to redo them)",
                file=sys.stderr,
            )
        rows.extend(kept)
    return rows


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def main(argv: list[str] | None = None) -> Path:
    args = build_parser().parse_args(argv)
    budgets = dict(
        max_outer=args.max_outer,
        max_inner=args.max_inner,
        max_inner_per_outer=args.max_inner_per_outer,
        kkt_every=args.kkt_every,
        restart=args.restart,
        rank=args.rank,
    )
    if min(budgets.values()) < 1 or not args.time_limit > 0.0 or not args.eps > 0.0:
        raise SystemExit(
            f"budgets, cadence, time limit, and eps must be positive: {budgets}"
        )
    if not (os.environ.get("SLURM_JOB_ID") or args.allow_local):
        raise SystemExit(
            "these experiments compute inside a Slurm allocation; pass "
            "--allow-local on a workstation (never on a login node)"
        )
    spec = matrix_source(args)
    name = study_name(args, spec)
    directory = args.results_dir / name
    directory.mkdir(parents=True, exist_ok=True)
    settings_path = directory / "settings.json"
    settings = {
        key: (str(value) if isinstance(value, Path) else value)
        for key, value in vars(args).items()
        if key not in ("force", "allow_local", "results_dir", "seeds")
    }
    settings.update(
        matrix_source=spec,
        admissible_sigmas=admissible_sigmas(args),
        sigma_limit=heuristics.sigma_limit(args.theta),
        source_sha256=source_hash(),
    )
    # One study is one set of settings and sources, for all of its seeds:
    # --force reruns seeds of the same study, never changes the study.
    if settings_path.exists():
        if json.loads(settings_path.read_text()) != settings:
            raise SystemExit(
                f"{directory} holds a study with other settings or sources; "
                "use another --name (or delete the directory): --force only "
                "reruns seeds of an unchanged study"
            )
    else:
        # Tasks of one study (one per seed) may start together: write the
        # same content atomically.
        _write_json(settings_path, settings)
    if args.force:
        for seed in args.seeds:
            for path in seed_paths(directory, seed).values():
                path.unlink(missing_ok=True)
            seed_settings(directory, seed).unlink(missing_ok=True)
    for seed in args.seeds:
        paths = seed_paths(directory, seed)
        paths["runs"].parent.mkdir(exist_ok=True)
        # The provenance of this instance's tables, checked before aggregation.
        own = seed_settings(directory, seed)
        if own.exists() and json.loads(own.read_text()) != settings:
            raise SystemExit(f"{own.parent} holds results of other settings")
        if not own.exists():
            _write_json(own, settings)
        dropped = repair(paths, seed)
        if dropped:
            print(f"{name} seed={seed}: dropped interrupted rows {dropped}", flush=True)
        done = {(int(r["seed"]), r["label"]) for r in _read(paths["runs"])}
        stored = {int(r["seed"]): r for r in _read(paths["parameters"])}
        if seed in stored:
            pending_labels = {
                c["label"] for c in configurations(args, stored[seed])
            } - {label for s, label in done if s == seed}
            if not pending_labels:
                continue
            # One instance is timed in one environment: its stored calibration
            # and parameter-selection times, and its finished runs, would not
            # compare with runs timed here.
            here = timing_environment()
            if stored[seed].get("timing_environment") != here:
                raise SystemExit(
                    f"{name} seed={seed} was timed in another environment "
                    f"({stored[seed].get('timing_environment')!r}, here {here!r}); "
                    "rerun the whole seed in one environment with --force"
                )
        setup = Setup(args, seed, spec, stored.get(seed))
        if seed not in stored:
            row = dict(
                study=name,
                dataset=args.dataset,
                rows=setup.qp.m,
                cols=setup.qp.d,
                seed=seed,
                **setup.parameters,
            )
            axis, values = setup.landscape
            _append(
                paths["landscape"],
                LANDSCAPE_FIELDS,
                [
                    dict(
                        seed=seed,
                        log10_rho=axis[i],
                        log10_tau=axis[j],
                        log10_work=math.log10(values[i, j])
                        if 0.0 < values[i, j] < math.inf
                        else nan,
                    )
                    for i in range(len(axis))
                    for j in range(len(axis))
                ],
            )
            _append(paths["parameters"], PARAMETER_FIELDS, [row])
            stored[seed] = {k: str(v) for k, v in row.items()}
            p = setup.parameters
            print(
                f"{name} seed={seed}: oracle rho={p['oracle_rho']:.3g} "
                f"tau={p['oracle_tau']:.3g}, pilot rho={p['pilot_rho']:.3g} "
                f"tau={p['pilot_tau']:.3g}, sigma*={p['sigma_star']:.3g}, "
                f"s*={p['stride_best']}, all_oracle=({p['all_oracle_rho']:.3g}, "
                f"{p['all_oracle_tau']:.3g}, {p['all_oracle_sigma']:.3g}, "
                f"{p['all_oracle_stride']})",
                flush=True,
            )
        for config in configurations(args, stored[seed]):
            if (seed, config["label"]) in done:
                continue
            row, history = run_one(args, setup, name, config)
            # The history first: a run counts as done once it is in runs.csv.
            _append(paths["histories"], HISTORY_FIELDS, history)
            _append(paths["runs"], RUN_FIELDS, [row])
            print(
                f"{name} seed={seed} {config['label']}: {row['stopped_by']} after "
                f"{row.get('outer_iterations', '')} outer, "
                f"{row.get('inner_steps', '')} inner, "
                f"{float(row.get('seconds', nan)):.2f} s",
                flush=True,
            )
    return directory


if __name__ == "__main__":
    main()
