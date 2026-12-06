"""The parameter-selection phase of inexact OSQP, one change at a time.

In ``studies_v4`` choosing ``(rho, tau, sigma, s)`` beforehand costs about as
much as a run at the a priori values.  The phase has three steps: the norm
``||D||`` by Lanczos (it enters the contraction constants), a pilot run of
the method at the a priori values (the distance ``d_H`` of the ``(rho, tau)``
rule), and the calibration of the seconds of an inner iteration and of a
check (the stride).  One invocation is one study (a design, an inner solver)
and a list of seeds; on every instance it times each step in its variants
and the run at the parameters every selection below chooses:

| Variant | Option | Norm | Pilot | Calibration | Rule | Start |
| --- | --- | --- | --- | --- | --- | --- |
| ``baseline`` | | ARPACK, machine precision | ``--pilot-eps`` | 30 x 10 | joint | 0 |
| ``calibration_short`` | 1 | | | ``--short-calibration`` | | |
| ``calibration_none`` | 1 | | | none: ``c_test = c_in`` | | |
| ``norm_loose`` | 2 | ARPACK, ``--norm-tolerance``, inflated | | | | |
| ``pilot_loose`` | 3 | | ``--loose-pilot-eps`` | | | |
| ``warm_start`` | 4 | | | | | the pilot's pair |
| ``stride_alone`` | 5 | | none | | stride only | |
| ``norm_propack`` | 7 | PROPACK, ``--propack-maxiter`` | | | | |
| ``combined`` | 1, 2, 3 | loose | loose | short | | |
| ``combined_warm`` | 1, 2, 3, 4 | loose | loose | short | | the pilot's pair |

An empty cell is the baseline's.  The baseline is the selection of
``studies_v4`` with the pilot distance and the joint rule
(``osqp_selection.strategies.joint``).  ``warm_start`` keeps the baseline's
choice and starts the run from the pilot's primal-dual pair ``(x, y)``, the
state ``W = (x, A x - y / rho)`` (the embedding that sends a solution to the
fixed point for every ``rho``), instead of discarding it; the rules still
see the distance from zero.  ``combined_warm`` does the same to ``combined``:
its choice, and the run started from the pair of the pilot run it paid for,
the loose one (``rule_source``).

Option 6, amortizing the selection over problems with the same design: the
same design and response with ``lambda`` multiplied by each of
``--path-factors`` (``problem`` in the tables; 1 is the instance itself).
On each of those problems

| Variant | Selection charged | Parameters |
| --- | --- | --- |
| ``apriori`` | none | the a priori values |
| ``path_fresh`` | norm, calibration, a pilot run there, the rule | joint, there |
| ``path_reuse_setup`` | the pilot run there, the rule | the same |
| ``path_reuse_all`` | none | the baseline's of the instance itself |

``||D||`` and the two costs do not depend on ``lambda``, so
``path_reuse_setup`` reuses them; ``path_reuse_all`` also reuses the choice.

Timing.  Every step and every run is timed ``--repeats`` times, round after
round (each round: the steps, then the runs), and the tables keep every
timing.  The choices are those of the first round: later rounds time the
same computations again and choose nothing.  A run that did not converge or
took ``--repeat-below`` seconds or more is timed once.  The stopping rule,
the budgets, and the clock of a run are those of ``osqp_selection.run``
(the common KKT test at ``--eps``, setup-inclusive seconds).  No reference
solution is computed: nothing here needs one.

Outputs, per instance, in ``<results-dir>/<name>/seed<k>/``:
``components.csv`` (every timing of every step), ``runs.csv`` (every timing
of every run), ``variants.csv`` (per variant: the steps charged, the
parameters, the run; written last, so its presence marks a finished seed),
and ``settings.json`` beside them.  One task runs one seed in one process,
so all its times share one timing environment.

    uv run python -m osqp_ablation.run --allow-local --rows 6000 --cols 3000 \\
        --solver gmres_schur --seeds 0 --name small_gmres_schur

The flags are those of ``osqp_selection.run`` (same defaults; its grid and
group flags are unused here) and the ones added below.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import os
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as spla

from inexact_osqp import checks, drs, heuristics
from inexact_osqp import run as base
from inexact_osqp.qp import LassoQP
from osqp_selection import run as selection
from osqp_selection import strategies
from osqp_selection.strategies import Costs, Parameters
from studies.problems import Instance, _start

ROOT = Path(__file__).resolve().parent.parent
nan = float("nan")


@dataclass(frozen=True)
class Variant:
    """One selection: the steps it pays for, its rule, and where the run starts."""

    label: str
    option: str
    norm: str
    pilot: str  # "standard", "loose", or "" (no pilot run)
    calibration: str  # "full", "short", or "" (none: c_test = c_in)
    strategy: str = "joint"
    start: str = "zero"


VARIANTS = (
    Variant("baseline", "", "arpack", "standard", "full"),
    Variant("calibration_short", "1", "arpack", "standard", "short"),
    Variant("calibration_none", "1", "arpack", "standard", ""),
    Variant("norm_loose", "2", "arpack_loose", "standard", "full"),
    Variant("pilot_loose", "3", "arpack", "loose", "full"),
    Variant("warm_start", "4", "arpack", "standard", "full", start="pilot"),
    Variant("stride_alone", "5", "arpack", "", "full", strategy="stride_only"),
    Variant("norm_propack", "7", "propack", "standard", "full"),
    Variant("combined", "1+2+3", "arpack_loose", "loose", "short"),
    Variant(
        "combined_warm", "1+2+3+4", "arpack_loose", "loose", "short", start="pilot"
    ),
)
PATH_VARIANTS = ("path_fresh", "path_reuse_setup", "path_reuse_all")


def rule_source(variant: Variant) -> str:
    """The variant whose rule chooses the parameters of ``variant``.

    Itself, unless its run starts from the pilot's pair: the rules see the
    distance from zero, so such a variant makes the choice of the variant
    with the same steps and a run from zero.
    """
    if variant.start == "zero":
        return variant.label
    steps = (variant.norm, variant.pilot, variant.calibration, variant.strategy)
    for other in VARIANTS:
        same = (other.norm, other.pilot, other.calibration, other.strategy) == steps
        if same and other.start == "zero":
            return other.label
    raise ValueError(f"no variant makes the choice of {variant.label!r}")


KEY_FIELDS = ["study", "dataset", "rows", "cols", "seed", "solver"]
PROVENANCE_FIELDS = [
    "timing_environment",
    "hostname",
    "cpu_model",
    "slurm_job_id",
    "python",
    "numpy",
    "scipy",
]
COMPONENT_FIELDS = [
    *KEY_FIELDS,
    "kind",
    "name",
    "problem",
    "repeat",
    "seconds",
    "status",
    "value",
    "raw_value",
    "products",
    "outer_iterations",
    "inner_steps",
    "pilot_eps",
    "pilot_a",
    "pilot_b",
    "pilot_c",
    "pilot_e",
    "repetitions",
    "depth",
    "c_in",
    "c_test",
    *PROVENANCE_FIELDS,
]
RUN_FIELDS = [
    *KEY_FIELDS,
    "problem",
    "lam",
    "run",
    "repeat",
    "rho",
    "tau",
    "sigma",
    "stride",
    "theta",
    "start",
    "eps",
    "converged",
    "stopped_by",
    "seconds",
    "setup_seconds",
    "outer_iterations",
    "inner_steps",
    "checks",
    "products",
    "restarts",
    "kkt_tests",
    "tightenings",
    "dual_residual",
    "primal_residual",
    "repeat_identical",
    *PROVENANCE_FIELDS,
]
VARIANT_FIELDS = [
    *KEY_FIELDS,
    "problem",
    "lam",
    "variant",
    "option",
    "strategy",
    "start",
    "status",
    "norm",
    "norm_value",
    "pilot",
    "pilot_eps",
    "calibration",
    "c_in",
    "c_test",
    "rho",
    "tau",
    "sigma",
    "stride",
    "theta",
    "norm_seconds",
    "pilot_seconds",
    "calibration_seconds",
    "rule_seconds",
    "start_seconds",
    "selection_seconds",
    "predicted_cost",
    "run",
]
TABLES = dict(components=COMPONENT_FIELDS, runs=RUN_FIELDS, variants=VARIANT_FIELDS)


def source_hash() -> str:
    """SHA-256 of this runner and of everything of the project it runs.

    Not of ``summarize``, which computes nothing a run depends on.
    """
    digest = hashlib.sha256()
    paths = [Path(__file__).with_name("__init__.py"), Path(__file__).resolve()]
    for package in ("osqp_selection", "inexact_osqp"):
        paths += sorted((ROOT / package).glob("*.py"))
    paths += [ROOT / "studies" / "problems.py"]
    for path in paths:
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


# -- arguments ----------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = selection.build_parser()
    parser.description = "The parameter-selection phase of inexact OSQP, ablated."
    parser.set_defaults(results_dir=Path("results/osqp_ablation"))
    parser.add_argument(
        "--norm-tolerance",
        type=float,
        default=0.1,
        help="ARPACK's tolerance of the loose norm (option 2)",
    )
    parser.add_argument(
        "--norm-inflation",
        type=float,
        default=1.05,
        help="factor on the loose norm, which Lanczos returns from below",
    )
    parser.add_argument(
        "--propack-maxiter",
        type=int,
        default=1000,
        help="PROPACK's iteration limit (option 7; its default of 10 fails)",
    )
    parser.add_argument(
        "--loose-pilot-eps",
        type=float,
        default=1.0,
        help="tolerance of the loose pilot run (option 3)",
    )
    parser.add_argument(
        "--short-calibration",
        type=int,
        nargs=2,
        default=[5, 3],
        metavar=("REPETITIONS", "DEPTH"),
        help="the short calibration (option 1)",
    )
    parser.add_argument(
        "--path-factors",
        type=float,
        nargs="*",
        default=[10.0, 3.0, 0.3],
        help="multiples of lambda of the other problems on the design (option 6)",
    )
    return parser


def validate(args) -> None:
    positive = dict(
        max_outer=args.max_outer,
        max_inner=args.max_inner,
        max_inner_per_outer=args.max_inner_per_outer,
        kkt_every=args.kkt_every,
        restart=args.restart,
        repeats=args.repeats,
        apriori_stride=args.apriori_stride,
        calibration_repetitions=args.calibration_repetitions,
        short_calibration=min(args.short_calibration),
        propack_maxiter=args.propack_maxiter,
    )
    if min(positive.values()) < 1 or not args.time_limit > 0.0 or not args.eps > 0.0:
        raise SystemExit(
            f"budgets, cadence, repeats, time limit, and eps must be positive: "
            f"{positive}"
        )
    limit = heuristics.sigma_limit(args.theta)
    if not (0.0 < args.theta < 2.0 and 0.0 < args.apriori_sigma < limit):
        raise SystemExit(
            f"the a priori sigma must lie in (0, {limit:g}) at theta = {args.theta:g}"
        )
    if min(args.apriori_rho, args.apriori_tau) <= 0.0:
        raise SystemExit("rho and tau must be positive")
    if not (0.0 <= args.norm_tolerance < 1.0 and args.norm_inflation >= 1.0):
        raise SystemExit("the norm tolerance must be in [0, 1), the inflation >= 1")
    if not (args.pilot_eps > 0.0 and args.loose_pilot_eps > 0.0):
        raise SystemExit("the pilot tolerances must be positive")
    factors = args.path_factors
    if any(not f > 0.0 or f == 1.0 for f in factors) or len(set(factors)) != len(
        factors
    ):
        raise SystemExit("--path-factors must be distinct, positive, and not 1")


# -- the steps of the selection --------------------------------------------------


def singular_value(
    A, method: str, tolerance: float = 0.0, maxiter: int | None = None
) -> tuple[float, int]:
    """``sigma_max(A)`` by Lanczos and the number of products with ``A`` or ``A'``.

    ``arpack`` at tolerance 0 is ``studies.problems.Instance``'s computation
    (same operator, same fixed start vector), the norm of ``studies_v4``;
    ``propack`` is SciPy's other Lanczos bidiagonalization, from a fixed start
    of its own size.  A method that does not converge raises.
    """
    rows, cols = A.shape
    count = [0]

    def matvec(v):
        count[0] += 1
        return A @ np.ravel(v)

    def rmatvec(v):
        count[0] += 1
        return A.T @ np.ravel(v)

    operator = spla.LinearOperator(
        (rows, cols), matvec=matvec, rmatvec=rmatvec, dtype=float
    )
    if method == "arpack":
        value = spla.svds(
            operator,
            k=1,
            v0=_start(min(rows, cols)),
            tol=tolerance,
            return_singular_vectors=False,
        )
    elif method == "propack":
        value = spla.svds(
            operator,
            k=1,
            v0=_start(rows),
            tol=tolerance,
            maxiter=maxiter,
            solver="propack",
            return_singular_vectors=False,
        )
    else:
        raise ValueError(f"unknown method {method!r}")
    return float(value[0]), count[0]


def norm_steps(args) -> dict[str, dict]:
    """The variants of the norm step: method, tolerance, limit, inflation."""
    return dict(
        arpack=dict(method="arpack", tolerance=0.0, maxiter=None, inflation=1.0),
        arpack_loose=dict(
            method="arpack",
            tolerance=args.norm_tolerance,
            maxiter=None,
            inflation=args.norm_inflation,
        ),
        propack=dict(
            method="propack",
            tolerance=0.0,
            maxiter=args.propack_maxiter,
            inflation=1.0,
        ),
    )


@dataclass
class Pilot:
    """A pilot run: what ``inexact_osqp.run.pilot_distance`` returns, and its pair."""

    seconds: float
    status: str
    outer: int
    inner: int
    distance: heuristics.Distance
    x: np.ndarray
    y: np.ndarray
    Ax: np.ndarray


def pilot(qp: LassoQP, solver: str, args, eps: float) -> Pilot:
    """``inexact_osqp.run.pilot_distance`` at tolerance ``eps``, keeping the pair.

    The same run, the same products, and the same clock (the run, one product
    for ``y``, and the four numbers of the distance).
    """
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
        heuristics.delta_for(rho, tau, eps, eps),
        max_outer=args.max_outer,
        max_inner=args.max_inner,
        max_inner_per_outer=args.max_inner_per_outer,
        time_limit=args.time_limit,
    )
    Ax = qp.A(trace.x)
    y = trace.nu + rho * (Ax - trace.zbar)
    distance = heuristics.Distance.from_pair(qp, trace.x, y, "pilot")
    return Pilot(
        seconds=time.perf_counter() - started,
        status=trace.stopped_by,
        outer=len(trace.steps),
        inner=trace.inner_steps,
        distance=distance,
        x=trace.x,
        y=y,
        Ax=Ax,
    )


def start_from(found: Pilot, rho: float) -> tuple:
    """The state ``W = (x, A x - y / rho)`` and the inner iterate ``(x, y)``.

    A solution ``(x*, y*)`` maps to the fixed point ``W*`` of the method for
    every ``rho`` (``drs.Diagnostics``), so the pair of a run at one ``rho``
    starts a run at another.
    """
    return (found.x, found.Ax - found.y / rho, found.x, found.y)


@contextlib.contextmanager
def calibration_depth(depth: int):
    """``inexact_osqp.run.calibrate`` with ``depth`` inner iterations per sample."""
    previous = base.CALIBRATION_DEPTH
    base.CALIBRATION_DEPTH = depth
    try:
        yield
    finally:
        base.CALIBRATION_DEPTH = previous


def calibrate(qp: LassoQP, args, repetitions: int, depth: int) -> tuple[float, float]:
    """The two costs at the a priori pair from ``repetitions`` samples of ``depth``."""
    trial = argparse.Namespace(**{**vars(args), "calibration_repetitions": repetitions})
    with calibration_depth(depth):
        return base.calibrate(qp, trial, args.apriori_rho, args.apriori_tau)


# -- one run ---------------------------------------------------------------------


def timed_run(qp: LassoQP, args, seed: int, p: Parameters, start=None) -> dict:
    """One run to the common KKT test, as ``inexact_osqp.run.run_one`` times it."""
    trace = drs.solve(
        qp,
        args.solver,
        p.rho,
        p.tau,
        p.theta,
        p.sigma,
        p.stride,
        heuristics.delta_for(p.rho, p.tau, args.eps, args.eps),
        max_outer=args.max_outer,
        max_inner=args.max_inner,
        max_inner_per_outer=args.max_inner_per_outer,
        time_limit=args.time_limit,
        rank=args.rank,
        seed=seed,
        gate_eps=args.eps,
        restart=args.restart,
        kkt_every=args.kkt_every,
        start=start,
    )
    certificate = checks.certificate(qp, trace.x, trace.nu, trace.zbar, p.rho)
    return dict(
        rho=p.rho,
        tau=p.tau,
        sigma=p.sigma,
        stride=p.stride,
        theta=p.theta,
        eps=args.eps,
        converged=trace.converged,
        stopped_by=trace.stopped_by,
        seconds=trace.seconds,
        setup_seconds=trace.setup_seconds,
        outer_iterations=len(trace.steps),
        inner_steps=trace.inner_steps,
        checks=sum(trace.checks),
        products=trace.products,
        restarts=trace.restarts,
        kkt_tests=trace.kkt_tests,
        tightenings=trace.tightenings,
        dual_residual=certificate["dual_residual"],
        primal_residual=certificate["primal_residual"],
    )


COUNTS = ("converged", "outer_iterations", "inner_steps", "products", "checks")


def repeatable(first: dict, args) -> bool:
    return bool(first["converged"]) and first["seconds"] < args.repeat_below


# -- one instance ----------------------------------------------------------------


def run_seed(args, seed: int, spec: dict, name: str) -> dict[str, list[dict]]:
    """Every step and every run of one instance; the three tables."""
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
    D, b, lam = problem.A, problem.target, float(problem.regularization)
    solver, eps = args.solver, args.eps
    key = dict(
        study=name,
        dataset=args.dataset,
        rows=D.shape[0],
        cols=D.shape[1],
        seed=seed,
        solver=solver,
    )
    provenance = base.provenance()
    apriori = selection.apriori(args)
    problems = [1.0, *args.path_factors]
    short_repetitions, short_depth = args.short_calibration
    calibrations = dict(
        full=(args.calibration_repetitions, base.CALIBRATION_DEPTH),
        short=(short_repetitions, short_depth),
    )
    pilot_keys = [("standard", 1.0), ("loose", 1.0)]
    pilot_keys += [("standard", factor) for factor in args.path_factors]
    pilot_eps = dict(standard=args.pilot_eps, loose=args.loose_pilot_eps)

    components: list[dict] = []
    runs: list[dict] = []
    norms: dict[str, float] = {}
    pilots: dict[tuple[str, float], Pilot] = {}
    costs: dict[str, Costs] = {"": Costs(1.0, 1.0)}
    run_qp: dict[float, LassoQP] = {}
    rule_qp: dict[str, LassoQP] = {}
    chosen: dict[tuple[str, float], Parameters] = {}
    rules: list[tuple[str, float, object]] = []
    plan: dict[str, dict] = {}  # run id -> problem, parameters, start
    assigned: dict[tuple[str, float], str] = {}  # (variant, problem) -> run id
    skipped: dict[str, str] = {}
    first: dict[str, dict] = {}
    start_seconds: dict[str, float] = {}  # run id -> seconds to form its start

    def component(kind: str, label: str, factor: float, repeat: int, **values):
        components.append(
            dict(key, kind=kind, name=label, problem=factor, repeat=repeat, **values)
            | provenance
        )

    def plan_run(
        label: str, factor: float, p: Parameters, start: str = "zero", pair: str = ""
    ):
        """``pair``: the pilot run whose pair starts the run (``start == "pilot"``)."""
        pair = pair if start == "pilot" else ""
        signature = (factor, p.rho, p.tau, p.sigma, p.stride, p.theta, start, pair)
        for identifier, entry in plan.items():
            if entry["signature"] == signature:
                assigned[(label, factor)] = identifier
                return
        identifier = f"{label}@{factor:g}"
        plan[identifier] = dict(
            signature=signature, problem=factor, parameters=p, start=start, pair=pair
        )
        assigned[(label, factor)] = identifier

    for repeat in range(args.repeats):
        # -- the norm -----------------------------------------------------------
        for label, step in norm_steps(args).items():
            began = time.perf_counter()
            try:
                raw, products = singular_value(
                    D, step["method"], step["tolerance"], step["maxiter"]
                )
                status = "ok"
            except (np.linalg.LinAlgError, RuntimeError) as error:
                raw, products, status = nan, "", f"failed: {error}"
            seconds = time.perf_counter() - began
            value = raw * step["inflation"]
            component(
                "norm",
                label,
                1.0,
                repeat,
                seconds=seconds,
                status=status,
                value=value,
                raw_value=raw,
                products=products,
            )
            if repeat == 0 and status == "ok":
                norms[label] = value
        if repeat == 0:
            if "arpack" not in norms:
                raise SystemExit(f"seed {seed}: the norm of the design failed")
            for factor in problems:
                run_qp[factor] = LassoQP(D, b, lam * factor, norm_D=norms["arpack"])
            rule_qp["arpack"] = run_qp[1.0]
            for label, value in norms.items():
                if label != "arpack":
                    rule_qp[label] = LassoQP(D, b, lam, norm_D=value)
        # -- the pilot runs -----------------------------------------------------
        for label, factor in pilot_keys:
            found = pilot(run_qp[factor], solver, args, pilot_eps[label])
            distance = found.distance
            component(
                "pilot",
                label,
                factor,
                repeat,
                seconds=found.seconds,
                status=found.status,
                outer_iterations=found.outer,
                inner_steps=found.inner,
                pilot_eps=pilot_eps[label],
                pilot_a=distance.a,
                pilot_b=distance.b,
                pilot_c=distance.c,
                pilot_e=distance.e,
            )
            if repeat == 0:
                pilots[(label, factor)] = found
        # -- the calibration ----------------------------------------------------
        for label, (repetitions, depth) in calibrations.items():
            began = time.perf_counter()
            c_in, c_test = calibrate(run_qp[1.0], args, repetitions, depth)
            component(
                "calibration",
                label,
                1.0,
                repeat,
                seconds=time.perf_counter() - began,
                status="ok",
                repetitions=repetitions,
                depth=depth,
                c_in=c_in,
                c_test=c_test,
            )
            if repeat == 0:
                costs[label] = Costs(c_in, c_test)
        # -- the rules ----------------------------------------------------------
        if repeat == 0:
            for v in VARIANTS:
                if v.norm not in norms:
                    skipped[v.label] = f"the norm step {v.norm} failed"
                    continue
                if v.start == "pilot":
                    continue  # the choice of its rule's source, taken below
                qp = rule_qp[v.norm]
                if v.strategy == "stride_only":
                    rule = (strategies.stride_only, qp, solver, apriori)
                    rule += (costs[v.calibration],)
                else:
                    distance = pilots[(v.pilot, 1.0)].distance
                    rule = (strategies.joint, qp, solver, apriori, eps, distance)
                    rule += (costs[v.calibration],)
                rules.append((v.label, 1.0, rule))
            for factor in args.path_factors:
                distance = pilots[("standard", factor)].distance
                rule = (strategies.joint, run_qp[factor], solver, apriori, eps)
                rule += (distance, costs["full"])
                rules.append(("path_fresh", factor, rule))
        for label, factor, (function, *arguments) in rules:
            began = time.perf_counter()
            value = function(*arguments)
            component(
                "rule",
                label,
                factor,
                repeat,
                seconds=time.perf_counter() - began,
                status="ok",
            )
            if repeat == 0:
                chosen[(label, factor)] = value
        # -- the runs -----------------------------------------------------------
        if repeat == 0:
            for factor in problems:
                plan_run("apriori", factor, apriori)
            for v in VARIANTS:
                if v.label in skipped:
                    continue
                chosen[(v.label, 1.0)] = chosen[(rule_source(v), 1.0)]
                plan_run(v.label, 1.0, chosen[(v.label, 1.0)], v.start, v.pilot)
            for factor in args.path_factors:
                chosen[("path_reuse_setup", factor)] = chosen[("path_fresh", factor)]
                chosen[("path_reuse_all", factor)] = chosen[("baseline", 1.0)]
                for label in PATH_VARIANTS:
                    plan_run(label, factor, chosen[(label, factor)])
        for identifier, entry in plan.items():
            if repeat > 0 and not repeatable(first[identifier], args):
                continue
            p, start = entry["parameters"], None
            if entry["start"] == "pilot":
                began = time.perf_counter()
                start = start_from(pilots[(entry["pair"], 1.0)], p.rho)
                elapsed = time.perf_counter() - began
                if repeat == 0:
                    start_seconds[identifier] = elapsed
            qp = run_qp[entry["problem"]]
            row = timed_run(qp, args, seed, p, start)
            first.setdefault(identifier, row)
            row = dict(
                key,
                problem=entry["problem"],
                lam=qp.lam,
                run=identifier,
                repeat=repeat,
                start=entry["start"],
                repeat_identical=all(row[c] == first[identifier][c] for c in COUNTS),
                **row,
            )
            runs.append(row | provenance)
            print(
                f"seed {seed} round {repeat} {identifier}: {row['stopped_by']} in "
                f"{row['seconds']:.2f} s, {row['outer_iterations']} outer, "
                f"{row['inner_steps']} inner",
                flush=True,
            )

    def median(kind: str, label: str, factor: float = 1.0) -> float:
        values = [
            row["seconds"]
            for row in components
            if (row["kind"], row["name"], row["problem"]) == (kind, label, factor)
        ]
        return statistics.median(values) if values else 0.0

    def predicted(factor: float, p: Parameters) -> float:
        bound = strategies.predicted(
            run_qp[factor],
            solver,
            p,
            eps,
            pilots[("standard", factor)].distance,
            costs["full"],
        )
        return bound["cost"]

    def variant_row(label, factor, option, strategy, start, steps: dict, **extra):
        p = chosen.get((label, factor), apriori)
        seconds = dict(
            norm_seconds=median("norm", steps["norm"]) if steps.get("norm") else 0.0,
            pilot_seconds=(
                median("pilot", steps["pilot"], factor) if steps.get("pilot") else 0.0
            ),
            calibration_seconds=(
                median("calibration", steps["calibration"])
                if steps.get("calibration")
                else 0.0
            ),
            rule_seconds=(
                median("rule", steps["rule"], factor) if steps.get("rule") else 0.0
            ),
            start_seconds=start_seconds.get(assigned[(label, factor)], 0.0),
        )
        calibration = steps.get("calibration", "")
        return dict(
            key,
            problem=factor,
            lam=run_qp[factor].lam,
            variant=label,
            option=option,
            strategy=strategy,
            start=start,
            status="ok",
            norm=steps.get("norm", ""),
            norm_value=norms.get(steps.get("norm", ""), ""),
            pilot=steps.get("pilot", ""),
            pilot_eps=pilot_eps.get(steps.get("pilot", ""), ""),
            calibration=calibration,
            c_in=costs[calibration].c_in if calibration else "",
            c_test=costs[calibration].c_test if calibration else "",
            rho=p.rho,
            tau=p.tau,
            sigma=p.sigma,
            stride=p.stride,
            theta=p.theta,
            **seconds,
            selection_seconds=sum(seconds.values()),
            predicted_cost=predicted(factor, p) if start == "zero" else "",
            run=assigned[(label, factor)],
            **extra,
        )

    variants = []
    for factor in problems:
        variants.append(variant_row("apriori", factor, "", "apriori", "zero", {}))
    for v in VARIANTS:
        if v.label in skipped:
            variants.append(
                dict(
                    key,
                    problem=1.0,
                    lam=lam,
                    variant=v.label,
                    option=v.option,
                    strategy=v.strategy,
                    start=v.start,
                    status=skipped[v.label],
                )
            )
            continue
        steps = dict(norm=v.norm, pilot=v.pilot, calibration=v.calibration)
        steps["rule"] = rule_source(v)
        variants.append(variant_row(v.label, 1.0, v.option, v.strategy, v.start, steps))
    for factor in args.path_factors:
        fresh = dict(
            norm="arpack", pilot="standard", calibration="full", rule="path_fresh"
        )
        reuse = dict(pilot="standard", rule="path_fresh")
        for label, steps in zip(PATH_VARIANTS, (fresh, reuse, {}), strict=True):
            variants.append(variant_row(label, factor, "6", "joint", "zero", steps))
    return dict(components=components, runs=runs, variants=variants)


# -- files -----------------------------------------------------------------------


def _write(path: Path, fields: list[str], rows: list[dict]) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def seed_paths(directory: Path, seed: int) -> dict[str, Path]:
    folder = directory / f"seed{seed}"
    return {table: folder / f"{table}.csv" for table in TABLES}


def read_tables(directory: Path, table: str) -> list[dict]:
    """The rows of ``table`` of every finished seed of a study."""
    rows = []
    for folder in sorted(directory.glob("seed*"), key=lambda f: int(f.name[4:])):
        if not (folder / "variants.csv").exists():
            continue
        with (folder / f"{table}.csv").open(newline="") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def main(argv: list[str] | None = None) -> Path:
    args = build_parser().parse_args(argv)
    validate(args)
    if not (os.environ.get("SLURM_JOB_ID") or args.allow_local):
        raise SystemExit(
            "these experiments compute inside a Slurm allocation; pass "
            "--allow-local on a workstation (never on a login node)"
        )
    spec = base.matrix_source(args)
    name = selection.study_name(args, spec)
    directory = args.results_dir / name
    directory.mkdir(parents=True, exist_ok=True)
    unused = ("seeds", "force", "allow_local", "results_dir", "groups")
    unused += ("grid_rhos", "grid_taus", "osqp_rho", "osqp_tau", "history_rows")
    settings = {
        key: (str(value) if isinstance(value, Path) else value)
        for key, value in vars(args).items()
        if key not in unused
    }
    settings.update(matrix_source=spec, source_sha256=source_hash())
    settings_path = directory / "settings.json"
    if settings_path.exists():
        stored = json.loads(settings_path.read_text())
        if stored != settings:
            changed = sorted(
                k
                for k in set(stored) | set(settings)
                if stored.get(k) != settings.get(k)
            )
            raise SystemExit(
                f"{settings_path} was written with other settings or sources "
                f"({', '.join(changed)}); use another --name or --results-dir"
            )
    else:
        settings_path.write_text(json.dumps(settings, indent=2, sort_keys=True) + "\n")
    method = selection.method_args(args)
    for seed in args.seeds:
        paths = seed_paths(directory, seed)
        if paths["variants"].exists() and not args.force:
            print(f"seed {seed}: finished, skipped (--force recomputes it)")
            continue
        paths["variants"].parent.mkdir(parents=True, exist_ok=True)
        paths["variants"].unlink(missing_ok=True)
        tables = run_seed(method, seed, spec, name)
        for table in ("components", "runs", "variants"):
            _write(paths[table], TABLES[table], tables[table])
        print(f"seed {seed}: {len(tables['runs'])} timings in {paths['runs'].parent}")
    return directory


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
