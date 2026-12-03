"""Parameter selection for inexact OSQP on the LASSO of the earlier studies.

One invocation is one study: a LASSO design (default: the ``random_normal``
design of ``studies_v1``, ``studies_v2``, and ``inexact_osqp_v2``, 100,000 by
50,000), an inner solver with verified contraction constants, the tolerance
``eps``, and a list of seeds (instances).  On every instance the method of
``inexact_osqp`` (the reordered relaxed Douglas-Rachford method with an
inexact KKT solve) runs with its parameters chosen in each of these ways:

| Label (group) | ``(rho, tau)`` | ``sigma`` | ``s`` | ``theta`` |
| --- | --- | --- | --- | --- |
| ``exact`` (``exact``) | a priori | near-exact solve | 1 | fixed |
| ``exact_osqp`` (``exact``) | OSQP's defaults | near-exact solve | 1 | fixed |
| ``apriori`` (``apriori``) | a priori | a priori | a priori | fixed |
| ``apriori_osqp`` (``apriori``) | OSQP's defaults | a priori | a priori | fixed |
| ``grid_rho<r>_tau<t>`` (``grid``) | the grid | a priori | a priori | fixed |
| ``rho_tau_<d>`` (``single``) | the paper's rule | a priori | a priori | fixed |
| ``sigma_only`` (``single``) | a priori | ``sigma*`` | a priori | fixed |
| ``stride_only`` (``single``) | a priori | a priori | ``s*`` | fixed |
| ``separate_<d>`` (``separate``) | the rule | ``sigma*`` next | ``s*`` last | fixed |
| ``alternating_<d>`` (``alternating``) | the rules to a fixed point | | | fixed |
| ``joint_<d>`` (``joint``) | one optimization of all three | | | fixed |
| ``joint_theta_<d>`` (``theta``) | one optimization of all four | | | chosen |

*A priori* values use nothing of the instance: ``--apriori-rho``,
``--apriori-tau`` (1 and 1), ``--apriori-sigma`` (0.1), ``--apriori-stride``
(1); ``theta`` is fixed at ``--theta`` (1.6, OSQP's relaxation) unless chosen;
*OSQP's defaults* are
``--osqp-rho`` and ``--osqp-tau`` (0.1 and ``1e-6``, OSQP's ``rho`` and
``sigma``).  The rules and the strategies are those of ``strategies``.  A
strategy that chooses ``(rho, tau)`` needs the initial distance ``d_H``:
``<d>`` is ``oracle`` (from the reference solution, not charged) or ``pilot``
(from a run of the method at the a priori values to ``--pilot-eps``, charged).
The strategies that choose the stride need the costs ``c_in`` of an inner
iteration and ``c_test`` of a check, timed once per instance at the a priori
pair (``--calibration-repetitions``, charged), so that every strategy of an
instance sees the same distance and the same costs and they differ in the
optimization alone.

The stopping rule, the common KKT test, the budgets, and the clocks are those
of ``inexact_osqp.run`` (its ``run_one`` runs every configuration here):
``seconds`` is setup-inclusive algorithm time, ``heuristic_seconds`` the time
of every parameter a rule computed for the run (``configurations``), and
``total_seconds`` their sum.  A run over its budget is censored, never
dropped.

Repeats.  Wall-clock differences between good choices are small, so every
run but the grid's is timed ``--repeats`` times, round after round (every
configuration once, then every configuration again), and a run that did not
converge or took ``--repeat-below`` seconds or more is timed once.  Each
timing is a row of ``runs.csv`` (``repeat``); the method is deterministic, so
the counts of a repeat must equal the first run's (``repeat_identical``).
The rounds come first and the grid last, so the strategies of an instance
are timed minutes apart.  The untimed replay behind the theory checks runs
once, with the first timing, and not for the grid or OSQP's default pair
(runs that can last to the time limit).

Outputs, per instance, in ``<results-dir>/<name>/seed<k>/``:
``parameters.csv`` (the reference, the a priori values, the distance and
cost estimates, and every strategy's choice with its selection time and its
predicted work and cost), ``landscape.csv`` (the predicted ``log10 W`` over
``(rho, tau)`` at the a priori ``sigma`` and stride), ``runs.csv``,
``histories.csv`` (first timing only), and ``settings.json``.  One Slurm task
runs one seed, on one node, so every time of an instance shares one timing
environment; an interrupted task resumes, in the same environment only.

    uv run python -m osqp_selection.run --allow-local --rows 6000 --cols 3000 \\
        --solver gmres_schur --seeds 0 --name small_gmres_schur
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

from inexact_osqp import heuristics, solvers
from inexact_osqp import run as base

from . import strategies
from .strategies import Costs, Parameters

ROOT = Path(__file__).resolve().parent.parent
GROUPS = (
    "exact",
    "apriori",
    "single",
    "separate",
    "alternating",
    "joint",
    "theta",
    "grid",
)
SOURCES = ("oracle", "pilot")
# Strategies that choose (rho, tau), so need a distance, and their groups.
WITH_DISTANCE = (
    ("rho_tau", "single"),
    ("separate", "separate"),
    ("alternating", "alternating"),
    ("joint", "joint"),
    ("joint_theta", "theta"),
)
# Every label whose parameters a rule chooses (stored in parameters.csv).
SELECTED = ("sigma_only", "stride_only") + tuple(
    f"{strategy}_{source}" for strategy, _ in WITH_DISTANCE for source in SOURCES
)
CHOICE_FIELDS = ("rho", "tau", "sigma", "stride", "theta", "seconds", "work", "cost")
# What a repeat must reproduce of the first timing (the method is deterministic).
COUNTS = ("outer_iterations", "inner_steps", "checks", "products")
nan = float("nan")

RUN_FIELDS = base.RUN_FIELDS + [
    "repeat",
    "strategy",
    "source",
    "repeat_identical",
    "predicted_outer",
    "predicted_cost",
]
HISTORY_FIELDS = base.HISTORY_FIELDS
LANDSCAPE_FIELDS = base.LANDSCAPE_FIELDS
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
    "theta",
    "apriori_rho",
    "apriori_tau",
    "apriori_sigma",
    "apriori_stride",
    "apriori_alpha",
    "apriori_c0",
    "apriori_kappa",
    "apriori_work",
    "apriori_cost",
    "pilot_seconds",
    "pilot_status",
    "pilot_outer",
    "pilot_inner",
    "pilot_a",
    "pilot_b",
    "pilot_c",
    "pilot_e",
    "c_in",
    "c_test",
    "calibration_seconds",
    *[f"{label}_{field}" for label in SELECTED for field in CHOICE_FIELDS],
    "alternating_oracle_rounds",
    "alternating_pilot_rounds",
]
TABLES = dict(
    runs=RUN_FIELDS,
    histories=HISTORY_FIELDS,
    parameters=PARAMETER_FIELDS,
    landscape=LANDSCAPE_FIELDS,
)


def source_hash() -> str:
    """SHA-256 of this package and of everything of the project it runs.

    ``inexact_osqp`` (the method, its solvers, and the rules) and
    ``studies/problems.py`` (the LASSO; it imports the sealed engine
    ``releases/regression_v9``, checksummed in its own release).
    """
    digest = hashlib.sha256()
    paths = sorted(Path(__file__).parent.glob("*.py"))
    paths += sorted((ROOT / "inexact_osqp").glob("*.py"))
    paths += [ROOT / "studies" / "problems.py"]
    for path in paths:
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


# -- arguments ----------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Parameter selection for inexact OSQP on the LASSO.",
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
    parser.add_argument(
        "--solver",
        choices=solvers.WITH_CONSTANTS,
        default="gmres_schur",
        help="inner solver (the rules need its contraction constants)",
    )
    parser.add_argument("--restart", type=int, default=solvers.RESTART)
    parser.add_argument(
        "--kkt-every",
        type=int,
        default=25,
        help="cadence of the common KKT test, in accepted pairs",
    )
    parser.add_argument(
        "--theta", type=float, default=1.6, help="a priori relaxation (OSQP's alpha)"
    )
    parser.add_argument(
        "--eps", type=float, default=1e-8, help="eps_h = eps_p of the stopping rule"
    )
    parser.add_argument("--apriori-rho", type=float, default=1.0)
    parser.add_argument("--apriori-tau", type=float, default=1.0)
    parser.add_argument("--apriori-sigma", type=float, default=0.1)
    parser.add_argument("--apriori-stride", type=int, default=1)
    parser.add_argument("--osqp-rho", type=float, default=0.1, help="OSQP's rho")
    parser.add_argument("--osqp-tau", type=float, default=1e-6, help="OSQP's sigma")
    parser.add_argument(
        "--grid-rhos", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0, 100.0]
    )
    parser.add_argument(
        "--grid-taus", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0, 100.0]
    )
    parser.add_argument("--near-exact-tolerance", type=float, default=1e-12)
    parser.add_argument("--pilot-eps", type=float, default=1e-2)
    parser.add_argument("--calibration-repetitions", type=int, default=30)
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS))
    parser.add_argument(
        "--repeats", type=int, default=3, help="timings of every run but the grid's"
    )
    parser.add_argument(
        "--repeat-below",
        type=float,
        default=120.0,
        help="a run is timed again only if it converged in fewer seconds",
    )
    parser.add_argument("--max-outer", type=int, default=50_000)
    parser.add_argument("--max-inner", type=int, default=1_000_000)
    parser.add_argument("--max-inner-per-outer", type=int, default=100_000)
    parser.add_argument(
        "--time-limit", type=float, default=600.0, help="seconds per run"
    )
    parser.add_argument("--history-rows", type=int, default=400)
    parser.add_argument(
        "--results-dir", type=Path, default=Path("results/osqp_selection")
    )
    parser.add_argument("--name", default=None, help="study name (default: derived)")
    parser.add_argument("--force", action="store_true", help="recompute the seeds")
    parser.add_argument(
        "--allow-local",
        action="store_true",
        help="compute outside a Slurm allocation (workstations, never login nodes)",
    )
    return parser


def study_name(args, spec: dict) -> str:
    if args.name:
        return args.name
    size = f"{spec.get('rows', 'native')}x{spec.get('cols', 'native')}"
    return f"lasso_{args.dataset}_{size}_{args.solver}"


def method_args(args, **changes) -> argparse.Namespace:
    """``args`` as ``inexact_osqp.run`` reads them.

    Its pilot run and its ``(rho, tau)`` rule are made at ``grid_sigma`` and
    the pair ``(pilot_rho, pilot_tau)``: here the a priori values.  ``rank``
    is the Nystrom sketch rank, unused by the solvers with constants.
    """
    values = dict(vars(args))
    values.update(
        grid_sigma=args.apriori_sigma,
        pilot_rho=args.apriori_rho,
        pilot_tau=args.apriori_tau,
        rank=128,
        diagnostics="none",
    )
    values.update(changes)
    return argparse.Namespace(**values)


def apriori(args) -> Parameters:
    return Parameters(
        args.apriori_rho,
        args.apriori_tau,
        args.apriori_sigma,
        args.apriori_stride,
        args.theta,
    )


# -- one instance ----------------------------------------------------------------


class Setup(base.Setup):
    """The instance, its QP, the validated reference, and every strategy's choice.

    ``inexact_osqp.run.Setup`` builds the instance and validates the
    reference; only the choices differ.  ``args`` is ``method_args(...)``.
    """

    def _choose(self) -> None:
        args, qp, p = self.args, self.qp, self.parameters
        solver, eps = args.solver, args.eps
        start = apriori(args)
        alpha, c0 = solvers.constants(qp, solver, start.rho, start.tau)
        p.update(
            theta=start.theta,
            apriori_rho=start.rho,
            apriori_tau=start.tau,
            apriori_sigma=start.sigma,
            apriori_stride=start.stride,
            apriori_alpha=alpha,
            apriori_c0=c0,
            apriori_kappa=solvers.schur_condition(qp, start.rho, start.tau),
        )
        # What a user can measure before the run: the distance from a pilot
        # run of the method at the a priori values, and the two costs there.
        pilot = base.pilot_distance(qp, solver, args)
        p.update(pilot)
        distances = dict(
            oracle=self.oracle,
            pilot=heuristics.Distance(
                pilot["pilot_a"],
                pilot["pilot_b"],
                pilot["pilot_c"],
                pilot["pilot_e"],
                "pilot",
            ),
        )
        started = time.perf_counter()
        c_in, c_test = base.calibrate(qp, args, start.rho, start.tau)
        p.update(
            c_in=c_in, c_test=c_test, calibration_seconds=time.perf_counter() - started
        )
        costs = Costs(c_in, c_test)
        own = strategies.predicted(qp, solver, start, eps, self.oracle, costs)
        p.update(apriori_work=own["work"], apriori_cost=own["cost"])

        def record(label: str, chosen: Parameters, seconds: float, distance) -> None:
            bound = strategies.predicted(qp, solver, chosen, eps, distance, costs)
            p.update(
                {
                    f"{label}_rho": chosen.rho,
                    f"{label}_tau": chosen.tau,
                    f"{label}_sigma": chosen.sigma,
                    f"{label}_stride": chosen.stride,
                    f"{label}_theta": chosen.theta,
                    f"{label}_seconds": seconds,
                    f"{label}_work": bound["work"],
                    f"{label}_cost": bound["cost"],
                }
            )

        def timed(function, *arguments):
            began = time.perf_counter()
            value = function(*arguments)
            return value, time.perf_counter() - began

        chosen, seconds = timed(strategies.sigma_only, qp, solver, start)
        record("sigma_only", chosen, seconds, self.oracle)
        chosen, seconds = timed(strategies.stride_only, qp, solver, start, costs)
        record("stride_only", chosen, seconds, self.oracle)
        for source, distance in distances.items():
            common = (qp, solver, start, eps, distance)
            (chosen, axis, values), seconds = timed(strategies.rho_tau, *common)
            record(f"rho_tau_{source}", chosen, seconds, distance)
            if source == "oracle":
                self.landscape = (axis, values)
            chosen, seconds = timed(strategies.separate, *common, costs)
            record(f"separate_{source}", chosen, seconds, distance)
            (chosen, rounds), seconds = timed(strategies.alternating, *common, costs)
            record(f"alternating_{source}", chosen, seconds, distance)
            p[f"alternating_{source}_rounds"] = rounds
            chosen, seconds = timed(strategies.joint, *common, costs)
            record(f"joint_{source}", chosen, seconds, distance)
            chosen, seconds = timed(strategies.joint, *common, costs, True)
            record(f"joint_theta_{source}", chosen, seconds, distance)


def stored_choice(p: dict, label: str) -> Parameters:
    return Parameters(
        float(p[f"{label}_rho"]),
        float(p[f"{label}_tau"]),
        float(p[f"{label}_sigma"]),
        int(float(p[f"{label}_stride"])),
        float(p[f"{label}_theta"]),
    )


def configurations(args, p: dict) -> list[dict]:
    """The runs of one instance: the strategies first, then the grid.

    ``heuristic_seconds`` charges a run the time of every quantity a rule
    used to choose its parameters: ``||D||`` by Lanczos
    (``smoothness_seconds``; the contraction constants need it), the pilot
    run for a pilot distance, the calibration of ``c_in`` and ``c_test`` for
    every rule that chooses a stride, and the rule's own computation
    (``<label>_seconds``).  A priori values, OSQP's defaults, and the grid
    cost nothing.  The reference solution behind the *oracle* distance is not
    charged: those rows isolate the rule, and the pilot rows are what a user
    would get.

    The two runs at OSQP's default pair come last among the strategies and
    are not replayed (``replay``), nor is the grid: a run that lasts to the
    time limit would be repeated with an exact solve per outer iteration.
    """
    start = apriori(args)
    norm = float(p["smoothness_seconds"])
    calibration = float(p["calibration_seconds"])
    pilot = float(p["pilot_seconds"])

    def config(label, group, strategy, chosen: Parameters, **extra):
        values = dict(
            label=label,
            group=group,
            strategy=strategy,
            source="",
            rho=chosen.rho,
            tau=chosen.tau,
            sigma=chosen.sigma,
            stride=chosen.stride,
            theta=chosen.theta,
            heuristic_seconds=0.0,
            replay=True,
        )
        values.update(extra)
        return values

    osqp = Parameters(
        args.osqp_rho, args.osqp_tau, start.sigma, start.stride, start.theta
    )
    configs = []
    if "exact" in args.groups:
        configs.append(
            config("exact", "exact", "exact", start, sigma=0.0, stride=1, exact=True)
        )
    if "apriori" in args.groups:
        configs.append(config("apriori", "apriori", "apriori", start))
    if "single" in args.groups:
        configs.append(
            config(
                "sigma_only",
                "single",
                "sigma_only",
                stored_choice(p, "sigma_only"),
                heuristic_seconds=norm + float(p["sigma_only_seconds"]),
            )
        )
        configs.append(
            config(
                "stride_only",
                "single",
                "stride_only",
                stored_choice(p, "stride_only"),
                heuristic_seconds=norm + calibration + float(p["stride_only_seconds"]),
            )
        )
    for strategy, group in WITH_DISTANCE:
        if group not in args.groups:
            continue
        for source in SOURCES:
            label = f"{strategy}_{source}"
            charge = norm + float(p[f"{label}_seconds"])
            if source == "pilot":
                charge += pilot
            if strategy != "rho_tau":
                charge += calibration
            configs.append(
                config(
                    label,
                    group,
                    strategy,
                    stored_choice(p, label),
                    source=source,
                    heuristic_seconds=charge,
                )
            )
    if "exact" in args.groups:
        configs.append(
            config(
                "exact_osqp",
                "exact",
                "exact",
                osqp,
                sigma=0.0,
                stride=1,
                exact=True,
                replay=False,
            )
        )
    if "apriori" in args.groups:
        configs.append(config("apriori_osqp", "apriori", "apriori", osqp, replay=False))
    if "grid" in args.groups:
        for rho in args.grid_rhos:
            for tau in args.grid_taus:
                configs.append(
                    config(
                        f"grid_rho{rho:g}_tau{tau:g}",
                        "grid",
                        "grid",
                        Parameters(rho, tau, start.sigma, start.stride, start.theta),
                        replay=False,
                    )
                )
    return configs


def repeatable(first: dict | None, args) -> bool:
    """Whether a run is timed again: it converged, and quickly."""
    if first is None or str(first.get("converged")) != "True":
        return False
    try:
        return float(first["seconds"]) < args.repeat_below
    except (KeyError, TypeError, ValueError):
        return False


def schedule(args, configs: list[dict], first: dict) -> list[tuple[dict, int]]:
    """The timings still to make, in order, given the first timings in ``first``.

    Round after round over the strategies (every configuration once, then
    the repeatable ones again), then the grid, once.  ``first`` maps a label
    to the row of its first timing; a label not in it comes before its
    repeats can be decided, so the caller reschedules as rows arrive.
    """
    strategies_, grid = [], []
    for config in configs:
        (grid if config["group"] == "grid" else strategies_).append(config)
    order = [(config, 0) for config in strategies_]
    for repeat in range(1, args.repeats):
        order += [
            (config, repeat)
            for config in strategies_
            if config["label"] not in first or repeatable(first[config["label"]], args)
        ]
    return order + [(config, 0) for config in grid]


def run_config(args, setup: Setup, name: str, config: dict, repeat: int, first):
    """One timing of one configuration: its ``runs.csv`` row and history.

    ``inexact_osqp.run.run_one`` at the configuration's ``theta``; the
    untimed replay behind the theory checks only with the first timing.
    """
    replay = config["replay"] and repeat == 0
    arguments = method_args(
        args, theta=config["theta"], diagnostics="all" if replay else "none"
    )
    row, history = base.run_one(arguments, setup, name, config)
    p = setup.parameters
    identical = ""
    if repeat and first is not None:
        identical = all(float(row[k]) == float(first[k]) for k in COUNTS)
    bound = dict(outer=nan, cost=nan)
    if not config.get("exact"):
        bound = strategies.predicted(
            setup.qp,
            args.solver,
            Parameters(
                config["rho"],
                config["tau"],
                config["sigma"],
                int(config["stride"]),
                config["theta"],
            ),
            args.eps,
            setup.oracle,
            Costs(float(p["c_in"]), float(p["c_test"])),
        )
    row.update(
        repeat=repeat,
        strategy=config["strategy"],
        source=config["source"],
        repeat_identical=identical,
        predicted_outer=bound["outer"],
        predicted_cost=bound["cost"],
    )
    return row, (history if repeat == 0 else [])


# -- files -----------------------------------------------------------------------


def complete(row: dict, table: str) -> bool:
    """Whether a row was written in full (an append cut short leaves fields out)."""
    if any(row.get(field) is None for field in TABLES[table]):
        return False
    if row.get("seed") in ("", None):
        return False
    if table in ("runs", "histories") and not row.get("label"):
        return False
    if table != "runs":
        return True
    return row["converged"] in ("True", "False") and str(row["repeat"]).isdigit()


def _rewrite(path: Path, table: str, rows: list[dict]) -> None:
    """Replace a table by ``rows`` atomically."""
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TABLES[table], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def repair(paths: dict[str, Path]) -> dict[str, int]:
    """Make the tables of one instance consistent before a resume; rows dropped.

    As ``inexact_osqp.run.repair``: incomplete rows go; histories of first
    timings not in ``runs.csv`` go (the run is redone); the landscape goes if
    the parameters row is missing (it is recomputed).
    """
    dropped = {}
    for table, path in paths.items():
        if not path.exists():
            continue
        rows = base._read(path)
        kept = [r for r in rows if complete(r, table)]
        if table == "histories":
            done = {
                (r["seed"], r["label"])
                for r in base._read(paths["runs"])
                if complete(r, "runs") and r["repeat"] == "0"
            }
            kept = [r for r in kept if (r["seed"], r["label"]) in done]
        if table == "landscape":
            committed = any(
                complete(r, "parameters") for r in base._read(paths["parameters"])
            )
            kept = kept if committed else []
        if len(kept) != len(rows):
            _rewrite(path, table, kept)
            dropped[table] = len(rows) - len(kept)
    return dropped


def read_tables(directory: Path, table: str) -> list[dict]:
    """``table`` of every instance of a study, each checked against the study.

    Every instance must carry the study's settings and source hash
    (``seed<k>/settings.json`` equal to ``settings.json``).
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
        found = base._read(path)
        kept = [r for r in found if complete(r, table)]
        if len(kept) < len(found):
            print(
                f"warning: {len(found) - len(kept)} incomplete rows skipped in "
                f"{path} (an interrupted write; resume the study to redo them)",
                file=sys.stderr,
            )
        rows.extend(kept)
    return rows


def main(argv: list[str] | None = None) -> Path:
    args = build_parser().parse_args(argv)
    budgets = dict(
        max_outer=args.max_outer,
        max_inner=args.max_inner,
        max_inner_per_outer=args.max_inner_per_outer,
        kkt_every=args.kkt_every,
        restart=args.restart,
        repeats=args.repeats,
        apriori_stride=args.apriori_stride,
    )
    if min(budgets.values()) < 1 or not args.time_limit > 0.0 or not args.eps > 0.0:
        raise SystemExit(
            f"budgets, cadence, repeats, time limit, and eps must be positive: "
            f"{budgets}"
        )
    limit = heuristics.sigma_limit(args.theta)
    if not (0.0 < args.theta < 2.0 and 0.0 < args.apriori_sigma < limit):
        raise SystemExit(
            f"the a priori sigma must lie in (0, {limit:g}) at theta = {args.theta:g}"
        )
    pairs = (args.apriori_rho, args.apriori_tau, args.osqp_rho, args.osqp_tau)
    if min((*pairs, *args.grid_rhos, *args.grid_taus)) <= 0.0:
        raise SystemExit("rho and tau must be positive")
    if not (os.environ.get("SLURM_JOB_ID") or args.allow_local):
        raise SystemExit(
            "these experiments compute inside a Slurm allocation; pass "
            "--allow-local on a workstation (never on a login node)"
        )
    spec = base.matrix_source(args)
    name = study_name(args, spec)
    directory = args.results_dir / name
    directory.mkdir(parents=True, exist_ok=True)
    settings_path = directory / "settings.json"
    settings = {
        key: (str(value) if isinstance(value, Path) else value)
        for key, value in vars(args).items()
        if key not in ("force", "allow_local", "results_dir", "seeds")
    }
    settings.update(matrix_source=spec, source_sha256=source_hash())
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
        base._write_json(settings_path, settings)
    if args.force:
        for seed in args.seeds:
            for path in base.seed_paths(directory, seed).values():
                path.unlink(missing_ok=True)
            base.seed_settings(directory, seed).unlink(missing_ok=True)
    method = method_args(args)
    for seed in args.seeds:
        paths = base.seed_paths(directory, seed)
        paths["runs"].parent.mkdir(exist_ok=True)
        own = base.seed_settings(directory, seed)
        if own.exists() and json.loads(own.read_text()) != settings:
            raise SystemExit(f"{own.parent} holds results of other settings")
        if not own.exists():
            base._write_json(own, settings)
        dropped = repair(paths)
        if dropped:
            print(f"{name} seed={seed}: dropped interrupted rows {dropped}", flush=True)
        rows = base._read(paths["runs"])
        done = {(r["label"], int(r["repeat"])) for r in rows}
        first = {r["label"]: r for r in rows if r["repeat"] == "0"}
        stored = {int(r["seed"]): r for r in base._read(paths["parameters"])}
        if seed in stored:
            configs = configurations(args, stored[seed])
            if all(key in done for key in _keys(schedule(args, configs, first))):
                continue
            # One instance is timed in one environment: its stored pilot and
            # calibration times, and its finished runs, would not compare
            # with runs timed here.
            here = base.timing_environment()
            if stored[seed].get("timing_environment") != here:
                raise SystemExit(
                    f"{name} seed={seed} was timed in another environment "
                    f"({stored[seed].get('timing_environment')!r}, here {here!r}); "
                    "rerun the whole seed in one environment with --force"
                )
        setup = Setup(method, seed, spec, stored.get(seed))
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
            base._append(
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
            base._append(paths["parameters"], PARAMETER_FIELDS, [row])
            stored[seed] = {k: str(v) for k, v in row.items()}
            print(f"{name} seed={seed}: " + _choices(setup.parameters), flush=True)
        configs = configurations(args, stored[seed])
        while True:
            pending = [
                (config, repeat)
                for config, repeat in schedule(args, configs, first)
                if (config["label"], repeat) not in done
            ]
            if not pending:
                break
            config, repeat = pending[0]
            label = config["label"]
            row, history = run_config(
                args, setup, name, config, repeat, first.get(label)
            )
            # The history first: a run counts as done once it is in runs.csv.
            base._append(paths["histories"], HISTORY_FIELDS, history)
            base._append(paths["runs"], RUN_FIELDS, [row])
            done.add((label, repeat))
            if repeat == 0:
                first[label] = {k: str(v) for k, v in row.items()}
            print(
                f"{name} seed={seed} {label} [{repeat}]: {row['stopped_by']} after "
                f"{row.get('outer_iterations', '')} outer, "
                f"{row.get('inner_steps', '')} inner, "
                f"{float(row.get('seconds', nan)):.2f} s",
                flush=True,
            )
    return directory


def _keys(order: list[tuple[dict, int]]) -> list[tuple[str, int]]:
    return [(config["label"], repeat) for config, repeat in order]


def _choices(p: dict) -> str:
    def show(label):
        c = stored_choice(p, label)
        text = f"({c.rho:.3g}, {c.tau:.3g}, {c.sigma:.3g}, {c.stride}"
        return text + (
            f", theta {c.theta:.3g})" if label.startswith("joint_t") else ")"
        )

    return ", ".join(
        f"{label}={show(label)}"
        for label in ("separate_pilot", "joint_pilot", "joint_theta_pilot")
    )


if __name__ == "__main__":
    main()
