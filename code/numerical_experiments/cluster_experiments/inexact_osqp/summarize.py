"""Summarize the inexact OSQP studies: checks, and heuristics against the sweeps.

    uv run python -m inexact_osqp.summarize --results-dir results/inexact_osqp_v1

Reads every ``<results-dir>/<study>/seed*/runs.csv`` written by
:mod:`inexact_osqp.run` and writes two tables to ``<results-dir>``:

``summary.csv``, one row per study and label (medians over the converged
instances; ``converged`` counts them), with five checks per run:

* ``converged``: the terminal test stopped the run (OSQP rows: the common
  certificate was met within the budget);
* ``certificate``: the common KKT certificate of ``checks.certificate``
  (the natural-map residual of ``LassoQP.kkt_residuals``),
  ``dual_residual = ||P x + q + A'm|| <= eps`` and ``primal_residual =
  ||A x - Pi(A x + m)|| <= eps`` with the method's multiplier ``m``,
  Euclidean norms, up to a relative ``1e-6``; independent of the method and
  of ``(rho, tau)``, and the gate every run is held to
  (``drs.solve(gate_eps=...)``, ``run_osqp``);
* ``decrease``: the relaxed one-step decrease toward the reference fixed
  point and the update bound hold at every accepted update, up to ``1e-10``;
* ``outer``: the outer bound ``K_delta <= d_H^2 / (c delta^2)`` holds;
* ``work``: no per-step violation of Theorem ``thm:deterministic-inner-work``
  and the total within its bound (runs with constants).

The last three need the untimed diagnostic replay of ``run.py``, and each
has one of four outcomes per run, never conflated: passed and failed
(``<check>_passed``, ``<check>_failed``), not applicable (OSQP rows; the work
bounds of runs without verified constants, near-exact or restarted runs),
and missing.  Missing is counted as ``theory_not_run`` (no replay was asked
for, the grid by default) or ``theory_unavailable`` (a replay that diverged,
``replay_diverged``, or checks the diagnostics could not compute);
``residual_failures`` counts the diagnostic exact solves that could not be
certified.  ``summarize`` prints a warning for every failed, diverged, or
unavailable count, and reruns of interrupted rows are visible as skipped
rows (``run.read_tables``).

``heuristics.csv``, one row per study, instance, and heuristic, comparing
the heuristic's run with the best run of the sweep it chooses from (fewest
inner iterations, and least time):

* ``rho_tau_oracle``, ``rho_tau_pilot`` against the ``(rho, tau)`` grid (all at
  ``--grid-sigma``, ``s = 1``), with the rank of the heuristic among the grid
  and the Spearman correlation between the predicted ``W`` and the measured
  inner iterations over the converged grid runs;
* ``sigma_star`` against the ``sigma`` sweep (at the oracle pair, ``s = 1``);
* ``stride_star`` against the stride sweep (at the oracle pair, ``--grid-sigma``);
* ``all_oracle``, ``all_pilot`` against every converged inexact run of the
  instance, and against ``exact`` and the OSQP rows.

Ratios above one mean the heuristic did worse than the best of the sweep.
Each ratio compares one quantity on both sides: inner iterations,
``seconds`` (setup-inclusive algorithm time for every method, OSQP's
factorization included), or ``total_seconds`` (also the parameter
selection, ``heuristic_seconds``), each against the pool's best in that
quantity.  A heuristic run that did not converge gets no ratio or rank.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

from scipy.stats import spearmanr

from .run import read_tables

TOLERANCE = 1e-10
SUMMARY_FIELDS = [
    "study",
    "rows",
    "cols",
    "label",
    "group",
    "solver",
    "instances",
    "converged",
    "certificate_ok",
    "decrease_passed",
    "decrease_failed",
    "outer_passed",
    "outer_failed",
    "work_passed",
    "work_failed",
    "theory_unavailable",
    "theory_not_run",
    "replay_diverged",
    "residual_failures",
    "rho",
    "tau",
    "sigma",
    "stride",
    "outer_iterations",
    "inner_steps",
    "inner_per_outer",
    "checks",
    "products",
    "seconds",
    "heuristic_seconds",
    "total_seconds",
    "predicted_work",
    "objective_error",
    "solution_error",
    "worst_decrease_violation",
    "worst_ratio_violation",
    "worst_per_step_ratio",
    "worst_total_ratio",
    "hosts",
]
HEURISTIC_FIELDS = [
    "study",
    "seed",
    "heuristic",
    "against",
    "converged",
    "outcome",
    "value",
    "best_label",
    "best_value",
    "inner_ratio",
    "seconds_ratio",
    "total_ratio",
    "rank",
    "candidates",
    "spearman",
    "best_seconds_label",
    "best_total_label",
    "timing_excluded",
]


def _float(row: dict, key: str) -> float:
    value = row.get(key)
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _true(row: dict, key: str) -> bool:
    return str(row.get(key)) == "True"


def checks(row: dict) -> dict:
    eps = _float(row, "eps")
    converged = _true(row, "converged")
    certificate = (
        _float(row, "dual_residual") <= eps * (1 + 1e-6)
        and _float(row, "primal_residual") <= eps * (1 + 1e-6)
        if converged
        else False
    )
    if row.get("group") == "osqp":
        return dict(
            converged=converged,
            certificate_ok=certificate,
            decrease="not_applicable",
            outer="not_applicable",
            work="not_applicable",
        )
    replay = row.get("replay_identical", "")
    if replay == "":
        # No replay was asked for (the grid by default): nothing to check.
        theory = dict(decrease="not_run", outer="not_run", work="not_run")
    elif replay != "True":
        # A replay that diverged gives no diagnostics: the checks are missing.
        theory = dict(decrease="unavailable", outer="unavailable", work="unavailable")
    else:
        decrease = _float(row, "decrease_violation")
        ratio = _float(row, "ratio_violation")
        eligible = _float(row, "decrease_eligible")
        checked = _float(row, "decrease_checked")
        if (math.isfinite(decrease) and decrease > TOLERANCE) or (
            math.isfinite(ratio) and ratio > TOLERANCE
        ):
            decrease_state = "failed"  # an observed violation
        elif eligible == 0:
            decrease_state = "not_applicable"  # no update to check
        elif math.isfinite(decrease) and checked == eligible:
            decrease_state = "passed"  # every accepted update checked
        else:
            decrease_state = "unavailable"  # some update could not be checked
        outer = _float(row, "outer_ratio")
        outer_state = (
            "unavailable"
            if not math.isfinite(outer)
            else ("passed" if outer <= 1.0 else "failed")
        )
        relative = row.get("contraction") == "deterministic" and row.get(
            "exact_tolerance"
        ) in ("", None)
        per_step = _float(row, "per_step_violations")
        total = _float(row, "total_ratio")
        # Passed needs every outer iteration checked: a step whose exact
        # solve could not be certified leaves the per-step bound unverified.
        covered = (
            _float(row, "per_step_checked") == _float(row, "outer_iterations")
            and _float(row, "residual_failures") == 0
        )
        if not relative:
            work_state = "not_applicable"  # no bound claimed for this run
        elif (math.isfinite(per_step) and per_step > 0) or (
            math.isfinite(total) and total > 1.0
        ):
            work_state = "failed"  # an observed violation, whatever the coverage
        elif math.isfinite(per_step) and math.isfinite(total) and covered:
            work_state = "passed"
        else:
            work_state = "unavailable"  # partial or missing coverage
        theory = dict(decrease=decrease_state, outer=outer_state, work=work_state)
    return dict(converged=converged, certificate_ok=certificate, **theory)


def _median(values) -> float:
    values = [v for v in values if not math.isnan(v)]
    return statistics.median(values) if values else math.nan


def _worst(values) -> float:
    values = [v for v in values if not math.isnan(v)]
    return max(values) if values else math.nan


def summarize_study(rows: list[dict]) -> list[dict]:
    by_label = defaultdict(list)
    for row in rows:
        by_label[row["label"]].append(row)
    out = []
    for label, group in by_label.items():
        done = [r for r in group if _true(r, "converged")]
        results = [checks(r) for r in group]
        first = group[0]

        def med(key, pool=done):
            return _median([_float(r, key) for r in pool])

        out.append(
            dict(
                study=first["study"],
                rows=first["rows"],
                cols=first["cols"],
                label=label,
                group=first["group"],
                solver=first["solver"],
                instances=len(group),
                converged=sum(c["converged"] for c in results),
                certificate_ok=sum(c["certificate_ok"] for c in results),
                **{
                    f"{check}_{state}": sum(c[check] == state for c in results)
                    for check in ("decrease", "outer", "work")
                    for state in ("passed", "failed")
                },
                # Runs with at least one check that should have run and could
                # not (a diverged replay, an uncertified exact solve).
                theory_unavailable=sum(
                    "unavailable" in (c["decrease"], c["outer"], c["work"])
                    for c in results
                ),
                theory_not_run=sum(c["decrease"] == "not_run" for c in results),
                replay_diverged=sum(
                    r.get("replay_identical") == "False" for r in group
                ),
                residual_failures=int(
                    sum(
                        _float(r, "residual_failures")
                        for r in group
                        if math.isfinite(_float(r, "residual_failures"))
                    )
                ),
                rho=med("rho", group),
                tau=med("tau", group),
                sigma=med("sigma", group),
                stride=med("stride", group),
                outer_iterations=med("outer_iterations"),
                inner_steps=med("inner_steps"),
                inner_per_outer=_median(
                    [
                        _float(r, "inner_steps") / max(_float(r, "outer_iterations"), 1)
                        for r in done
                    ]
                ),
                checks=med("checks"),
                products=med("products"),
                seconds=med("seconds"),
                heuristic_seconds=med("heuristic_seconds", group),
                total_seconds=med("total_seconds"),
                predicted_work=med("predicted_work", group),
                objective_error=_worst([_float(r, "objective_error") for r in done]),
                solution_error=_worst([_float(r, "solution_error") for r in done]),
                worst_decrease_violation=_worst(
                    [_float(r, "decrease_violation") for r in group]
                ),
                worst_ratio_violation=_worst(
                    [_float(r, "ratio_violation") for r in group]
                ),
                worst_per_step_ratio=_worst(
                    [_float(r, "per_step_max_ratio") for r in group]
                ),
                worst_total_ratio=_worst([_float(r, "total_ratio") for r in group]),
                hosts=" ".join(sorted({r.get("hostname", "") for r in group})),
            )
        )
    return out


def _best(pool: list[dict], key: str) -> dict | None:
    """The run of ``pool`` with the least finite ``key``, if any."""
    finite = [r for r in pool if math.isfinite(_float(r, key))]
    return min(finite, key=lambda r: _float(r, key)) if finite else None


def _compare(study, seed, name, against, row, pool, spearman=math.nan) -> dict:
    """The heuristic's ``row`` against the converged runs of ``pool``.

    Every ratio compares one quantity on both sides, each against the run of
    the pool that is best in that quantity: inner iterations
    (``inner_ratio``, ``rank``), ``seconds`` (setup-inclusive algorithm time,
    ``seconds_ratio``), and ``total_seconds`` (also the parameter selection,
    ``total_ratio``).  A heuristic run that did not converge gets no ratios
    and no rank (``outcome = not_converged``); the work it consumed stays in
    ``value``.  A pool without a converged run gives
    ``outcome = no_converged_baseline``, kept in the table.
    """
    pool = [r for r in pool if _true(r, "converged")]
    converged = bool(row) and _true(row, "converged")
    entry = dict(
        study=study,
        seed=seed,
        heuristic=name,
        against=against,
        converged=converged,
        outcome="converged"
        if converged
        else ("missing" if not row else "not_converged"),
        candidates=len(pool),
        spearman=spearman,
    )
    if not row:
        return entry
    value = _float(row, "inner_steps")
    entry["value"] = value
    if converged and not pool:
        # Kept, not dropped: the baseline did not converge on this instance.
        entry["outcome"] = "no_converged_baseline"
    if not converged or not pool:
        return entry
    best = _best(pool, "inner_steps")
    # Times compare only within one timing environment (run.timing_environment):
    # a run timed on other hardware is excluded from the time ratios (inner
    # iterations do not depend on it), and counted.
    environment = row.get("timing_environment")
    timed = [r for r in pool if r.get("timing_environment") == environment]
    entry["timing_excluded"] = len(pool) - len(timed)
    fastest = _best(timed, "seconds")
    fastest_total = _best(timed, "total_seconds")
    if best is not None and math.isfinite(value):
        entry.update(
            best_label=best["label"],
            best_value=_float(best, "inner_steps"),
            inner_ratio=value / max(_float(best, "inner_steps"), 1.0),
            rank=1
            + sum(
                _float(r, "inner_steps") < value
                for r in pool
                if math.isfinite(_float(r, "inner_steps"))
            ),
        )
    if fastest is not None:
        entry.update(
            seconds_ratio=_float(row, "seconds") / _float(fastest, "seconds"),
            best_seconds_label=fastest["label"],
        )
    if fastest_total is not None:
        entry.update(
            total_ratio=_float(row, "total_seconds")
            / _float(fastest_total, "total_seconds"),
            best_total_label=fastest_total["label"],
        )
    return entry


def heuristic_rows(rows: list[dict]) -> list[dict]:
    by_seed = defaultdict(dict)
    for row in rows:
        by_seed[row["seed"]][row["label"]] = row
    out = []
    for seed, runs in sorted(by_seed.items(), key=lambda item: int(item[0])):
        study = next(iter(runs.values()))["study"]
        grid = [r for r in runs.values() if r["group"] == "grid"]
        converged = [r for r in grid if _true(r, "converged")]
        rho_spearman = math.nan
        if len(converged) >= 3:
            predicted = [_float(r, "predicted_work") for r in converged]
            measured = [_float(r, "inner_steps") for r in converged]
            if not any(math.isnan(v) for v in predicted):
                rho_spearman = float(spearmanr(predicted, measured).statistic)
        for name in ("rho_tau_oracle", "rho_tau_pilot"):
            if name in runs:
                out.append(
                    _compare(study, seed, name, "grid", runs[name], grid, rho_spearman)
                )
        sweep = [
            r
            for r in runs.values()
            if r["group"] == "sigma" and r["label"] != "sigma_star"
        ]
        if "sigma_star" in runs:
            out.append(
                _compare(study, seed, "sigma_star", "sigma", runs["sigma_star"], sweep)
            )
        sweep = [
            r
            for r in runs.values()
            if r["group"] == "stride" and r["label"] != "stride_star"
        ]
        if "stride_star" in runs:
            out.append(
                _compare(
                    study, seed, "stride_star", "stride", runs["stride_star"], sweep
                )
            )
        inexact = [
            r
            for r in runs.values()
            if r["group"] in ("grid", "rho_tau", "sigma", "stride")
        ]
        for name in ("all_oracle", "all_pilot"):
            if name in runs:
                out.append(_compare(study, seed, name, "inexact", runs[name], inexact))
                for other in ("exact", "osqp", "osqp_untouched", "osqp_fixed"):
                    if other in runs:
                        out.append(
                            _compare(
                                study, seed, name, other, runs[name], [runs[other]]
                            )
                        )
    return out


def _write(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _fmt(value) -> str:
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        return f"{value:.3g}"
    return str(value)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    summary, heuristics = [], []
    for directory in sorted(p for p in args.results_dir.iterdir() if p.is_dir()):
        rows = read_tables(directory, "runs")
        if not rows:
            continue
        summary.extend(summarize_study(rows))
        heuristics.extend(heuristic_rows(rows))
    if not summary:
        raise SystemExit(f"no runs.csv under {args.results_dir}/*/seed*/")
    _write(args.results_dir / "summary.csv", SUMMARY_FIELDS, summary)
    _write(args.results_dir / "heuristics.csv", HEURISTIC_FIELDS, heuristics)
    shown = [
        "study",
        "label",
        "instances",
        "converged",
        "certificate_ok",
        "decrease_passed",
        "outer_passed",
        "work_passed",
        "theory_unavailable",
        "outer_iterations",
        "inner_steps",
        "seconds",
    ]
    print("  ".join(shown))
    for row in summary:
        print("  ".join(_fmt(row[k]) for k in shown))
    print()
    for row in heuristics:
        head = (
            f"{row['study']} seed={row['seed']} {row['heuristic']} vs {row['against']}"
        )
        if row["outcome"] != "converged":
            print(f"{head}: {row['outcome'].replace('_', ' ')}")
            continue
        print(
            f"{head}: inner x{_fmt(row.get('inner_ratio', math.nan))}, "
            f"time x{_fmt(row.get('seconds_ratio', math.nan))}, "
            f"with selection x{_fmt(row.get('total_ratio', math.nan))} "
            f"(rank {row.get('rank', '')}/{row['candidates']}, "
            f"best {row.get('best_label', '')})"
        )
    failed = sum(
        r["decrease_failed"] + r["outer_failed"] + r["work_failed"] for r in summary
    )
    if failed:
        print(f"\ntheory checks FAILED {failed} times (the *_failed columns)")
    diverged = sum(r["replay_diverged"] for r in summary)
    if diverged:
        print(
            f"{diverged} diagnostic replays diverged from their timed runs: "
            "their theory checks are unavailable, not passed"
        )
    missing = sum(r["theory_unavailable"] for r in summary)
    if missing:
        print(f"{missing} runs have theory checks unavailable (theory_unavailable)")
    unavailable = sum(r["residual_failures"] for r in summary)
    if unavailable:
        print(
            f"{unavailable} exact solves of the diagnostics could not be certified; "
            "their per-step checks are unavailable (residual_failures)"
        )


if __name__ == "__main__":
    main()
