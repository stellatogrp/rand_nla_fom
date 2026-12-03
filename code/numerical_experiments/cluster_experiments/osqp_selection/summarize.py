"""Summarize the parameter-selection studies: what each way of choosing buys.

    uv run python -m osqp_selection.summarize --results-dir results/studies_v4

Reads every ``<results-dir>/<study>/seed*/runs.csv`` written by
:mod:`osqp_selection.run` and writes five tables to ``<results-dir>``.

``instances.csv``, one row per study, instance, and label: the timings of a
run collapsed to one row.  The counts (outer and inner iterations, checks,
products) are those of the first timing; ``seconds`` is the median over the
timings (``timings`` of them, ``seconds_min`` to ``seconds_max``), and
``total_seconds`` adds the parameter selection (``heuristic_seconds``).
``repeats_identical`` says whether every repeat reproduced the first
timing's counts.  The checks are those of ``inexact_osqp.summarize``
(``certificate_ok``; ``decrease``, ``outer``, ``work``, each ``passed``,
``failed``, ``not_applicable``, ``not_run``, or ``unavailable``).

``summary.csv``, one row per study and label: counts over the instances and
medians over the converged ones.

``ratios.csv``, one row per study, instance, comparison, and quantity:
``ratio = value(label) / value(baseline)``, below one when ``label`` is
better.  The quantities are ``outer_iterations``, ``inner_steps``,
``products``, ``seconds``, and ``total_seconds`` (the label's and the
baseline's selection times included).  ``outcome`` says which of the two
runs converged:

* ``both``: the ratio compares two converged runs;
* ``label_only``: the baseline was stopped by a budget, so the ratio, from
  the work it had consumed, is an *upper bound* on the true ratio;
* ``baseline_only``: the label was stopped, the ratio is a *lower bound*;
* ``neither`` and ``missing``: no ratio.

Three baselines are chosen per instance and quantity from the ``(rho, tau)``
grid (all at the a priori ``sigma``, stride, and ``theta``): ``grid_best``,
the converged grid run with the least value (the ratio is then the regret
of ``label`` against the best a priori pair in hindsight; ``rank`` counts
the grid runs strictly better than ``label``, plus one); ``grid_median``,
the median grid run, a run that did not converge counting as worse than
every run that did (a typical pair fixed a priori without knowledge of the
problem); and ``grid_apriori``, the grid run at the a priori pair, the same
configuration as ``apriori`` timed a second time (the ``noise`` comparison:
its counts must agree, and its time ratio is the timing noise).

``effects.csv``, one row per study, comparison, and quantity: the ratios of
``ratios.csv`` over the instances (median, least, greatest, and geometric
mean over the ``both`` outcomes; ``better`` counts the ratios below one; the
other outcomes are counted, with the weakest bound they give).

``agreement.csv``, one row per study and instance: the Spearman correlation
between the predicted work ``W`` and the measured inner iterations over the
converged grid runs, and between the predicted cost ``T`` and the measured
seconds over every converged inexact run at the a priori ``theta``.

Times compare only within one instance, and one instance is timed in one
environment (``run.py`` refuses anything else); should an instance mix
environments, its time ratios are left out (``mixed_environment``).
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

from scipy.stats import spearmanr

from inexact_osqp import summarize as earlier

from .run import SOURCES, read_tables

COUNT_QUANTITIES = ("outer_iterations", "inner_steps", "products")
TIME_QUANTITIES = ("seconds", "total_seconds")
QUANTITIES = COUNT_QUANTITIES + TIME_QUANTITIES
GRID_BASELINES = ("grid_best", "grid_median", "grid_apriori")

# (question, label, baseline): ratio = label / baseline.
COMPARISONS = [
    # Choosing (rho, tau) beforehand against fixing it a priori.
    ("rho_tau", "rho_tau_oracle", "apriori"),
    ("rho_tau", "rho_tau_pilot", "apriori"),
    ("rho_tau", "apriori_osqp", "apriori"),
    ("rho_tau", "grid_median", "apriori"),
    ("rho_tau", "grid_best", "apriori"),
    ("rho_tau", "rho_tau_oracle", "apriori_osqp"),
    ("rho_tau", "rho_tau_pilot", "apriori_osqp"),
    ("rho_tau", "rho_tau_oracle", "grid_median"),
    ("rho_tau", "rho_tau_pilot", "grid_median"),
    ("rho_tau", "rho_tau_oracle", "grid_best"),
    ("rho_tau", "rho_tau_pilot", "grid_best"),
    ("rho_tau", "apriori", "grid_best"),
    ("rho_tau", "apriori_osqp", "grid_best"),
    ("rho_tau", "rho_tau_pilot", "rho_tau_oracle"),
    # One rule at a time, all rules, and all parameters at once.
    ("strategies", "sigma_only", "apriori"),
    ("strategies", "stride_only", "apriori"),
    *[
        ("strategies", f"{strategy}_{source}", "apriori")
        for source in SOURCES
        for strategy in ("separate", "alternating", "joint", "joint_theta")
    ],
    *[
        ("strategies", f"{label}_{source}", f"{baseline}_{source}")
        for source in SOURCES
        for label, baseline in (
            ("joint", "separate"),
            ("joint", "alternating"),
            ("alternating", "separate"),
            ("separate", "rho_tau"),
            ("joint_theta", "joint"),
        )
    ],
    *[("strategies", f"joint_{source}", "apriori_osqp") for source in SOURCES],
    *[("strategies", f"joint_{source}", "grid_best") for source in SOURCES],
    ("strategies", "joint_pilot", "joint_oracle"),
    # Near-exact inner solves against the inexact runs.
    ("exact", "exact", "apriori"),
    ("exact", "exact_osqp", "apriori_osqp"),
    *[("exact", f"joint_{source}", "exact") for source in SOURCES],
    # The same configuration timed twice.
    ("noise", "grid_apriori", "apriori"),
]

INSTANCE_FIELDS = [
    "study",
    "dataset",
    "rows",
    "cols",
    "seed",
    "label",
    "group",
    "strategy",
    "source",
    "solver",
    "rho",
    "tau",
    "sigma",
    "stride",
    "theta",
    "converged",
    "stopped_by",
    "outer_iterations",
    "inner_steps",
    "checks",
    "products",
    "restarts",
    "seconds",
    "seconds_min",
    "seconds_max",
    "timings",
    "repeats_identical",
    "heuristic_seconds",
    "total_seconds",
    "predicted_work",
    "predicted_outer",
    "predicted_cost",
    "certificate_ok",
    "decrease",
    "outer",
    "work",
    "replay_identical",
    "objective_error",
    "solution_error",
    "outer_ratio",
    "total_ratio",
    "mixed_environment",
    "timing_environment",
    "hostname",
    "slurm_job_id",
]
SUMMARY_FIELDS = [
    "study",
    "rows",
    "cols",
    "label",
    "group",
    "strategy",
    "source",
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
    "repeats_differ",
    "rho",
    "tau",
    "sigma",
    "stride",
    "theta",
    "outer_iterations",
    "inner_steps",
    "inner_per_outer",
    "checks",
    "products",
    "seconds",
    "heuristic_seconds",
    "total_seconds",
    "predicted_work",
    "predicted_cost",
    "objective_error",
    "solution_error",
    "hosts",
]
RATIO_FIELDS = [
    "study",
    "seed",
    "question",
    "label",
    "baseline",
    "baseline_label",
    "quantity",
    "outcome",
    "value",
    "baseline_value",
    "ratio",
    "rank",
    "candidates",
]
EFFECT_FIELDS = [
    "study",
    "question",
    "label",
    "baseline",
    "quantity",
    "instances",
    "both",
    "label_only",
    "baseline_only",
    "neither",
    "missing",
    "median_ratio",
    "min_ratio",
    "max_ratio",
    "geomean_ratio",
    "better",
    "label_only_bound",
    "baseline_only_bound",
]
AGREEMENT_FIELDS = [
    "study",
    "seed",
    "grid_runs",
    "grid_converged",
    "spearman_work_inner",
    "inexact_converged",
    "spearman_cost_seconds",
]
nan = math.nan


def _float(row: dict | None, key: str) -> float:
    try:
        return float(row.get(key))
    except (AttributeError, TypeError, ValueError):
        return nan


def _true(row: dict | None, key: str) -> bool:
    return row is not None and str(row.get(key)) == "True"


def _median(values) -> float:
    values = [v for v in values if not math.isnan(v)]
    return statistics.median(values) if values else nan


def _worst(values) -> float:
    values = [v for v in values if not math.isnan(v)]
    return max(values) if values else nan


# -- one row per run ---------------------------------------------------------------


def instances(rows: list[dict]) -> list[dict]:
    """The timings of every run collapsed to one row (see the module docstring)."""
    timings = defaultdict(list)
    for row in rows:
        timings[(row["study"], int(row["seed"]), row["label"])].append(row)
    environments = defaultdict(set)
    for (study, seed, _), group in timings.items():
        environments[(study, seed)].update(r["timing_environment"] for r in group)
    out = []
    for (study, seed, _), group in timings.items():
        group.sort(key=lambda r: int(r["repeat"]))
        first = group[0]
        if first["repeat"] != "0":
            continue  # the first timing was interrupted: resume the study
        # A repeat is made of a converged run only, and is deterministic: one
        # that stopped elsewhere is kept out of the time and counted.
        timed = [r for r in group if r["converged"] == first["converged"]]
        seconds = [_float(r, "seconds") for r in timed]
        median = statistics.median(seconds)
        selection = _float(first, "heuristic_seconds")
        state = earlier.checks(first)
        out.append(
            dict(
                first,
                seed=seed,
                seconds=median,
                seconds_min=min(seconds),
                seconds_max=max(seconds),
                timings=len(seconds),
                repeats_identical=all(
                    r["repeat_identical"] == "True" for r in group[1:]
                ),
                total_seconds=median + selection,
                certificate_ok=state["certificate_ok"],
                decrease=state["decrease"],
                outer=state["outer"],
                work=state["work"],
                mixed_environment=len(environments[(study, seed)]) > 1,
            )
        )
    out.sort(key=lambda r: (r["study"], r["seed"]))
    return out


def summarize_study(runs: list[dict]) -> list[dict]:
    by_label = defaultdict(list)
    for run in runs:
        by_label[run["label"]].append(run)
    out = []
    for label, group in by_label.items():
        done = [r for r in group if _true(r, "converged")]
        first = group[0]

        def med(key, pool=done):
            return _median([_float(r, key) for r in pool])

        states = [(r["decrease"], r["outer"], r["work"]) for r in group]
        out.append(
            dict(
                study=first["study"],
                rows=first["rows"],
                cols=first["cols"],
                label=label,
                group=first["group"],
                strategy=first["strategy"],
                source=first["source"],
                solver=first["solver"],
                instances=len(group),
                converged=len(done),
                certificate_ok=sum(bool(r["certificate_ok"]) for r in group),
                **{
                    f"{check}_{state}": sum(r[check] == state for r in group)
                    for check in ("decrease", "outer", "work")
                    for state in ("passed", "failed")
                },
                theory_unavailable=sum("unavailable" in s for s in states),
                theory_not_run=sum(r["decrease"] == "not_run" for r in group),
                repeats_differ=sum(not r["repeats_identical"] for r in group),
                rho=med("rho", group),
                tau=med("tau", group),
                sigma=med("sigma", group),
                stride=med("stride", group),
                theta=med("theta", group),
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
                predicted_cost=med("predicted_cost", group),
                objective_error=_worst([_float(r, "objective_error") for r in done]),
                solution_error=_worst([_float(r, "solution_error") for r in done]),
                hosts=" ".join(sorted({r.get("hostname", "") for r in group})),
            )
        )
    return out


# -- comparisons -------------------------------------------------------------------


def _same_pair(run: dict, other: dict) -> bool:
    return all(
        math.isclose(_float(run, k), _float(other, k), rel_tol=1e-12)
        for k in ("rho", "tau")
    )


def grid_baseline(runs: dict, name: str, quantity: str) -> dict | None:
    """The grid run a comparison is made against (see the module docstring)."""
    grid = [r for r in runs.values() if r["group"] == "grid"]
    grid = [r for r in grid if math.isfinite(_float(r, quantity))]
    if name == "grid_apriori":
        twins = [
            r for r in grid if "apriori" in runs and _same_pair(r, runs["apriori"])
        ]
        return twins[0] if twins else None
    if not grid:
        return None
    ordered = sorted(
        grid, key=lambda r: (not _true(r, "converged"), _float(r, quantity))
    )
    if name == "grid_best":
        return ordered[0] if _true(ordered[0], "converged") else None
    return ordered[(len(ordered) - 1) // 2]


def _resolve(runs: dict, name: str, quantity: str) -> dict | None:
    if name in GRID_BASELINES:
        return grid_baseline(runs, name, quantity)
    return runs.get(name)


def ratios(runs: list[dict]) -> list[dict]:
    """``ratios.csv``: every comparison on every instance, in every quantity."""
    by_instance = defaultdict(dict)
    for run in runs:
        by_instance[(run["study"], run["seed"])][run["label"]] = run
    out = []
    for (study, seed), labels in sorted(by_instance.items()):
        mixed = any(r["mixed_environment"] for r in labels.values())
        for question, label, baseline in COMPARISONS:
            for quantity in QUANTITIES:
                row = _resolve(labels, label, quantity)
                other = _resolve(labels, baseline, quantity)
                entry = dict(
                    study=study,
                    seed=seed,
                    question=question,
                    label=label,
                    baseline=baseline,
                    baseline_label=other["label"] if other else "",
                    quantity=quantity,
                    value=_float(row, quantity),
                    baseline_value=_float(other, quantity),
                    ratio=nan,
                )
                if row is None or other is None:
                    entry["outcome"] = "missing"
                elif mixed and quantity in TIME_QUANTITIES:
                    entry["outcome"] = "mixed_environment"
                else:
                    entry["outcome"] = {
                        (True, True): "both",
                        (True, False): "label_only",
                        (False, True): "baseline_only",
                        (False, False): "neither",
                    }[(_true(row, "converged"), _true(other, "converged"))]
                    if entry["outcome"] != "neither" and entry["baseline_value"] > 0:
                        entry["ratio"] = entry["value"] / entry["baseline_value"]
                if baseline == "grid_best" and entry["outcome"] == "both":
                    pool = [
                        _float(r, quantity)
                        for r in labels.values()
                        if r["group"] == "grid" and _true(r, "converged")
                    ]
                    entry["candidates"] = len(pool)
                    entry["rank"] = 1 + sum(v < entry["value"] for v in pool)
                out.append(entry)
    return out


def effects(entries: list[dict]) -> list[dict]:
    """``effects.csv``: the ratios of each comparison over the instances."""
    groups = defaultdict(list)
    for entry in entries:
        key = tuple(
            entry[k] for k in ("study", "question", "label", "baseline", "quantity")
        )
        groups[key].append(entry)
    out = []
    for (study, question, label, baseline, quantity), group in groups.items():

        def of(outcome, group=group):
            return [
                e["ratio"]
                for e in group
                if e["outcome"] == outcome and math.isfinite(e["ratio"])
            ]

        both, upper, lower = of("both"), of("label_only"), of("baseline_only")
        count = {
            outcome: sum(e["outcome"] == outcome for e in group)
            for outcome in ("both", "label_only", "baseline_only", "neither")
        }
        if count["both"] + count["label_only"] + count["baseline_only"] == 0:
            continue  # the comparison was not run (a group left out)
        out.append(
            dict(
                study=study,
                question=question,
                label=label,
                baseline=baseline,
                quantity=quantity,
                instances=len(group),
                **count,
                missing=sum(
                    e["outcome"] in ("missing", "mixed_environment") for e in group
                ),
                median_ratio=statistics.median(both) if both else nan,
                min_ratio=min(both) if both else nan,
                max_ratio=max(both) if both else nan,
                geomean_ratio=(
                    math.exp(statistics.fmean(math.log(r) for r in both))
                    if both and min(both) > 0
                    else nan
                ),
                better=sum(r < 1.0 for r in both),
                # The weakest bound over the censored instances: the true
                # ratio is below (above) it on every one of them.
                label_only_bound=max(upper) if upper else nan,
                baseline_only_bound=min(lower) if lower else nan,
            )
        )
    return out


def _spearman(pairs: list[tuple[float, float]]) -> float:
    pairs = [p for p in pairs if all(math.isfinite(v) for v in p)]
    if (
        len(pairs) < 3
        or len({p[0] for p in pairs}) < 2
        or len({p[1] for p in pairs}) < 2
    ):
        return nan
    return float(spearmanr([p[0] for p in pairs], [p[1] for p in pairs]).statistic)


def agreement(runs: list[dict]) -> list[dict]:
    """``agreement.csv``: do the bounds order the runs as the measurements do?"""
    by_instance = defaultdict(list)
    for run in runs:
        by_instance[(run["study"], run["seed"])].append(run)
    out = []
    for (study, seed), group in sorted(by_instance.items()):
        grid = [r for r in group if r["group"] == "grid"]
        done = [r for r in grid if _true(r, "converged")]
        base = {_float(r, "theta") for r in group if r["label"] == "apriori"}
        inexact = [
            r
            for r in group
            if _true(r, "converged")
            and r["group"] != "exact"
            and _float(r, "theta") in base
            and not r["mixed_environment"]
        ]
        out.append(
            dict(
                study=study,
                seed=seed,
                grid_runs=len(grid),
                grid_converged=len(done),
                spearman_work_inner=_spearman(
                    [
                        (_float(r, "predicted_work"), _float(r, "inner_steps"))
                        for r in done
                    ]
                ),
                inexact_converged=len(inexact),
                spearman_cost_seconds=_spearman(
                    [
                        (_float(r, "predicted_cost"), _float(r, "seconds"))
                        for r in inexact
                    ]
                ),
            )
        )
    return out


# -- files -------------------------------------------------------------------------


def _write(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _fmt(value) -> str:
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.3g}"
    return str(value)


def tables(results_dir: Path) -> dict[str, list[dict]]:
    """Every table of the module, from the studies under ``results_dir``."""
    runs = []
    for directory in sorted(p for p in results_dir.iterdir() if p.is_dir()):
        runs.extend(instances(read_tables(directory, "runs")))
    if not runs:
        raise SystemExit(f"no runs.csv under {results_dir}/*/seed*/")
    by_study = defaultdict(list)
    for run in runs:
        by_study[run["study"]].append(run)
    compared = ratios(runs)
    return dict(
        instances=runs,
        summary=[row for group in by_study.values() for row in summarize_study(group)],
        ratios=compared,
        effects=effects(compared),
        agreement=agreement(runs),
    )


FIELDS = dict(
    instances=INSTANCE_FIELDS,
    summary=SUMMARY_FIELDS,
    ratios=RATIO_FIELDS,
    effects=EFFECT_FIELDS,
    agreement=AGREEMENT_FIELDS,
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    made = tables(args.results_dir)
    for name, rows in made.items():
        _write(args.results_dir / f"{name}.csv", FIELDS[name], rows)
    shown = [
        "study",
        "label",
        "instances",
        "converged",
        "certificate_ok",
        "rho",
        "tau",
        "sigma",
        "stride",
        "theta",
        "outer_iterations",
        "inner_steps",
        "seconds",
        "total_seconds",
    ]
    print("  ".join(shown))
    for row in made["summary"]:
        if row["group"] != "grid":
            print("  ".join(_fmt(row[k]) for k in shown))
    print("\nmedian ratio label / baseline over the instances where both converged")
    print("(inner iterations, seconds, seconds with the selection); n of instances")
    current = None
    for row in made["effects"]:
        if row["quantity"] != "inner_steps":
            continue
        if (row["study"], row["question"]) != current:
            current = (row["study"], row["question"])
            print(f"\n{row['study']}: {row['question']}")
        others = {
            e["quantity"]: e
            for e in made["effects"]
            if all(e[k] == row[k] for k in ("study", "label", "baseline"))
        }
        text = ", ".join(
            f"x{_fmt(others[q]['median_ratio']) or '-'}"
            for q in ("inner_steps", "seconds", "total_seconds")
        )
        censored = ""
        if row["label_only"] or row["baseline_only"] or row["neither"]:
            censored = (
                f"; only label converged {row['label_only']}, only baseline "
                f"{row['baseline_only']}, neither {row['neither']}"
            )
        print(
            f"  {row['label']} / {row['baseline']}: {text} "
            f"({row['both']} of {row['instances']}{censored})"
        )
    summary = made["summary"]
    failed = sum(
        r["decrease_failed"] + r["outer_failed"] + r["work_failed"] for r in summary
    )
    if failed:
        print(f"\ntheory checks FAILED {failed} times (the *_failed columns)")
    missing = sum(r["theory_unavailable"] for r in summary)
    if missing:
        print(f"{missing} runs have theory checks unavailable (theory_unavailable)")
    differ = sum(r["repeats_differ"] for r in summary)
    if differ:
        print(f"{differ} runs have a repeat whose counts differ from the first timing")
    uncertified = sum(r["converged"] - r["certificate_ok"] for r in summary)
    if uncertified:
        print(f"{uncertified} converged runs FAIL the common KKT certificate")
    if any(r["mixed_environment"] for r in made["instances"]):
        print("some instances mix timing environments: their time ratios are left out")


if __name__ == "__main__":
    main()
