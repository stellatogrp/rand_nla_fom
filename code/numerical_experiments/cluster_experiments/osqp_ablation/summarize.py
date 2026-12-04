"""Tables of an ablation campaign (``osqp_ablation.run``).

Every comparison is paired within an instance: a time is divided by the time
of the a priori run of the same instance and problem, timed in the same
process, and a variant is compared with the unchanged selection of the same
instance.  A run's time is the median of its timings.

``ablation.csv``
    One row per instance, problem, and variant: the steps charged
    (``norm_seconds``, ``pilot_seconds``, ``calibration_seconds``,
    ``rule_seconds``, ``start_seconds``; their sum ``selection_seconds``),
    the run (``run_seconds``, its counts), their sum ``total_seconds``, and

    - ``selection_ratio``, ``run_ratio``, ``total_ratio``, and the steps'
      ``norm_ratio``, ``pilot_ratio``, ``calibration_ratio``: over the
      seconds of the a priori run;
    - ``selection_vs_baseline``, ``run_vs_baseline``, ``total_vs_baseline``:
      over the same quantity of the reference selection (``reference``:
      ``baseline`` on the instance itself, ``path_fresh`` on the other
      problems of its design).

    A ratio that involves a run that did not converge is empty.
``effects.csv``
    Over the instances of a study, per problem, variant, and ratio: the
    number of instances with the ratio, its median, minimum, and maximum, and
    the number below one.
``steps.csv``
    Over the instances of a study, per step and variant of it: the median
    seconds, the median share of the a priori run, and what the step
    returned (the products and the error of a norm, the iterations of a
    pilot run, the cost ratio of a calibration).

    uv run python -m osqp_ablation.summarize --results-dir results/studies_v4_ablation
"""

from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

from .run import read_tables

nan = float("nan")
STEPS = ("norm", "pilot", "calibration", "rule", "start")
RATIOS = (
    "selection_ratio",
    "run_ratio",
    "total_ratio",
    "norm_ratio",
    "pilot_ratio",
    "calibration_ratio",
    "inner_ratio",
    "selection_vs_baseline",
    "run_vs_baseline",
    "total_vs_baseline",
)
ABLATION_FIELDS = [
    "study",
    "solver",
    "rows",
    "cols",
    "seed",
    "problem",
    "lam",
    "variant",
    "option",
    "strategy",
    "start",
    "status",
    "reference",
    "rho",
    "tau",
    "sigma",
    "stride",
    "theta",
    "norm",
    "pilot",
    "calibration",
    *(f"{step}_seconds" for step in STEPS),
    "selection_seconds",
    "run",
    "timings",
    "converged",
    "run_seconds",
    "run_seconds_min",
    "run_seconds_max",
    "outer_iterations",
    "inner_steps",
    "products",
    "total_seconds",
    "apriori_seconds",
    *RATIOS,
    "predicted_cost",
    "timing_environment",
]
EFFECT_FIELDS = [
    "study",
    "solver",
    "problem",
    "variant",
    "option",
    "reference",
    "quantity",
    "instances",
    "with_ratio",
    "median",
    "min",
    "max",
    "below_one",
]
STEP_FIELDS = [
    "study",
    "solver",
    "kind",
    "name",
    "problem",
    "instances",
    "failed",
    "median_seconds",
    "min_seconds",
    "max_seconds",
    "median_share",
    "min_share",
    "max_share",
    "median_products",
    "max_relative_error",
    "median_outer",
    "median_inner",
    "median_cost_ratio",
    "min_cost_ratio",
    "max_cost_ratio",
]


def _f(value) -> float:
    return float(value) if value not in ("", None) else nan


def _true(value) -> bool:
    return value is True or value == "True"


def _ratio(numerator: float, denominator: float):
    if numerator != numerator or denominator != denominator or denominator <= 0.0:
        return ""
    return numerator / denominator


def run_times(runs: list[dict]) -> dict[tuple, dict]:
    """Per instance and run: the median seconds of its timings and its counts."""
    grouped = defaultdict(list)
    for row in runs:
        grouped[(row["study"], row["seed"], row["run"])].append(row)
    table = {}
    for key, rows in grouped.items():
        rows.sort(key=lambda r: int(r["repeat"]))
        seconds = [_f(r["seconds"]) for r in rows]
        first = rows[0]
        table[key] = dict(
            timings=len(rows),
            converged=all(_true(r["converged"]) for r in rows),
            run_seconds=statistics.median(seconds),
            run_seconds_min=min(seconds),
            run_seconds_max=max(seconds),
            outer_iterations=int(first["outer_iterations"]),
            inner_steps=int(first["inner_steps"]),
            products=int(first["products"]),
            timing_environment=first.get("timing_environment", ""),
        )
    return table


def reference_of(variant: str, problem: float) -> str:
    """The selection a variant is compared with."""
    if variant == "apriori":
        return ""
    return "baseline" if problem == 1.0 else "path_fresh"


def instances(variants: list[dict], runs: list[dict]) -> list[dict]:
    """``ablation.csv``: every variant of every instance, paired as above."""
    times = run_times(runs)
    index = {
        (v["study"], v["seed"], float(v["problem"]), v["variant"]): v for v in variants
    }

    def measured(v: dict) -> dict | None:
        if v is None or v.get("status") != "ok":
            return None
        run = times.get((v["study"], v["seed"], v["run"]))
        if run is None:
            return None
        selection = _f(v["selection_seconds"])
        return dict(
            run,
            selection_seconds=selection,
            total_seconds=selection + run["run_seconds"],
        )

    rows = []
    for (study, seed, problem, label), v in index.items():
        reference = reference_of(label, problem)
        row = dict(
            study=study,
            solver=v["solver"],
            rows=v["rows"],
            cols=v["cols"],
            seed=int(seed),
            problem=problem,
            lam=v.get("lam", ""),
            variant=label,
            option=v.get("option", ""),
            strategy=v.get("strategy", ""),
            start=v.get("start", ""),
            status=v.get("status", ""),
            reference=reference,
        )
        own = measured(v)
        if own is None:
            rows.append(row)
            continue
        apriori = measured(index.get((study, seed, problem, "apriori")))
        other = measured(index.get((study, seed, problem, reference)))
        row.update(own)
        row.update(
            {k: v[k] for k in ("rho", "tau", "sigma", "stride", "theta", "run")},
            norm=v["norm"],
            pilot=v["pilot"],
            calibration=v["calibration"],
            predicted_cost=v.get("predicted_cost", ""),
            **{f"{step}_seconds": _f(v[f"{step}_seconds"]) for step in STEPS},
        )
        if apriori is not None:
            base = apriori["run_seconds"]
            both = own["converged"] and apriori["converged"]
            row.update(
                apriori_seconds=base,
                selection_ratio=_ratio(own["selection_seconds"], base),
                norm_ratio=_ratio(row["norm_seconds"], base),
                pilot_ratio=_ratio(row["pilot_seconds"], base),
                calibration_ratio=_ratio(row["calibration_seconds"], base),
                run_ratio=_ratio(own["run_seconds"], base) if both else "",
                total_ratio=_ratio(own["total_seconds"], base) if both else "",
                inner_ratio=(
                    _ratio(own["inner_steps"], apriori["inner_steps"]) if both else ""
                ),
            )
        if other is not None:
            both = own["converged"] and other["converged"]
            row.update(
                selection_vs_baseline=_ratio(
                    own["selection_seconds"], other["selection_seconds"]
                ),
                run_vs_baseline=(
                    _ratio(own["run_seconds"], other["run_seconds"]) if both else ""
                ),
                total_vs_baseline=(
                    _ratio(own["total_seconds"], other["total_seconds"]) if both else ""
                ),
            )
        rows.append(row)
    rows.sort(key=lambda r: (r["study"], r["problem"] != 1.0, r["problem"], r["seed"]))
    return rows


def effects(ablation: list[dict]) -> list[dict]:
    """``effects.csv``: each ratio over the instances of a study."""
    grouped = defaultdict(list)
    for row in ablation:
        grouped[(row["study"], row["problem"], row["variant"])].append(row)
    table = []
    for (study, problem, variant), rows in grouped.items():
        for quantity in RATIOS:
            values = [r[quantity] for r in rows if r.get(quantity, "") != ""]
            entry = dict(
                study=study,
                solver=rows[0]["solver"],
                problem=problem,
                variant=variant,
                option=rows[0]["option"],
                reference=rows[0]["reference"],
                quantity=quantity,
                instances=len(rows),
                with_ratio=len(values),
            )
            if values:
                entry.update(
                    median=statistics.median(values),
                    min=min(values),
                    max=max(values),
                    below_one=sum(value < 1.0 for value in values),
                )
            table.append(entry)
    return table


def steps(components: list[dict], ablation: list[dict]) -> list[dict]:
    """``steps.csv``: every step in each of its variants, over the instances."""
    apriori = {
        (r["study"], str(r["seed"]), r["problem"]): r["apriori_seconds"]
        for r in ablation
        if r["variant"] == "apriori" and r.get("apriori_seconds", "") != ""
    }
    exact = {}
    grouped = defaultdict(lambda: defaultdict(list))
    for row in components:
        key = (row["study"], row["solver"], row["kind"], row["name"], row["problem"])
        grouped[key][row["seed"]].append(row)
        if (row["kind"], row["name"], row["status"]) == ("norm", "arpack", "ok"):
            exact[(row["study"], row["seed"])] = _f(row["raw_value"])
    table = []
    for (study, solver, kind, name, problem), seeds in grouped.items():
        if kind == "rule":
            continue
        seconds, shares, products, errors = [], [], [], []
        outer, inner, ratios = [], [], []
        failed = 0
        for seed, rows in seeds.items():
            good = [r for r in rows if r["status"] in ("ok", "converged")]
            if len(good) < len(rows):
                failed += 1
                continue
            value = statistics.median(_f(r["seconds"]) for r in rows)
            seconds.append(value)
            base = apriori.get((study, seed, float(problem)))
            if base:
                shares.append(value / base)
            first = rows[0]
            if kind == "norm":
                products.append(_f(first["products"]))
                reference = exact.get((study, seed))
                if reference:
                    errors.append(abs(_f(first["raw_value"]) - reference) / reference)
            elif kind == "pilot":
                outer.append(_f(first["outer_iterations"]))
                inner.append(_f(first["inner_steps"]))
            elif kind == "calibration":
                ratios.extend(_f(r["c_test"]) / _f(r["c_in"]) for r in rows)
        entry = dict(
            study=study,
            solver=solver,
            kind=kind,
            name=name,
            problem=problem,
            instances=len(seeds),
            failed=failed,
        )
        if seconds:
            entry.update(
                median_seconds=statistics.median(seconds),
                min_seconds=min(seconds),
                max_seconds=max(seconds),
            )
        if shares:
            entry.update(
                median_share=statistics.median(shares),
                min_share=min(shares),
                max_share=max(shares),
            )
        if products:
            entry.update(median_products=statistics.median(products))
        if errors:
            entry.update(max_relative_error=max(errors))
        if outer:
            entry.update(
                median_outer=statistics.median(outer),
                median_inner=statistics.median(inner),
            )
        if ratios:
            entry.update(
                median_cost_ratio=statistics.median(ratios),
                min_cost_ratio=min(ratios),
                max_cost_ratio=max(ratios),
            )
        table.append(entry)
    return table


def _write(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fields, restval="", extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)


def summarize(results: Path) -> dict[str, list[dict]]:
    """The three tables of every study under ``results``."""
    variants, runs, components = [], [], []
    for directory in sorted(p.parent for p in results.glob("*/settings.json")):
        variants += read_tables(directory, "variants")
        runs += read_tables(directory, "runs")
        components += read_tables(directory, "components")
    if not variants:
        raise SystemExit(f"no finished seeds under {results}")
    for row in components:
        row["problem"] = float(row["problem"])
    ablation = instances(variants, runs)
    return dict(
        ablation=ablation,
        effects=effects(ablation),
        steps=steps(components, ablation),
    )


def report(tables: dict[str, list[dict]]) -> str:
    """The medians of the three main ratios, one line per variant."""
    lines = []
    cells = defaultdict(dict)
    for row in tables["effects"]:
        if row.get("median", "") != "":
            key = (row["study"], row["problem"], row["variant"])
            cells[key][row["quantity"]] = row
    for (study, problem, variant), entry in cells.items():
        parts = []
        for quantity in ("selection_ratio", "run_ratio", "total_ratio"):
            if quantity in entry:
                e = entry[quantity]
                parts.append(
                    f"{quantity.split('_')[0]} {e['median']:.2f} "
                    f"[{e['min']:.2f}, {e['max']:.2f}]"
                )
        count = entry.get("total_ratio", {}).get("with_ratio", 0)
        lines.append(
            f"{study} x{problem:g} {variant:>18}: {'  '.join(parts)}  ({count} seeds)"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> dict[str, list[dict]]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    tables = summarize(args.results_dir)
    fields = dict(ablation=ABLATION_FIELDS, effects=EFFECT_FIELDS, steps=STEP_FIELDS)
    for name, rows in tables.items():
        _write(args.results_dir / f"{name}.csv", fields[name], rows)
    print(report(tables))
    print("seconds are relative to the a priori run of the same instance and problem")
    return tables


if __name__ == "__main__":
    main()
