"""Figures of the inexact OSQP studies (``inexact_osqp/run.py``).

    uv run python -m plots.inexact_osqp --results-dir results/inexact_osqp_v1

Per study, from its ``seed*/runs.csv``, ``histories.csv``, and
``landscape.csv``:

``<study>/rho_tau.{png,pdf}``
    Left: the predicted total inner work ``W(rho, tau)`` of the heuristic
    (contours of ``log10 W`` for one instance, ``--seed``), the grid runs
    labeled with their measured inner iterations (median over the
    instances; a cross marks a pair that did not converge on some instance),
    the best grid pair ringed, and the oracle and pilot choices.  Right:
    measured inner iterations against the predicted ``W`` for every
    converged grid run of every instance, with the heuristic runs.
``<study>/sweeps.{png,pdf}``
    ``||zeta_k||_H`` against inner iterations for the near-exact baseline,
    the ``sigma`` sweep, and ``sigma*`` (one instance); inner iterations
    against ``sigma`` and seconds against the stride ``s`` (medians and range
    over the converged instances, with a count where some did not converge),
    with ``sigma*`` and ``s*`` marked; and the wall-clock of each method over
    the near-exact run of the same instance (``total_seconds``, so the
    heuristics carry their parameter selection and OSQP its factorization):
    median and range over the instances where both converged, next to how
    many instances each method converged on out of all it ran on, and how
    many near-exact runs converged (``outcomes``).

``overview.{png,pdf}`` in ``--results-dir``: the last panel for every study.

Times compare within an instance: each instance of a study runs in one Slurm
task on one node, so ratios to that instance's near-exact run do not mix
hosts.
"""

from __future__ import annotations

import argparse
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from inexact_osqp.run import committed_histories, read_tables
from plots import style

nan = float("nan")
COMPARED = (
    ("osqp", "OSQP (direct)"),
    ("osqp_untouched", "OSQP (direct), its own stop first"),
    ("osqp_fixed", "OSQP (direct), fixed pair"),
    ("best_grid", "Best grid pair"),
    ("rho_tau_oracle", r"$(\rho,\tau)$ heuristic, reference distance"),
    ("rho_tau_pilot", r"$(\rho,\tau)$ heuristic, pilot distance"),
    ("sigma_star", r"$\sigma^\star$"),
    ("stride_star", r"$s^\star$"),
    ("all_oracle", "All heuristics, reference distance"),
    ("all_pilot", "All heuristics, pilot distance"),
)
PILOT_MARKER = "D"


def _f(row: dict, key: str) -> float:
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return nan


def _ok(row: dict) -> bool:
    return row.get("converged") == "True"


def _median(values) -> float:
    values = [v for v in values if not math.isnan(v)]
    return statistics.median(values) if values else nan


def _by_seed(rows):
    out = defaultdict(dict)
    for row in rows:
        out[int(row["seed"])][row["label"]] = row
    return out


def rho_tau_figure(directory: Path, seed: int | None) -> list[Path]:
    runs = read_tables(directory, "runs")
    grid = [r for r in runs if r["group"] == "grid"]
    heuristic = [r for r in runs if r["label"] in ("rho_tau_oracle", "rho_tau_pilot")]
    if not grid:
        return []
    seeds = sorted({int(r["seed"]) for r in runs})
    seed = seeds[0] if seed is None else seed
    landscape = [
        r for r in read_tables(directory, "landscape") if int(r["seed"]) == seed
    ]
    fig, (left, right) = style.plt.subplots(1, 2, figsize=style.MODEL_SIZE)
    if landscape:
        lr = np.array(sorted({_f(r, "log10_rho") for r in landscape}))
        lt = np.array(sorted({_f(r, "log10_tau") for r in landscape}))
        values = np.full((len(lt), len(lr)), nan)
        index_r = {v: i for i, v in enumerate(lr)}
        index_t = {v: i for i, v in enumerate(lt)}
        for r in landscape:
            values[index_t[_f(r, "log10_tau")], index_r[_f(r, "log10_rho")]] = _f(
                r, "log10_work"
            )
        finite = values[np.isfinite(values)]
        low = math.floor(finite.min())
        levels = np.arange(low, low + 6.5, 0.5)
        contours = left.contour(
            lr, lt, values, levels=levels, colors=style.CONTOUR, linewidths=0.6
        )
        left.clabel(contours, levels[::2], fmt="%g", fontsize=6, colors=style.INK)
    pairs = defaultdict(list)
    for r in grid:
        pairs[(_f(r, "rho"), _f(r, "tau"))].append(r)
    medians = {}
    for (rho, tau), rows in pairs.items():
        x, y = math.log10(rho), math.log10(tau)
        if all(_ok(r) for r in rows):
            medians[(rho, tau)] = _median([_f(r, "inner_steps") for r in rows])
            left.plot(x, y, "o", color=style.MEASURED, markersize=4)
            left.annotate(
                f"{medians[(rho, tau)]:,.0f}",
                (x, y),
                textcoords="offset points",
                xytext=(0, 4),
                ha="center",
                fontsize=6,
                color=style.INK,
            )
        else:
            left.plot(x, y, "x", color=style.MUTED, markersize=5)
    if medians:
        best = min(medians, key=medians.get)
        left.plot(
            math.log10(best[0]),
            math.log10(best[1]),
            "o",
            markersize=10,
            markerfacecolor="none",
            markeredgecolor=style.INK,
            markeredgewidth=1.0,
            label="Best grid pair",
        )
    for label, marker, name in (
        ("rho_tau_oracle", style.ACCENT_MARKER, "Heuristic, reference distance"),
        ("rho_tau_pilot", PILOT_MARKER, "Heuristic, pilot distance"),
    ):
        rows = [r for r in heuristic if r["label"] == label]
        if rows:
            left.plot(
                [math.log10(_f(r, "rho")) for r in rows],
                [math.log10(_f(r, "tau")) for r in rows],
                marker,
                color=style.ACCENT,
                markersize=6 if marker == style.ACCENT_MARKER else 4,
                markerfacecolor=style.ACCENT
                if marker == style.ACCENT_MARKER
                else "none",
                linestyle="none",
                label=name,
            )
    left.set_xlabel(r"$\log_{10}\rho$")
    left.set_ylabel(r"$\log_{10}\tau$")
    span = [math.log10(v) for pair in pairs for v in pair]
    left.set_xlim(min(span) - 0.6, max(span) + 0.6)
    left.set_ylim(min(span) - 0.6, max(span) + 0.9)
    left.set_title(r"Predicted $\log_{10}\mathcal{W}$ and measured inner iterations")
    handles, labels = left.get_legend_handles_labels()
    done = [r for r in grid if _ok(r) and not math.isnan(_f(r, "predicted_work"))]
    right.loglog(
        [_f(r, "predicted_work") for r in done],
        [_f(r, "inner_steps") for r in done],
        "o",
        color=style.MEASURED,
        markersize=3.5,
        label="Grid pairs",
    )
    for label, marker, name in (
        ("rho_tau_oracle", style.ACCENT_MARKER, "Heuristic, reference distance"),
        ("rho_tau_pilot", PILOT_MARKER, "Heuristic, pilot distance"),
    ):
        rows = [r for r in heuristic if r["label"] == label and _ok(r)]
        if rows:
            right.loglog(
                [_f(r, "predicted_work") for r in rows],
                [_f(r, "inner_steps") for r in rows],
                marker,
                color=style.ACCENT,
                markersize=6 if marker == style.ACCENT_MARKER else 4,
                markerfacecolor=style.ACCENT
                if marker == style.ACCENT_MARKER
                else "none",
                linestyle="none",
                label=name,
            )
    right.set_xlabel(r"Predicted work $\mathcal{W}(\rho,\tau)$")
    right.set_ylabel("Measured inner iterations")
    right.set_title("Prediction against measurement")
    more, names = right.get_legend_handles_labels()
    for handle, name in zip(more, names, strict=True):
        if name not in labels:
            handles.append(handle)
            labels.append(name)
    unconverged = style.plt.Line2D(
        [], [], marker="x", color=style.MUTED, linestyle="none", markersize=5
    )
    handles.append(unconverged)
    labels.append("Not converged on some instance")
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    return style.save(fig, directory / "rho_tau")


@dataclass
class Outcomes:
    """Every instance's outcome of each compared method, and the paired ratios.

    ``ran`` and ``converged`` count over every instance on which the method
    ran, whatever the near-exact run did; ``ratios`` holds ``total_seconds``
    over that instance's near-exact ``total_seconds`` only where both
    converged (paired), and ``baseline`` counts the instances where the
    near-exact run converged.  Nothing is dropped silently: a failed baseline
    shows as fewer pairs, a failed method as fewer converged.
    """

    instances: int = 0
    baseline: int = 0
    mixed: int = 0  # pairs timed in different environments, left out
    ran: dict = field(default_factory=lambda: defaultdict(int))
    converged: dict = field(default_factory=lambda: defaultdict(int))
    ratios: dict = field(default_factory=lambda: defaultdict(list))


def outcomes(runs: list[dict]) -> Outcomes:
    out = Outcomes()
    for labels in _by_seed(runs).values():
        out.instances += 1
        exact = labels.get("exact")
        base = _f(exact, "total_seconds") if exact and _ok(exact) else nan
        out.baseline += int(not math.isnan(base))
        grid = [r for r in labels.values() if r["group"] == "grid"]
        for key, _ in COMPARED:
            if key == "best_grid":
                if not grid:
                    continue
                done = [r for r in grid if _ok(r)]
                # The best grid pair of the instance, or a failed one.
                row = (
                    min(done, key=lambda r: _f(r, "total_seconds")) if done else grid[0]
                )
            else:
                row = labels.get(key)
            if row is None:
                continue
            out.ran[key] += 1
            if _ok(row):
                out.converged[key] += 1
                if math.isnan(base):
                    continue
                if row.get("timing_environment") != exact.get("timing_environment"):
                    out.mixed += 1  # timed on other hardware: no ratio
                    continue
                out.ratios[key].append(_f(row, "total_seconds") / base)
    return out


def _ratio_panel(ax, runs: list[dict], title: str) -> None:
    result = outcomes(runs)
    shown = [(k, name) for k, name in COMPARED if result.ran.get(k)]
    for i, (key, _) in enumerate(shown):
        values = result.ratios.get(key, [])
        y = len(shown) - 1 - i
        color = (
            style.ACCENT
            if key.startswith(("all", "rho", "sigma", "stride"))
            else (style.REFERENCE if key.startswith("osqp") else style.MEASURED)
        )
        if values:
            ax.plot([min(values), max(values)], [y, y], color=color, linewidth=1.0)
            ax.plot(statistics.median(values), y, "o", color=color, markersize=5)
        ax.annotate(
            f"{result.converged.get(key, 0)} of {result.ran[key]} converged",
            xy=(1.01, y),
            xycoords=("axes fraction", "data"),
            ha="left",
            va="center",
            fontsize=6,
            color=style.INK,
        )
    if not any(result.ratios.values()):
        # Say why the panel is empty: no compared row ran in this study (a
        # solver without verified constants runs only its sweeps), no
        # baseline converged, or no compared row converged where it did.
        if not shown:
            why = (
                "None of the compared rows runs in this study\n(see its sweeps figure)"
            )
        elif not result.baseline:
            why = "No instance where the near-exact solve converged"
        else:
            why = "No compared row converged where the near-exact solve did"
        ax.set_xlim(0.1, 10.0)
        ax.text(
            0.5,
            0.5,
            why,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=7,
            color=style.INK,
        )
    ax.axvline(1.0, color=style.MUTED, linewidth=0.8, linestyle="--")
    ax.set_xscale("log")
    # Ratios read better as plain numbers at 1, 2, 5, 10, ... (as in
    # plots/sdp.py) than as crowded powers of ten.
    ax.xaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(range(len(shown)))
    ax.set_yticklabels([name for _, name in reversed(shown)], fontsize=6.5)
    mixed = (
        f"; {result.mixed} pairs timed on other hardware left out"
        if result.mixed
        else ""
    )
    ax.set_xlabel(
        "Wall-clock with parameter selection over the near-exact solve\n"
        f"(paired instances; near-exact converged on {result.baseline} "
        f"of {result.instances}{mixed})"
    )
    ax.set_title(title)


SOLVER_NAMES = {
    "gmres_kkt": "GMRES on the KKT system",
    "gmres_schur": "GMRES on the Schur complement",
    "cg_schur": "CG on the Schur complement",
    "nystrom_schur": "Nystrom-PCG on the Schur complement",
}


def study_title(runs: list[dict]) -> str:
    """``10,000 x 5,000 LASSO, GMRES on the Schur complement, theta = 1.6``."""
    inexact = [r for r in runs if r["group"] != "osqp"] or runs
    first = inexact[0]
    solver = SOLVER_NAMES.get(first["solver"], first["solver"])
    return (
        f"{int(first['rows']):,} by {int(first['cols']):,} LASSO, {solver}, "
        rf"$\theta = {float(first['theta']):g}$"
    )


def _mark_unconverged(ax, runs: list[dict], key: str) -> None:
    """Write ``k of n converged`` under every swept value some instance missed.

    The medians and ranges of the sweep panels are over converged runs; this
    keeps the others visible instead of dropping them silently.
    """
    total, done = defaultdict(int), defaultdict(int)
    for r in runs:
        total[_f(r, key)] += 1
        done[_f(r, key)] += int(_ok(r))
    for x, n in total.items():
        if done[x] < n:
            ax.annotate(
                f"{done[x]} of {n}\nconverged",
                xy=(x, 0.03),
                xycoords=("data", "axes fraction"),
                ha="center",
                va="bottom",
                fontsize=5.5,
                color=style.INK,
            )


def sweeps_figure(directory: Path, seed: int | None) -> list[Path]:
    runs = read_tables(directory, "runs")
    sigma_runs = [r for r in runs if r["group"] == "sigma"]
    stride_runs = [r for r in runs if r["group"] == "stride"]
    if not sigma_runs and not stride_runs:
        return []
    seeds = sorted({int(r["seed"]) for r in runs})
    seed = seeds[0] if seed is None else seed
    histories = defaultdict(list)
    for row in committed_histories(directory):
        if int(row["seed"]) == seed:
            histories[row["label"]].append(row)
    fig, axes = style.plt.subplots(2, 2, figsize=(style.TEXT_WIDTH, 4.6))
    ax = axes[0, 0]
    sweep = sorted(
        {r["label"] for r in sigma_runs if r["label"] != "sigma_star"},
        key=lambda label: float(label.removeprefix("sigma")),
    )
    colors = style.sweep_colors(len(sweep))
    markers = style.sweep_markers(len(sweep))
    series = [("exact", "Near-exact", style.REFERENCE, style.REFERENCE_MARKER)]
    series += [
        (label, rf"$\sigma = {label.removeprefix('sigma')}$", c, m)
        for label, c, m in zip(sweep, colors, markers, strict=True)
    ]
    series.append(("sigma_star", r"$\sigma^\star$", style.ACCENT, style.ACCENT_MARKER))
    delta = nan
    for label, name, color, marker in series:
        rows = histories.get(label)
        if not rows:
            continue
        x = [_f(r, "inner_total") for r in rows]
        if any(math.isnan(v) for v in x):
            # Tables written before inner_total existed: the running sum is
            # exact when the history was not thinned (every k is stored).
            if [int(r["k"]) for r in rows] != list(range(len(rows))):
                continue
            x = np.cumsum([_f(r, "steps") for r in rows]).tolist()
        y = [_f(r, "zeta") for r in rows]
        ax.semilogy(
            x,
            y,
            color=color,
            marker=marker,
            markevery=max(len(x) // 6, 1),
            markersize=4,
            linewidth=1.2,
            label=name,
        )
        match = [r for r in runs if int(r["seed"]) == seed and r["label"] == label]
        if match:
            delta = _f(match[0], "delta")
    if not math.isnan(delta):
        ax.axhline(delta, color=style.MUTED, linestyle="--", linewidth=0.8)
    ax.set_xlabel("Inner iterations")
    ax.set_ylabel(r"$\|\zeta_k\|_H$")
    ax.set_title(f"Terminal quantity, instance {seed}")
    ax.legend(fontsize=6, ncol=2)

    ax = axes[0, 1]
    by_sigma = defaultdict(list)
    for r in sigma_runs:
        if _ok(r) and r["label"] != "sigma_star":
            by_sigma[_f(r, "sigma")].append(_f(r, "inner_steps"))
    xs = sorted(by_sigma)
    if xs:
        ax.plot(
            xs,
            [statistics.median(by_sigma[x]) for x in xs],
            "o-",
            color=style.MEASURED,
            label="Sweep",
        )
        ax.vlines(
            xs,
            [min(by_sigma[x]) for x in xs],
            [max(by_sigma[x]) for x in xs],
            color=style.MEASURED,
            linewidth=0.8,
        )
    star = [r for r in sigma_runs if r["label"] == "sigma_star" and _ok(r)]
    if star:
        ax.plot(
            [_f(r, "sigma") for r in star],
            [_f(r, "inner_steps") for r in star],
            style.ACCENT_MARKER,
            color=style.ACCENT,
            markersize=6,
            linestyle="none",
            label=r"$\sigma^\star$",
        )
    exact = [_f(r, "inner_steps") for r in runs if r["label"] == "exact" and _ok(r)]
    if exact:
        ax.axhline(
            statistics.median(exact),
            color=style.REFERENCE,
            linestyle="--",
            linewidth=0.8,
            label="Near-exact",
        )
    ax.set_xscale("log")
    ax.set_ylim(bottom=0)
    ax.set_xlabel(r"Inexactness $\sigma$")
    ax.set_ylabel("Inner iterations")
    ax.set_title(r"Inner work against $\sigma$ ($s = 1$)")
    _mark_unconverged(ax, sigma_runs, "sigma")
    ax.legend(fontsize=6)

    ax = axes[1, 0]
    by_stride = defaultdict(list)
    for r in stride_runs:
        if _ok(r) and r["label"] != "stride_star":
            by_stride[_f(r, "stride")].append(_f(r, "seconds"))
    xs = sorted(by_stride)
    if xs:
        ax.plot(
            xs,
            [statistics.median(by_stride[x]) for x in xs],
            "o-",
            color=style.MEASURED,
            label="Sweep",
        )
        ax.vlines(
            xs,
            [min(by_stride[x]) for x in xs],
            [max(by_stride[x]) for x in xs],
            color=style.MEASURED,
            linewidth=0.8,
        )
    star = [r for r in stride_runs if r["label"] == "stride_star" and _ok(r)]
    if star:
        ax.plot(
            [_f(r, "stride") for r in star],
            [_f(r, "seconds") for r in star],
            style.ACCENT_MARKER,
            color=style.ACCENT,
            markersize=6,
            linestyle="none",
            label=r"$s^\star$",
        )
    ax.set_xscale("log")
    ax.set_xlabel("Stride $s$")
    ax.set_ylabel("Seconds")
    sigma_g = _median([_f(r, "sigma") for r in stride_runs])
    ax.set_title(rf"Wall-clock against the stride ($\sigma = {sigma_g:g}$)")
    _mark_unconverged(ax, stride_runs, "stride")
    ax.legend(fontsize=6)

    _ratio_panel(axes[1, 1], runs, "Methods against the near-exact solve")
    fig.tight_layout()
    return style.save(fig, directory / "sweeps")


def overview(results: Path, directories: list[Path]) -> list[Path]:
    studies = [(d.name, read_tables(d, "runs")) for d in directories]
    # Every study with runs, also one whose baseline never converged.
    studies = [(name, runs) for name, runs in studies if runs]
    if not studies:
        return []
    height = 1.0 + 1.6 * len(studies)
    fig, axes = style.plt.subplots(
        len(studies), 1, figsize=(style.TEXT_WIDTH * 0.75, height), squeeze=False
    )
    for ax, (_, runs) in zip(axes[:, 0], studies, strict=True):
        _ratio_panel(ax, runs, study_title(runs))
    fig.tight_layout()
    return style.save(fig, results / "overview")


def main(argv: list[str] | None = None) -> list[Path]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--study", action="append", help="study name (default: all)")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)
    style.apply()
    directories = sorted(
        {path.parent.parent for path in args.results_dir.glob("*/seed*/runs.csv")}
    )
    if args.study:
        directories = [d for d in directories if d.name in args.study]
    if not directories:
        raise SystemExit(f"no studies under {args.results_dir}")
    written = []
    for directory in directories:
        written.extend(rho_tau_figure(directory, args.seed))
        written.extend(sweeps_figure(directory, args.seed))
    written.extend(overview(args.results_dir, directories))
    for path in written:
        print(path)
    return written


if __name__ == "__main__":
    main()
