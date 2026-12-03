"""Figures of the parameter-selection studies (``osqp_selection/run.py``).

    uv run python -m plots.osqp_selection --results-dir results/studies_v4

Per study, from its ``seed*/runs.csv``, ``histories.csv``, and
``landscape.csv`` (through the tables of ``osqp_selection.summarize``):

``<study>/rho_tau.{png,pdf}``
    Left: the predicted total inner work ``W(rho, tau)`` at the a priori
    ``sigma`` and stride (contours of ``log10 W`` for one instance,
    ``--seed``), the grid runs labeled with their measured inner iterations
    (median over the instances; a cross marks a pair that did not converge on
    some instance), the best grid pair and the a priori pair ringed, and the
    pair every instance gets from the ``(rho, tau)`` rule and from the joint
    optimization.  Right: measured inner iterations against the predicted
    ``W`` for every converged grid run of every instance, with the rule's
    runs.
``<study>/strategies.{png,pdf}``
    Every way of choosing the parameters against the a priori run of the same
    instance (``rho = tau = 1``, ``sigma = 0.1``, ``s = 1`` by default):
    paired ratios of inner iterations, of seconds, and of seconds with the
    parameter selection (median and range over the instances where both
    converged).  The upper block holds the choices of ``(rho, tau)`` alone
    (other a priori pairs, the grid, and the rule), the lower block the
    strategies for all the parameters; the two have their own axes, since
    a bad a priori pair costs orders of magnitude and the strategies differ
    by tens of percent.  A filled marker uses the reference distance (or no
    distance), a hollow one the pilot distance; a hollow triangle is a lower
    bound (the weakest over the instances on which the row was stopped by a
    budget while the a priori run converged); rows that did not converge on
    every instance say on how many.
``<study>/convergence.{png,pdf}``
    The terminal residuals ``max(||h_k||, ||A x_k - zbar_k||)`` of one
    instance (``--seed``) against inner iterations and against seconds, for
    the near-exact solve, the a priori run, and the strategies (pilot
    distance).

``overview.{png,pdf}`` in ``--results-dir``: the last column of every
study's ``strategies`` figure (seconds with the parameter selection).

Times compare within an instance: each instance runs in one Slurm task on
one node, so no ratio mixes hosts.  Color follows the strategy in every
figure, and every strategy has its own marker shape.
"""

from __future__ import annotations

import argparse
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from osqp_selection import summarize
from osqp_selection.run import read_tables
from plots import style
from plots.inexact_osqp import SOLVER_NAMES

nan = float("nan")
# One color and one marker per strategy, the same in every figure: the six
# sweep hues and vermillion (the paper's rule, as in the earlier figures),
# validated together (``plots/style.py``); the a priori choices wear the
# secondary ink and the near-exact baseline black.
APRIORI = style.INK_SECONDARY
STRATEGY = {
    "exact": (style.REFERENCE, style.REFERENCE_MARKER),
    "apriori": (APRIORI, "s"),
    "grid": (APRIORI, "o"),
    "rho_tau": (style.ACCENT, style.ACCENT_MARKER),
    "sigma_only": (style.OKABE_ITO["sky"], "s"),
    "stride_only": (style.OKABE_ITO["green"], "^"),
    "separate": (style.OKABE_ITO["orange"], "D"),
    "alternating": (style.OKABE_ITO["purple"], "v"),
    "joint": (style.OKABE_ITO["blue"], "o"),
    "joint_theta": (style.TOL_WINE, "p"),
}
# Rows of the two blocks: (row name, strategy, labels drawn in the row).  The
# first label is drawn filled, the second (the pilot distance) hollow.
PAIR_ROWS = (
    ("OSQP's default pair", "apriori", ("apriori_osqp",)),
    ("Median grid pair", "grid", ("grid_median",)),
    ("Best grid pair, in hindsight", "grid", ("grid_best",)),
    (r"$(\rho,\tau)$ rule", "rho_tau", ("rho_tau_oracle", "rho_tau_pilot")),
)
STRATEGY_ROWS = (
    (r"$(\rho,\tau)$ rule alone", "rho_tau", ("rho_tau_oracle", "rho_tau_pilot")),
    (r"$\sigma^\star$ alone", "sigma_only", ("sigma_only",)),
    (r"$s^\star$ alone", "stride_only", ("stride_only",)),
    ("Separately, one rule each", "separate", ("separate_oracle", "separate_pilot")),
    (
        "Alternating to a fixed point",
        "alternating",
        ("alternating_oracle", "alternating_pilot"),
    ),
    ("Jointly", "joint", ("joint_oracle", "joint_pilot")),
    (
        r"Jointly, $\theta$ too",
        "joint_theta",
        ("joint_theta_oracle", "joint_theta_pilot"),
    ),
    ("Near-exact inner solve", "exact", ("exact",)),
)
QUANTITY_TITLES = {
    "outer_iterations": "Outer iterations",
    "inner_steps": "Inner iterations",
    "products": "Matrix-vector products",
    "seconds": "Seconds",
    "total_seconds": "Seconds with selection",
}
OVERVIEW_ORDER = ("gmres_schur", "gmres_kkt", "cg_schur")
# The share of an axis, from the left, that the marks of a row with a count of
# converged instances may use; the count is written in the rest.
COUNT_CLEAR = 0.78
CONVERGENCE = (
    ("exact", "exact", "Near-exact inner solve"),
    ("apriori", "apriori", "A priori"),
    ("rho_tau_pilot", "rho_tau", r"$(\rho,\tau)$ rule"),
    ("separate_pilot", "separate", "Separately"),
    ("joint_pilot", "joint", "Jointly"),
    ("joint_theta_pilot", "joint_theta", r"Jointly, $\theta$ too"),
)


def _f(row: dict, key: str) -> float:
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return nan


def _ok(row: dict) -> bool:
    return str(row.get("converged")) == "True"


def _median(values) -> float:
    values = [v for v in values if not math.isnan(v)]
    return statistics.median(values) if values else nan


def study_title(runs: list[dict]) -> str:
    """``100,000 by 50,000 LASSO, GMRES on the Schur complement``."""
    first = runs[0]
    solver = SOLVER_NAMES.get(first["solver"], first["solver"])
    return f"{int(first['rows']):,} by {int(first['cols']):,} LASSO, {solver}"


def _marker(ax, x, y, strategy: str, hollow: bool = False, **kwargs):
    color, marker = STRATEGY[strategy]
    return ax.plot(
        x,
        y,
        marker,
        color=color,
        markerfacecolor=style.SURFACE if hollow else color,
        markeredgecolor=color,
        markeredgewidth=1.0,
        linestyle="none",
        **kwargs,
    )


# -- (rho, tau) ------------------------------------------------------------------


def rho_tau_figure(directory: Path, runs: list[dict], seed: int | None) -> list[Path]:
    grid = [r for r in runs if r["group"] == "grid"]
    if not grid:
        return []
    seeds = sorted({r["seed"] for r in runs})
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
        # No inline labels: they would land on the counts of the grid pairs.
        left.contour(
            lr, lt, values, levels=levels, colors=style.CONTOUR, linewidths=0.6
        )
    pairs = defaultdict(list)
    for r in grid:
        pairs[(_f(r, "rho"), _f(r, "tau"))].append(r)
    medians = {
        pair: _median([_f(r, "inner_steps") for r in rows])
        for pair, rows in pairs.items()
        if all(_ok(r) for r in rows)
    }
    start = [r for r in runs if r["label"] == "apriori"]
    # The ringed pairs: their labels sit above the rings.
    ringed = {min(medians, key=medians.get)} if medians else set()
    if start:
        ringed.add((_f(start[0], "rho"), _f(start[0], "tau")))
    chosen = (
        ("rho_tau_oracle", "rho_tau", False, r"$(\rho,\tau)$ rule, reference distance"),
        ("rho_tau_pilot", "rho_tau", True, r"$(\rho,\tau)$ rule, pilot distance"),
        ("joint_oracle", "joint", False, "Jointly, reference distance"),
        ("joint_pilot", "joint", True, "Jointly, pilot distance"),
    )
    picked = [
        (math.log10(_f(r, "rho")), math.log10(_f(r, "tau")))
        for r in runs
        if r["label"] in {label for label, *_ in chosen}
    ]
    for rho, tau in pairs:
        x, y = math.log10(rho), math.log10(tau)
        if (rho, tau) in medians:
            _marker(left, x, y, "grid", markersize=3.5)
            # The count sits above its pair, or beside it when chosen pairs
            # are drawn just above.
            beside = (rho, tau) not in ringed and any(
                abs(px - x) < 0.35 and 0.0 < py - y < 0.8 for px, py in picked
            )
            left.annotate(
                f"{medians[(rho, tau)]:,.0f}",
                (x, y),
                textcoords="offset points",
                xytext=(-5, 0) if beside else (0, 8 if (rho, tau) in ringed else 4),
                ha="right" if beside else "center",
                va="center" if beside else "baseline",
                fontsize=6,
                color=style.INK,
            )
        else:
            left.plot(x, y, "x", color=style.MUTED, markersize=5)
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            color=APRIORI,
            linestyle="none",
            markersize=3.5,
            label="Grid pair (a priori), with its inner iterations",
        ),
        Line2D(
            [],
            [],
            marker="x",
            color=style.MUTED,
            linestyle="none",
            markersize=5,
            label="Not converged on some instance",
        ),
    ]
    if landscape:
        handles.insert(
            0,
            Line2D(
                [],
                [],
                color=style.CONTOUR,
                linewidth=0.8,
                label=r"Predicted $\mathcal{W}$, levels half a decade apart",
            ),
        )
    if medians:
        best = min(medians, key=medians.get)
        handles += left.plot(
            math.log10(best[0]),
            math.log10(best[1]),
            "o",
            markersize=10,
            markerfacecolor="none",
            markeredgecolor=style.INK,
            markeredgewidth=1.0,
            linestyle="none",
            label="Best grid pair",
        )
    if start:
        handles += left.plot(
            math.log10(_f(start[0], "rho")),
            math.log10(_f(start[0], "tau")),
            "s",
            markersize=11,
            markerfacecolor="none",
            markeredgecolor=APRIORI,
            markeredgewidth=1.0,
            linestyle="none",
            label="A priori pair",
        )
    for label, strategy, hollow, name in chosen:
        rows = [r for r in runs if r["label"] == label]
        if rows:
            handles += _marker(
                left,
                [math.log10(_f(r, "rho")) for r in rows],
                [math.log10(_f(r, "tau")) for r in rows],
                strategy,
                hollow,
                markersize=4 if hollow else 6,
                label=name,
            )
    left.set_xlabel(r"$\log_{10}\rho$")
    left.set_ylabel(r"$\log_{10}\tau$")
    span = [math.log10(v) for pair in pairs for v in pair]
    left.set_xlim(min(span) - 0.6, max(span) + 0.6)
    left.set_ylim(min(span) - 0.6, max(span) + 0.9)
    left.set_title(r"Predicted $\log_{10}\mathcal{W}$ and measured inner iterations")
    done = [r for r in grid if _ok(r) and not math.isnan(_f(r, "predicted_work"))]
    right.loglog(
        [_f(r, "predicted_work") for r in done],
        [_f(r, "inner_steps") for r in done],
        "o",
        color=APRIORI,
        markersize=3.5,
    )
    for label, strategy, hollow, _ in chosen[:2]:
        rows = [r for r in runs if r["label"] == label and _ok(r)]
        if rows:
            _marker(
                right,
                [_f(r, "predicted_work") for r in rows],
                [_f(r, "inner_steps") for r in rows],
                strategy,
                hollow,
                markersize=4 if hollow else 6,
            )
    right.set_xlabel(r"Predicted work $\mathcal{W}(\rho,\tau)$")
    right.set_ylabel("Measured inner iterations")
    right.set_title("Prediction against measurement")
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    # The panels keep their height: a legend of more than four rows makes the
    # figure taller by its extra rows.
    rows = math.ceil(len(handles) / 2)
    width, height = fig.get_size_inches()
    extra = 0.18 * max(0, rows - 4)
    fig.set_size_inches(width, height + extra)
    bottom = (0.04 + 0.045 * min(rows, 4)) * height + extra
    fig.tight_layout(rect=(0, bottom / (height + extra), 1, 1))
    return style.save(fig, directory / "rho_tau")


# -- strategies --------------------------------------------------------------------


def _collect(ratios: list[dict], quantity: str) -> dict:
    """Per label: the paired ratios against the a priori run, and the outcomes."""
    out = defaultdict(lambda: dict(both=[], lower=[], ran=0, converged=0))
    for entry in ratios:
        if entry["baseline"] != "apriori" or entry["quantity"] != quantity:
            continue
        cell = out[entry["label"]]
        if entry["outcome"] in ("missing", "mixed_environment"):
            continue
        cell["ran"] += 1
        cell["converged"] += entry["outcome"] in ("both", "label_only")
        if math.isfinite(entry["ratio"]):
            if entry["outcome"] == "both":
                cell["both"].append(entry["ratio"])
            elif entry["outcome"] == "baseline_only":
                cell["lower"].append(entry["ratio"])
    return out


def _block(ax, rows, cells: dict, names: bool) -> None:
    """One block of rows in one quantity: median and range of the paired ratios."""
    shown = [row for row in rows if any(cells.get(k, {}).get("ran") for k in row[2])]
    counted = []  # the rightmost mark of every row that carries a count
    for i, (_, strategy, labels) in enumerate(shown):
        y = len(shown) - 1 - i
        color, _ = STRATEGY[strategy]
        offsets = (0.0,) if len(labels) == 1 else (0.17, -0.17)
        for label, offset, hollow in zip(labels, offsets, (False, True), strict=False):
            cell = cells.get(label)
            if not cell or not cell["ran"]:
                continue
            values = cell["both"]
            if values:
                ax.plot(
                    [min(values), max(values)],
                    [y + offset] * 2,
                    color=color,
                    linewidth=1.0,
                    solid_capstyle="butt",
                )
                _marker(
                    ax,
                    statistics.median(values),
                    y + offset,
                    strategy,
                    hollow,
                    markersize=4.5,
                )
            if cell["lower"]:
                # Stopped by a budget where the a priori run converged: the
                # true ratio is at least this on each of those instances.
                ax.plot(
                    min(cell["lower"]),
                    y + offset,
                    ">",
                    markerfacecolor=style.SURFACE,
                    markeredgecolor=color,
                    markeredgewidth=0.9,
                    markersize=4.5,
                    linestyle="none",
                )
            if cell["converged"] < cell["ran"]:
                ax.annotate(
                    f"{cell['converged']} of {cell['ran']}",
                    xy=(0.99, y + offset),
                    xycoords=("axes fraction", "data"),
                    ha="right",
                    va="center",
                    fontsize=5.5,
                    color=style.INK,
                )
                counted += values + cell["lower"]
    ax.axvline(1.0, color=style.MUTED, linewidth=0.8, linestyle="--", zorder=0)
    ax.set_xscale("log")
    low, high = ax.get_xlim()
    if counted:  # the counts sit at the right edge: keep the marks clear of them
        ax.set_xlim(low, max(high, low * (max(counted) / low) ** (1 / COUNT_CLEAR)))
    low, high = ax.get_xlim()
    if high / low < 3.0:  # keep at least the ticks 0.5, 1, 2 in view
        ax.set_xlim(min(low, 0.6), max(high, 1.7))
    low, high = ax.get_xlim()
    # Ratios read as plain numbers; a narrow range gets the ticks in between.
    subs = (1.0, 2.0, 5.0) if high / low > 12.0 else (1.0, 1.5, 2.0, 3.0, 5.0, 7.0)
    ax.xaxis.set_major_locator(LogLocator(subs=subs))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(-0.6, len(shown) - 0.4)
    ax.set_yticks(range(len(shown)))
    ax.set_yticklabels([name for name, _, _ in reversed(shown)] if names else [])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)


def _legend(fig, anchor: float) -> None:
    ink = style.INK
    handles = [
        Line2D([], [], marker="o", color=ink, linestyle="none", markersize=4.5, label=a)
        for a in ("Reference distance, or none needed",)
    ]
    handles.append(
        Line2D(
            [],
            [],
            marker="o",
            color=ink,
            markerfacecolor=style.SURFACE,
            linestyle="none",
            markersize=4.5,
            label="Pilot distance (the pilot run charged)",
        )
    )
    handles.append(
        Line2D(
            [],
            [],
            marker=">",
            color=ink,
            markerfacecolor=style.SURFACE,
            linestyle="none",
            markersize=4.5,
            label="Stopped by the budget: at least this",
        )
    )
    fig.legend(
        handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, anchor)
    )


def _columns(fig, columns: list[tuple[str, dict]], footer: str) -> None:
    """The two blocks for every column: ``(title, cells)`` per column."""
    heights = [len(PAIR_ROWS), len(STRATEGY_ROWS)]
    axes = fig.subplots(
        2,
        len(columns),
        squeeze=False,
        gridspec_kw=dict(height_ratios=heights, hspace=0.32, wspace=0.12),
    )
    for j, (title, cells) in enumerate(columns):
        _block(axes[0, j], PAIR_ROWS, cells, names=j == 0)
        _block(axes[1, j], STRATEGY_ROWS, cells, names=j == 0)
        axes[0, j].set_title(title)
    fig.supxlabel(footer, fontsize=8, y=0.06)
    _legend(fig, 0.0)
    tall = any("\n" in title for title, _ in columns)
    fig.subplots_adjust(left=0.27, right=0.985, top=0.9 if tall else 0.93, bottom=0.22)


def _footer(studies: list[list[dict]], quantity: str = "") -> str:
    """What the ratios are of, and on how many instances the baseline converged."""
    base = [r for runs in studies for r in runs if r["label"] == "apriori"]
    done = sum(_ok(r) for r in base)
    first = base[0] if base else {}
    return (
        f"{quantity}atio to the a priori run of the same instance\n"
        rf"($\rho = {_f(first, 'rho'):g}$, $\tau = {_f(first, 'tau'):g}$, "
        rf"$\sigma = {_f(first, 'sigma'):g}$, $s = {_f(first, 'stride'):g}$, "
        rf"$\theta = {_f(first, 'theta'):g}$; "
        f"it converged on {done} of {len(base)} instances)"
    )


def strategies_figure(directory: Path, runs: list[dict], ratios) -> list[Path]:
    if not any(r["label"] == "apriori" for r in runs):
        return []
    fig = style.plt.figure(figsize=(style.TEXT_WIDTH, 4.3))
    columns = [
        (QUANTITY_TITLES[q], _collect(ratios, q))
        for q in ("inner_steps", "seconds", "total_seconds")
    ]
    _columns(fig, columns, _footer([runs], "R"))
    return style.save(fig, directory / "strategies")


def overview(results: Path, studies: list[tuple[list[dict], list[dict]]]) -> list[Path]:
    studies = [s for s in studies if any(r["label"] == "apriori" for r in s[0])]
    if not studies:
        return []
    # The campaign's order of inner solvers, whatever the directories are named.
    studies.sort(
        key=lambda s: (
            OVERVIEW_ORDER.index(s[0][0]["solver"])
            if s[0][0]["solver"] in OVERVIEW_ORDER
            else len(OVERVIEW_ORDER),
            s[0][0]["study"],
        )
    )
    fig = style.plt.figure(figsize=(style.TEXT_WIDTH, 4.3))
    columns = [
        (
            SOLVER_NAMES.get(runs[0]["solver"], runs[0]["solver"]).replace(
                " on the ", " on the\n"
            ),
            _collect(ratios, "total_seconds"),
        )
        for runs, ratios in studies
    ]
    footer = _footer([runs for runs, _ in studies], "Seconds with selection: r")
    _columns(fig, columns, footer)
    return style.save(fig, results / "overview")


# -- convergence -------------------------------------------------------------------


def convergence_figure(directory: Path, runs: list[dict], seed) -> list[Path]:
    seeds = sorted({r["seed"] for r in runs})
    seed = seeds[0] if seed is None else seed
    histories = defaultdict(list)
    for row in read_tables(directory, "histories"):
        if int(row["seed"]) == seed:
            histories[row["label"]].append(row)
    if not histories:
        return []
    fig, axes = style.plt.subplots(1, 2, figsize=style.MODEL_SIZE, sharey=True)
    handles = []
    for label, strategy, name in CONVERGENCE:
        rows = histories.get(label)
        if not rows:
            continue
        rows.sort(key=lambda r: int(r["k"]))
        residual = [max(_f(r, "h_norm"), _f(r, "primal_norm")) for r in rows]
        color, marker = STRATEGY[strategy]
        for ax, key in zip(axes, ("inner_total", "elapsed"), strict=True):
            (line,) = ax.semilogy(
                [_f(r, key) for r in rows],
                residual,
                color=color,
                marker=marker,
                markevery=max(len(rows) // 6, 1),
                markersize=4,
                linewidth=1.2,
                label=name,
            )
        handles.append(line)
    eps = _median([_f(r, "eps") for r in runs if r["seed"] == seed])
    for ax in axes:
        ax.axhline(eps, color=style.MUTED, linestyle="--", linewidth=0.8)
    axes[0].set_xlabel("Inner iterations")
    axes[1].set_xlabel("Seconds")
    axes[0].set_ylabel(r"$\max(\|h_k\|,\ \|Ax_k - \bar z_k\|)$")
    axes[0].set_title(f"Terminal residuals, instance {seed}")
    axes[1].set_title("The same runs against time")
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    return style.save(fig, directory / "convergence")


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
    written, studies = [], []
    for directory in directories:
        runs = summarize.instances(read_tables(directory, "runs"))
        if not runs:
            continue
        ratios = summarize.ratios(runs)
        studies.append((runs, ratios))
        written.extend(rho_tau_figure(directory, runs, args.seed))
        written.extend(strategies_figure(directory, runs, ratios))
        written.extend(convergence_figure(directory, runs, args.seed))
    written.extend(overview(args.results_dir, studies))
    for path in written:
        print(path)
    return written


if __name__ == "__main__":
    main()
