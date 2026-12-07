"""What each option of the ablation changes in the selection, and its effect.

Reads ``<results-dir>/ablation.csv`` (``osqp_ablation.summarize``) and the
studies' ``settings.json`` and writes ``ablation_effects.{png,pdf}``, the
companion of ``plots.osqp_selection_process``:

rows
    One per option, with what it changes; the marks before its name are
    the steps it touches, in the colors of the process figure (the light
    mark is the run).  The settings in the descriptions are read from
    ``settings.json``.
header of option 6
    What ``lambda`` is (the LASSO's objective and the value of the problems
    above, ``lambda_ratio`` of ``settings.json``) and what the rows below
    solve (the factors found in the table).
bars
    Per inner solver: the seconds of the three steps and of the run, each
    divided by the seconds of the a priori run of the same instance and
    stacked (the median over the instances of each part), with a dot per
    instance at its total.  The dashed line at 1 is the a priori run and the
    solid line the total of the reference: the baseline (the selection of
    ``studies_v4``) and, for option 6, the selection made afresh on the
    problem with the other ``lambda``.
numbers
    Beside a reference bar its total in a priori runs (the median over the
    instances); beside every other bar the change of the total against the
    reference (the median over the instances of the ratio within the
    instance).

A bar is the sum of the medians of its parts, so its end and the number can
differ slightly.

    uv run python -m plots.osqp_ablation_effects \\
        --results-dir results/studies_v4_ablation
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from inexact_osqp import run as base
from plots import style
from plots.inexact_osqp import SOLVER_NAMES
from plots.osqp_ablation import ORDER, PARTS, RUN_FILL, read
from plots.osqp_selection_process import STEP_COLORS, _power, _same

MARKS = dict(STEP_COLORS, run=RUN_FILL)
# The settings the descriptions state; every study drawn must agree on them.
SETTINGS = (
    "pilot_eps",
    "loose_pilot_eps",
    "calibration_repetitions",
    "short_calibration",
    "norm_tolerance",
    "norm_inflation",
    "propack_maxiter",
    "lambda_ratio",
)
PATH_ROWS = (
    ("path_fresh", "Selection afresh", ()),
    ("path_reuse_setup", "Norm and calibration reused", ("norm", "calibration")),
    ("path_reuse_all", "Choice reused too", ("norm", "pilot", "calibration")),
)
WIDTH = style.TEXT_WIDTH
LEFT = 2.46  # inches: the column of descriptions
PANEL_GAP = 0.12
ROW = 0.31  # inches per option
PATH_ROW = 0.2  # inches per row of option 6
GROUP_GAP = 0.5  # rows between two factors of option 6
TOP = 0.44  # room for the panel titles
AXIS = 0.42  # ticks and label under a block
BETWEEN = 0.16  # more room between the two blocks
HEADER_PITCH = 0.13  # inches per line of the header of option 6
LEGEND = 0.4
FOOT = 0.56
BAR = 0.62
MINUS = "\N{MINUS SIGN}"


def options(settings: dict) -> list[dict]:
    """The rows of the options that change the selection of one problem."""
    s = settings
    repetitions, depth = s["calibration_repetitions"], base.CALIBRATION_DEPTH
    short = s["short_calibration"]
    inflation = 100.0 * (s["norm_inflation"] - 1.0)
    return [
        dict(
            variant="baseline",
            title="Selection of studies_v4",
            text=(
                f"norm, pilot run to {_power(s['pilot_eps'])}, "
                rf"{repetitions} $\times$ {depth} calibration"
            ),
            steps=(),
        ),
        dict(
            variant="calibration_short",
            title="1  Short calibration",
            text=(
                f"{short[0]} samples of {short[1]} inner iterations, "
                f"not {repetitions} of {depth}"
            ),
            steps=("calibration",),
        ),
        dict(
            variant="calibration_none",
            title="1  No calibration",
            text="a check counted as one inner iteration",
            steps=("calibration",),
        ),
        dict(
            variant="norm_loose",
            title="2  Loose norm",
            text=(
                f"Lanczos to tolerance {s['norm_tolerance']:g}, "
                f"inflated by {inflation:g}%"
            ),
            steps=("norm",),
        ),
        dict(
            variant="pilot_loose",
            title="3  Loose pilot run",
            text=(
                f"stopped at {_power(s['loose_pilot_eps'])} "
                f"instead of {_power(s['pilot_eps'])}"
            ),
            steps=("pilot",),
        ),
        dict(
            variant="warm_start",
            title="4  Start from the pilot",
            text="the run starts at the pilot's iterate, not zero",
            steps=("run",),
        ),
        dict(
            variant="stride_alone",
            title="5  Stride alone",
            text="no pilot run; only the stride $s$ is chosen",
            steps=("pilot",),
        ),
        dict(
            variant="norm_propack",
            title="7  Norm by PROPACK",
            text=f"instead of ARPACK; iteration limit {s['propack_maxiter']:,}",
            steps=("norm",),
        ),
        dict(
            variant="combined",
            title="1, 2, and 3 together",
            text="short calibration, loose norm, loose pilot run",
            steps=("norm", "pilot", "calibration"),
        ),
        dict(
            variant="combined_warm",
            title="1, 2, 3, and 4 together",
            text="the same, and the run starts at that pilot's iterate",
            steps=("norm", "pilot", "calibration", "run"),
        ),
    ]


def path_header(ratio: float, factors: list[float]) -> list[str]:
    """Under the title of option 6: what ``lambda`` is and what its rows solve."""
    values = [f"{factor:g}" for factor in factors]
    if len(values) > 2:
        listed = ", ".join(values[:-1]) + f", and {values[-1]}"
    else:
        listed = " and ".join(values)
    return [
        r"$\lambda$ is the LASSO's regularization weight:",
        r"minimize $(1/2)\,\|D\beta - b\|^2 + \lambda\,\|\beta\|_1$.",
        rf"Above, $\lambda = {ratio:g}\,\|D^T b\|_\infty$ "
        f"({100.0 * ratio:g}% of the value that makes the solution zero).",
        rf"Below, the same $D$ and $b$ with $\lambda$ multiplied by {listed};",
        "the colored marks show what is reused from the problem above.",
    ]


def shown(studies: list[dict]) -> list[dict]:
    """The rows of ``options`` whose variant the campaign ran (in any study)."""
    settings = _same(studies, lambda s: {k: s["settings"][k] for k in SETTINGS})
    known = set().union(*(s["variants"] for s in studies))
    return [row for row in options(settings) if row["variant"] in known]


def load(directory: Path) -> list[dict]:
    """Per study of the directory: its solver, settings, and finished rows."""
    table = directory / "ablation.csv"
    if not table.exists():
        raise SystemExit(f"{table} is missing: run osqp_ablation.summarize first")
    grouped = defaultdict(list)
    variants = defaultdict(set)
    for row in read(table):
        variants[row["study"]].add(row["variant"])
        if row["status"] == "ok":
            grouped[row["study"]].append(row)
    if not grouped:
        raise SystemExit(f"{table} has no finished variant")
    studies = [
        dict(
            study=study,
            solver=rows[0]["solver"],
            rows=rows,
            variants=variants[study],
            settings=json.loads((directory / study / "settings.json").read_text()),
        )
        for study, rows in grouped.items()
    ]
    studies.sort(
        key=lambda s: (
            ORDER.index(s["solver"]) if s["solver"] in ORDER else len(ORDER),
            s["study"],
        )
    )
    return studies


def _values(rows: list[dict], key: str) -> list[float]:
    return [float(r[key]) for r in rows if r.get(key, "") != ""]


def change(rows: list[dict]) -> str:
    """The change of the total against the reference, as a signed percentage."""
    ratios = _values(rows, "total_vs_baseline")
    if not ratios:
        return ""
    percent = round(100.0 * (statistics.median(ratios) - 1.0))
    if percent == 0:
        return "0%"
    return f"{'+' if percent > 0 else MINUS}{abs(percent)}%"


def _stack(ax, y: float, rows: list[dict], reference: bool) -> float:
    """One stacked bar with its dots and its number; returns its right edge."""
    totals = _values(rows, "total_ratio")
    if not totals:
        ax.text(0.03, y, "no converged run", va="center", fontsize=6.3)
        return 0.0
    left = 0.0
    for key, _, color in PARTS:
        values = _values(rows, key)
        if not values:
            continue
        width = statistics.median(values)
        run = key == "run_ratio"
        ax.barh(
            y,
            width,
            left=left,
            height=BAR,
            color=color,
            edgecolor=style.INK_SECONDARY if run else style.SURFACE,
            linewidth=0.6 if run else 0.8,
            zorder=2,
        )
        left += width
    ax.plot(
        totals,
        [y] * len(totals),
        linestyle="none",
        marker="o",
        markersize=2.3,
        markerfacecolor=style.INK,
        markeredgecolor=style.SURFACE,
        markeredgewidth=0.4,
        zorder=4,
    )
    edge = max(max(totals), left)
    ax.annotate(
        f"{statistics.median(totals):.2f}" if reference else change(rows),
        (edge, y),
        xytext=(3, 0),
        textcoords="offset points",
        va="center",
        ha="left",
        fontsize=6.5,
        fontweight="bold" if reference else "normal",
        color=style.INK,
        bbox=dict(facecolor=style.SURFACE, edgecolor="none", pad=0.6),
        zorder=5,
    )
    return edge


def _reference_line(ax, rows: list[dict], low: float, high: float) -> None:
    totals = _values(rows, "total_ratio")
    if totals:
        x = statistics.median(totals)
        ax.plot([x, x], [low, high], color=style.INK_SECONDARY, linewidth=0.7, zorder=3)


def _finish(ax, limit: float, low: float, high: float, label: bool) -> None:
    ax.plot(
        [1.0, 1.0],
        [low, high],
        color=style.INK,
        linewidth=0.7,
        linestyle=(0, (3, 2)),
        zorder=3,
    )
    ax.set_xlim(0.0, max(limit, 1.0) * 1.3)
    ax.set_ylim(high, low)
    ax.set_yticks([])
    ax.grid(axis="y", visible=False)
    ax.set_facecolor("none")
    ax.tick_params(axis="x", labelsize=6.5)
    if label:
        ax.set_xlabel("Seconds / a priori run", fontsize=7)


def _marks(ax, steps: tuple[str, ...], y: float, height: float) -> None:
    for index, step in enumerate(steps):
        ax.add_patch(
            Rectangle(
                (0.02 + 0.075 * index, y - height / 2),
                0.055,
                height,
                facecolor=MARKS[step],
                edgecolor=style.INK_SECONDARY if step == "run" else "none",
                linewidth=0.6,
                zorder=3,
            )
        )


def _legend(fig, y: float) -> None:
    handles = [
        Patch(
            facecolor=color,
            edgecolor=style.INK_SECONDARY if key == "run_ratio" else style.SURFACE,
            linewidth=0.6,
            label=label,
        )
        for key, label, color in PARTS
    ]
    handles += [
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markersize=3.0,
            markerfacecolor=style.INK,
            markeredgecolor=style.SURFACE,
            label="One instance, total",
        ),
        Line2D(
            [],
            [],
            color=style.INK,
            linewidth=0.7,
            linestyle=(0, (3, 2)),
            label="A priori run",
        ),
        Line2D(
            [], [], color=style.INK_SECONDARY, linewidth=0.7, label="Reference, total"
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower left",
        ncol=7,
        frameon=False,
        fontsize=6.5,
        handlelength=1.2,
        handletextpad=0.5,
        columnspacing=1.0,
        borderaxespad=0.0,
        bbox_to_anchor=(0.0, y),
    )


def footer(studies: list[dict]) -> str:
    rows = [r for s in studies for r in s["rows"]]
    seeds = [len({r["seed"] for r in s["rows"]}) for s in studies]
    low, high = min(seeds), max(seeds)
    count = f"{low}" if low == high else f"{low} to {high}"
    hosts = len({r["timing_environment"] for r in rows if r["timing_environment"]})
    return (
        f"{int(rows[0]['rows']):,} by {int(rows[0]['cols']):,} LASSO, {count} "
        f"instance{'' if high == 1 else 's'} per inner solver, timed on "
        f"{'one host' if hosts == 1 else f'{hosts} hosts'}.  A bar: the medians "
        "over the instances of the steps and of the run.\n"
        "A number in bold: the reference's total in a priori runs.  Any other "
        "number: the change of the total against the reference\n"
        "of its block (the baseline; for option 6, the selection made afresh on "
        "that problem), within the instance, at the median."
    )


def figure(studies: list[dict], stem: Path) -> list[Path]:
    rows = shown(studies)
    cells = []
    for study in studies:
        grouped = defaultdict(list)
        for row in study["rows"]:
            grouped[(float(row["problem"]), row["variant"])].append(row)
        cells.append(grouped)
    factors = sorted({p for g in cells for p, _ in g if p != 1.0}, reverse=True)
    spots = [
        (g * (len(PATH_ROWS) + GROUP_GAP) + i, factor, i)
        for g, factor in enumerate(factors)
        for i in range(len(PATH_ROWS))
    ]
    units = len(factors) * len(PATH_ROWS) + max(len(factors) - 1, 0) * GROUP_GAP
    main_height, path_height = len(rows) * ROW, units * PATH_ROW
    lines = []
    if factors:
        ratio = _same(studies, lambda s: s["settings"]["lambda_ratio"])
        lines = path_header(ratio, factors)
    # The title of option 6 stays beside the axis of the block above; every
    # line under it moves the block of option 6 down.
    between = BETWEEN + HEADER_PITCH * max(len(lines) - 1, 0)
    below = (between + path_height + AXIS) if factors else 0.0
    height = TOP + main_height + AXIS + below + LEGEND + FOOT
    main_top = height - TOP
    path_top = main_top - main_height - AXIS - between
    fig = style.plt.figure(figsize=(WIDTH, height))
    back = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    back.set_xlim(0.0, WIDTH)
    back.set_ylim(0.0, height)
    back.axis("off")

    for index, row in enumerate(rows):
        y = main_top - (index + 0.5) * ROW
        _marks(back, row["steps"], y, 0.2)
        back.text(
            0.34, y + 0.062, row["title"], va="center", fontsize=6.8, fontweight="bold"
        )
        back.text(0.34, y - 0.068, row["text"], va="center", fontsize=6.2)
        if index:
            back.plot(
                [0.0, WIDTH],
                [y + ROW / 2, y + ROW / 2],
                color=style.GRID,
                linewidth=0.5,
                zorder=1,
            )
    back.text(
        0.34,
        main_top + 0.13,
        "Option and what it changes",
        va="center",
        fontsize=7.5,
        fontweight="medium",
    )
    if factors:
        head = path_top + HEADER_PITCH * (len(lines) + 1)
        back.plot(
            [0.0, LEFT - 0.12],
            [head + 0.14, head + 0.14],
            color=style.GRID,
            linewidth=0.5,
            zorder=1,
        )
        back.text(
            0.34,
            head,
            r"6  The same design with another $\lambda$",
            va="center",
            fontsize=6.8,
            fontweight="bold",
        )
        for index, line in enumerate(lines, 1):
            back.text(
                0.34, head - HEADER_PITCH * index, line, va="center", fontsize=6.2
            )
    for spot, factor, i in spots:
        y = path_top - (spot + 0.5) * PATH_ROW
        _marks(back, PATH_ROWS[i][2], y, 0.13)
        if i == 0:
            back.text(
                0.34,
                y,
                rf"${factor:g}\,\lambda$",
                va="center",
                fontsize=6.8,
                fontweight="bold",
            )
        back.text(0.86, y, PATH_ROWS[i][1], va="center", fontsize=6.2)

    panel = (WIDTH - LEFT - PANEL_GAP * (len(studies) - 1) - 0.04) / len(studies)
    for column, (study, grouped) in enumerate(zip(studies, cells, strict=True)):
        x = LEFT + column * (panel + PANEL_GAP)
        ax = fig.add_axes(
            [
                x / WIDTH,
                (main_top - main_height) / height,
                panel / WIDTH,
                main_height / height,
            ]
        )
        limit = 0.0
        for index, row in enumerate(rows):
            edge = _stack(ax, index, grouped[(1.0, row["variant"])], index == 0)
            limit = max(limit, edge)
        _reference_line(ax, grouped[(1.0, rows[0]["variant"])], -0.5, len(rows) - 0.5)
        _finish(ax, limit, -0.5, len(rows) - 0.5, label=True)
        name = SOLVER_NAMES.get(study["solver"], study["solver"])
        ax.set_title(name.replace(" on the ", " on the\n"), fontsize=7.5, pad=4)
        if not factors:
            continue
        ax = fig.add_axes(
            [
                x / WIDTH,
                (path_top - path_height) / height,
                panel / WIDTH,
                path_height / height,
            ]
        )
        limit = 0.0
        for spot, factor, i in spots:
            edge = _stack(ax, spot, grouped[(factor, PATH_ROWS[i][0])], i == 0)
            limit = max(limit, edge)
            if i == 0:
                _reference_line(
                    ax,
                    grouped[(factor, PATH_ROWS[0][0])],
                    spot - 0.5,
                    spot + len(PATH_ROWS) - 0.5,
                )
        _finish(ax, limit, -0.5, units - 0.5, label=True)

    _legend(fig, FOOT / height)
    fig.text(
        0.0,
        0.0,
        footer(studies),
        ha="left",
        va="bottom",
        fontsize=6.3,
        linespacing=1.35,
        color=style.INK,
    )
    return style.save(fig, stem)


def main(argv: list[str] | None = None) -> list[Path]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None, help="path without suffix")
    args = parser.parse_args(argv)
    studies = load(args.results_dir)
    style.apply()
    written = figure(studies, args.output or args.results_dir / "ablation_effects")
    for path in written:
        print(path)
    return written


if __name__ == "__main__":
    main()
