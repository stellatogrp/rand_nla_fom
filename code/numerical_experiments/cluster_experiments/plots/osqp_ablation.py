"""Figures of an ablation of the selection phase (``osqp_ablation``).

Reads ``<results-dir>/ablation.csv`` (``osqp_ablation.summarize``) and writes

``ablation.{png,pdf}``
    One panel per inner solver, one row per variant of the selection: the
    seconds of its three steps (the norm of the design, the pilot run, the
    calibration) and of the run, each divided by the seconds of the a priori
    run of the same instance and stacked (the median over the instances of
    each part); a dot per instance at its total and the median total as a
    number.  The dashed line at 1 is the a priori run.
``path.{png,pdf}``
    The same on the other problems of each design (``lambda`` times a
    factor): the selection made afresh, with the norm and the costs reused,
    and with the choice of the instance itself reused too.

A bar is the sum of the medians of its parts and the number is the median of
the instances' totals, so the two can differ slightly.  The rule's own
arithmetic (at most a tenth of a second) is in the totals and not drawn.

    uv run python -m plots.osqp_ablation --results-dir results/studies_v4_ablation
"""

from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from plots import style
from plots.inexact_osqp import SOLVER_NAMES

ORDER = ("gmres_schur", "gmres_kkt", "cg_schur")
# The three steps are a validated categorical palette (dataviz checks, light
# surface); the run is a light neutral bar with a dark outline, set apart by
# lightness, so no hue is needed for it.
RUN_FILL = "#e9e8e2"
PARTS = (
    ("norm_ratio", "Norm of the design", style.OKABE_ITO["blue"]),
    ("pilot_ratio", "Pilot run", style.OKABE_ITO["orange"]),
    ("calibration_ratio", "Calibration", style.OKABE_ITO["green"]),
    ("run_ratio", "Run", RUN_FILL),
)
ROWS = (
    ("apriori", "A priori values, no selection"),
    ("baseline", "Selection as in studies_v4"),
    ("calibration_short", "1: short calibration"),
    ("calibration_none", "1: no calibration"),
    ("norm_loose", "2: loose norm"),
    ("pilot_loose", "3: loose pilot run"),
    ("warm_start", "4: start from the pilot's pair"),
    ("stride_alone", "5: stride alone"),
    ("norm_propack", "7: norm by PROPACK"),
    ("combined", "1, 2, and 3 together"),
    ("combined_warm", "1, 2, 3, and 4 together"),
)
PATH_ROWS = (
    ("path_fresh", "selection afresh"),
    ("path_reuse_setup", "6: norm and costs reused"),
    ("path_reuse_all", "6: choice reused too"),
)
BAR = 0.62


def read(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _values(rows: list[dict], key: str) -> list[float]:
    return [float(r[key]) for r in rows if r.get(key, "") != ""]


def _panel(ax, layout: list[tuple[float, list[dict], str]], names: bool) -> None:
    """``layout``: per row its height ``y``, its instances, and its label."""
    limit = 1.0
    for y, rows, _ in layout:
        totals = _values(rows, "total_ratio")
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
        if not totals:
            ax.text(
                0.03, y, "no converged run", va="center", fontsize=6.5, color=style.INK
            )
            continue
        ax.plot(
            totals,
            [y] * len(totals),
            linestyle="none",
            marker="o",
            markersize=2.6,
            markerfacecolor=style.INK,
            markeredgecolor=style.SURFACE,
            markeredgewidth=0.4,
            zorder=4,
        )
        edge = max(max(totals), left)
        limit = max(limit, edge)
        ax.annotate(
            f"{statistics.median(totals):.2f}",
            (edge, y),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=6.5,
            color=style.INK,
            # Legible where the number crosses the a priori line.
            bbox=dict(facecolor=style.SURFACE, edgecolor="none", pad=0.8),
            zorder=5,
        )
    ax.axvline(1.0, color=style.INK, linewidth=0.7, linestyle=(0, (3, 2)), zorder=3)
    ax.set_xlim(0.0, limit * 1.22)
    ax.set_ylim(min(y for y, _, _ in layout) - 0.7, max(y for y, _, _ in layout) + 0.7)
    ax.set_yticks([y for y, _, _ in layout])
    ax.set_yticklabels([label for _, _, label in layout] if names else [])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Seconds / a priori run")


def _legend(fig) -> None:
    handles = [
        Patch(
            facecolor=color,
            edgecolor=style.INK_SECONDARY if key == "run_ratio" else style.SURFACE,
            linewidth=0.6,
            label=label,
        )
        for key, label, color in PARTS
    ]
    handles.append(
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markersize=3.0,
            markerfacecolor=style.INK,
            markeredgecolor=style.SURFACE,
            label="One instance, total",
        )
    )
    handles.append(
        Line2D(
            [],
            [],
            color=style.INK,
            linewidth=0.7,
            linestyle=(0, (3, 2)),
            label="A priori run",
        )
    )
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=6,
        frameon=False,
        fontsize=7,
        handlelength=1.4,
        columnspacing=1.2,
        bbox_to_anchor=(0.5, 0.0),
    )


def _studies(rows: list[dict]) -> list[tuple[str, list[dict]]]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["study"]].append(row)
    studies = sorted(
        grouped.items(),
        key=lambda item: (
            ORDER.index(item[1][0]["solver"])
            if item[1][0]["solver"] in ORDER
            else len(ORDER),
            item[0],
        ),
    )
    return studies


def _footer(rows: list[dict]) -> str:
    first = rows[0]
    seeds = defaultdict(set)
    for row in rows:
        seeds[row["study"]].add(row["seed"])
    low, high = min(map(len, seeds.values())), max(map(len, seeds.values()))
    count = f"{low}" if low == high else f"{low} to {high}"
    hosts = len({r["timing_environment"] for r in rows if r["timing_environment"]})
    where = "one host" if hosts == 1 else f"{hosts} hosts"
    return (
        f"{int(first['rows']):,} by {int(first['cols']):,} LASSO, {count} "
        f"instance{'' if high == 1 else 's'} per inner solver, timed on {where}; "
        "the number is the median total"
    )


def _figure(studies, layouts, stem: Path, footer: str) -> list[Path]:
    count = max(len(layout) for layout in layouts)
    height = 0.25 * count + 1.35
    fig, axes = style.plt.subplots(
        1, len(studies), figsize=(style.TEXT_WIDTH, height), squeeze=False
    )
    for index, (ax, (_, rows), layout) in enumerate(
        zip(axes[0], studies, layouts, strict=True)
    ):
        _panel(ax, layout, names=index == 0)
        name = SOLVER_NAMES.get(rows[0]["solver"], rows[0]["solver"])
        ax.set_title(name.replace(" on the ", " on the\n"))
    _legend(fig)
    fig.text(0.5, 0.075, footer, ha="center", va="bottom", fontsize=6.5)
    fig.tight_layout(rect=(0.0, 0.12, 1.0, 1.0), w_pad=1.0)
    return style.save(fig, stem)


def ablation_figure(results: Path, rows: list[dict], known: set[str]) -> list[Path]:
    """``known``: the variants of the campaign; a row of another one is not drawn."""
    rows = [r for r in rows if float(r["problem"]) == 1.0]
    studies = _studies(rows)
    shown = [(variant, label) for variant, label in ROWS if variant in known]
    layouts = []
    for _, study_rows in studies:
        cells = defaultdict(list)
        for row in study_rows:
            cells[row["variant"]].append(row)
        layouts.append(
            [
                (-float(i), cells[variant], label)
                for i, (variant, label) in enumerate(shown)
            ]
        )
    return _figure(studies, layouts, results / "ablation", _footer(rows))


def path_figure(results: Path, rows: list[dict]) -> list[Path]:
    rows = [r for r in rows if float(r["problem"]) != 1.0]
    if not rows:
        return []
    studies = _studies(rows)
    factors = sorted({float(r["problem"]) for r in rows}, reverse=True)
    layouts = []
    for _, study_rows in studies:
        cells = defaultdict(list)
        for row in study_rows:
            cells[(float(row["problem"]), row["variant"])].append(row)
        layout, y = [], 0.0
        for factor in factors:
            for index, (variant, label) in enumerate(PATH_ROWS):
                prefix = rf"${factor:g}\,\lambda$, " if index == 0 else ""
                layout.append((y, cells[(factor, variant)], prefix + label))
                y -= 1.0
            y -= 0.5
        layouts.append(layout)
    return _figure(studies, layouts, results / "path", _footer(rows))


def main(argv: list[str] | None = None) -> list[Path]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    table = args.results_dir / "ablation.csv"
    if not table.exists():
        raise SystemExit(f"{table} is missing: run osqp_ablation.summarize first")
    rows = read(table)
    known = {r["variant"] for r in rows}
    rows = [r for r in rows if r["status"] == "ok"]
    style.apply()
    written = ablation_figure(args.results_dir, rows, known)
    written += path_figure(args.results_dir, rows)
    for path in written:
        print(path)
    return written


if __name__ == "__main__":
    main()
