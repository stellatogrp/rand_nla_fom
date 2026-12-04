"""The selection of the parameters of inexact OSQP as a process, with its time.

Reads, from every ``--results-dir``, ``ablation.csv`` and ``steps.csv``
(``osqp_ablation.summarize``) and the studies' ``settings.json``, and writes
``selection_process.{png,pdf}`` into the first directory (or ``--output``):

top
    The steps of the baseline selection (that of ``studies_v4``) in the
    order they run: the norm of the design, the pilot run, the calibration,
    and the rule, each with what it computes and what it gives the rule,
    then the run at the chosen parameters.  The settings in the cards (the a
    priori values, the tolerances, the calibration's samples) are read from
    ``settings.json`` and the counts from ``steps.csv``.
bottom
    One bar per inner solver: the share of the selection's seconds that
    each step takes.  A share is the median over the instances of the step's
    seconds divided by the seconds of all steps of the same instance; the
    medians are scaled to add up to one.  The rule's share is too small to
    draw and is stated in the footer.  Beside each bar: the selection's
    seconds (when all instances were timed on one host) and the same in
    units of a run at the a priori values of the same instance.

With several directories (say a workstation and the cluster) the bars are
grouped by directory, labeled by ``--label``.

    uv run python -m plots.osqp_selection_process \\
        --results-dir results/studies_v4_ablation_laptop --label Workstation
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

from matplotlib.patches import FancyBboxPatch, Rectangle

from inexact_osqp import run as base
from plots import style
from plots.inexact_osqp import SOLVER_NAMES
from plots.osqp_ablation import ORDER, RUN_FILL

# The colors of the three timed steps are those of ``plots.osqp_ablation``.
STEP_COLORS = {
    "norm": style.OKABE_ITO["blue"],
    "pilot": style.OKABE_ITO["orange"],
    "calibration": style.OKABE_ITO["green"],
    "rule": style.INK_SECONDARY,
}
# Black text is the more legible on orange and green, white on blue.
LABEL_INK = {"norm": style.SURFACE, "pilot": style.INK, "calibration": style.INK}
PARTS = ("norm", "pilot", "calibration", "rule")
# The settings the cards state; every study drawn must agree on them.
SETTINGS = (
    "apriori_rho",
    "apriori_tau",
    "apriori_sigma",
    "apriori_stride",
    "pilot_eps",
    "calibration_repetitions",
    "eps",
)
WIDTH = style.TEXT_WIDTH
CARDS_HEIGHT = 1.7  # inches: the row of cards
BAR_ROW = 0.27  # inches per bar
GROUP_GAP = 0.6  # rows between two groups (room for the group's label)
BAR = 0.6
LABEL_FROM = 0.07  # a segment narrower than this share carries no number


def read(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _percentages(shares: dict[str, float]) -> dict[str, int]:
    """Whole percentages that add up to 100 (largest remainders)."""
    floors = {k: int(100 * v) for k, v in shares.items()}
    left = 100 - sum(floors.values())
    order = sorted(shares, key=lambda k: 100 * shares[k] - floors[k], reverse=True)
    for key in order[:left]:
        floors[key] += 1
    return floors


def load(directory: Path) -> list[dict]:
    """Per study of one results directory: the baseline selection's time."""
    table = directory / "ablation.csv"
    if not table.exists():
        raise SystemExit(f"{table} is missing: run osqp_ablation.summarize first")
    rows = [
        r
        for r in read(table)
        if r["variant"] == "baseline"
        and float(r["problem"]) == 1.0
        and r["status"] == "ok"
    ]
    if not rows:
        raise SystemExit(f"{table} has no finished baseline selection")
    steps = {
        (s["study"], s["kind"], s["name"]): s
        for s in read(directory / "steps.csv")
        if float(s["problem"]) == 1.0
    }
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["study"]].append(row)
    studies = []
    for study, group in grouped.items():
        shares = defaultdict(list)
        for row in group:
            seconds = {k: float(row[f"{k}_seconds"]) for k in PARTS}
            total = sum(seconds.values())
            for key in PARTS:
                shares[key].append(seconds[key] / total)
        medians = {k: statistics.median(v) for k, v in shares.items()}
        scale = sum(medians.values())
        settings = json.loads((directory / study / "settings.json").read_text())
        studies.append(
            dict(
                study=study,
                solver=group[0]["solver"],
                rows=int(group[0]["rows"]),
                cols=int(group[0]["cols"]),
                instances=len(group),
                hosts=len({r["timing_environment"] for r in group}),
                shares={k: v / scale for k, v in medians.items()},
                seconds=statistics.median(float(r["selection_seconds"]) for r in group),
                runs=statistics.median(float(r["selection_ratio"]) for r in group),
                rule_seconds=max(float(r["rule_seconds"]) for r in group),
                rule_share=max(shares["rule"]),
                settings=settings,
                products=float(steps[(study, "norm", "arpack")]["median_products"]),
                outer=float(steps[(study, "pilot", "standard")]["median_outer"]),
            )
        )
    studies.sort(
        key=lambda s: (
            ORDER.index(s["solver"]) if s["solver"] in ORDER else len(ORDER),
            s["study"],
        )
    )
    return studies


def _same(studies: list[dict], value) -> object:
    """The one value every study has, or an error naming the two found."""
    values = {json.dumps(value(s), sort_keys=True) for s in studies}
    if len(values) != 1:
        raise SystemExit(f"the studies differ in a setting of the cards: {values}")
    return json.loads(values.pop())


def _range(values: list[int]) -> str:
    low, high = min(values), max(values)
    return f"{low:,}" if low == high else f"{low:,} to {high:,}"


def _power(value: float) -> str:
    """A power of ten as such (``1e-2`` as 10 to the -2); other values plainly."""
    text = f"{value:.0e}"
    mantissa, exponent = text.split("e")
    if mantissa != "1" or int(exponent) == 0 or float(text) != value:
        return f"{value:g}"
    return rf"$10^{{{int(exponent)}}}$"


def cards(studies: list[dict]) -> list[dict]:
    """The text of the cards, with the campaign's settings and counts."""
    s = _same(studies, lambda study: {k: study["settings"][k] for k in SETTINGS})
    products = _range([int(study["products"]) for study in studies])
    outer_text = _range([int(study["outer"]) for study in studies])
    outer_text += " outer iterations"
    apriori = (
        f"({s['apriori_rho']:g}, {s['apriori_tau']:g}, "
        f"{s['apriori_sigma']:g}, {s['apriori_stride']:g})"
    )
    return [
        dict(
            key="norm",
            title="1  Norm of the design",
            does=(
                "Largest singular value of\n"
                "$D$ by Lanczos (ARPACK),\n"
                "to machine precision:\n"
                f"{products} products with $D$, $D^T$"
            ),
            gives=(
                r"Gives $\|D\|$, which sets"
                "\nthe contraction\n"
                r"constants $(\alpha, C_0)$"
                "\nof the inner solver"
            ),
        ),
        dict(
            key="pilot",
            title="2  Pilot run",
            does=(
                "The method at the a priori\n"
                r"values $(\rho, \tau, \sigma, s) =$"
                "\n"
                f"{apriori}, to {_power(s['pilot_eps'])}:\n"
                f"{outer_text}"
            ),
            gives=(
                "Gives an estimate of the\n"
                r"distance $d_H(\rho, \tau)$ to the"
                "\nsolution, for the bound\n"
                "on the outer iterations"
            ),
        ),
        dict(
            key="calibration",
            title="3  Calibration",
            does=(
                f"{s['calibration_repetitions']} timed samples, after\n"
                f"{base.CALIBRATION_WARMUP} of warm-up, each of\n"
                f"{base.CALIBRATION_DEPTH} inner iterations\n"
                "and a check"
            ),
            gives=(
                r"Gives the seconds $c_{\mathrm{in}}$"
                "\nof an inner iteration\n"
                r"and $c_{\mathrm{test}}$ of a check"
            ),
        ),
        dict(
            key="rule",
            title="4  Rule",
            does=(
                "Minimize the predicted\n"
                "seconds of a run over\n"
                r"$(\rho, \tau, \sigma, s)$: a grid, then"
                "\nNelder-Mead"
            ),
            gives="Gives the parameters\n" r"$(\rho, \tau, \sigma, s)$",
        ),
        dict(
            key="run",
            title="Run",
            does=f"The method\nat the chosen\nvalues, to {_power(s['eps'])}",
            gives="",
        ),
    ]


def _draw_cards(ax, content: list[dict]) -> None:
    """A row of cards in an axes whose units are inches."""
    gap, run_width, height = 0.15, 0.82, CARDS_HEIGHT - 0.06
    width = (WIDTH - gap * (len(content) - 1) - run_width) / (len(content) - 1)
    left, top = 0.0, CARDS_HEIGHT - 0.03
    for index, card in enumerate(content):
        run = card["key"] == "run"
        w = run_width if run else width
        ax.add_patch(
            FancyBboxPatch(
                (left, top - height),
                w,
                height,
                boxstyle="round,pad=0,rounding_size=0.045",
                facecolor=RUN_FILL if run else style.SURFACE,
                edgecolor=style.INK_SECONDARY,
                linewidth=0.6,
                zorder=2,
            )
        )
        if not run:
            ax.add_patch(
                Rectangle(
                    (left + 0.07, top - 0.3),
                    0.075,
                    0.21,
                    facecolor=STEP_COLORS[card["key"]],
                    edgecolor="none",
                    zorder=3,
                )
            )
        x = left + (0.09 if run else 0.2)
        ax.text(
            x,
            top - 0.195,
            card["title"],
            ha="left",
            va="center",
            fontsize=7.0,
            fontweight="bold",
            color=style.INK,
            zorder=4,
        )
        ax.text(
            left + 0.09,
            top - 0.38,
            card["does"],
            ha="left",
            va="top",
            fontsize=6.3,
            linespacing=1.3,
            color=style.INK,
            zorder=4,
        )
        if card["gives"]:
            ax.plot(
                [left + 0.09, left + w - 0.09],
                [top - 0.93, top - 0.93],
                color=style.GRID,
                linewidth=0.6,
                zorder=3,
            )
            ax.text(
                left + 0.09,
                top - 0.99,
                card["gives"],
                ha="left",
                va="top",
                fontsize=6.3,
                linespacing=1.3,
                color=style.INK,
                zorder=4,
            )
        if index:
            ax.annotate(
                "",
                xy=(left - 0.015, top - height / 2),
                xytext=(left - gap + 0.015, top - height / 2),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=style.INK,
                    linewidth=0.7,
                    mutation_scale=6,
                    shrinkA=0,
                    shrinkB=0,
                ),
                zorder=5,
            )
        left += w + gap
    ax.set_xlim(0.0, WIDTH)
    ax.set_ylim(0.0, CARDS_HEIGHT)
    ax.axis("off")


def _draw_bars(ax, groups: list[tuple[str, list[dict]]]) -> None:
    y, ticks, names = 0.0, [], []
    for label, studies in groups:
        if len(groups) > 1:
            ax.text(
                0.0,
                y + 0.62,
                label,
                ha="left",
                va="center",
                fontsize=7,
                fontweight="bold",
                color=style.INK,
            )
        for study in studies:
            left = 0.0
            percent = _percentages(study["shares"])
            for key in PARTS:
                share = study["shares"][key]
                if key != "rule":
                    ax.barh(
                        y,
                        share,
                        left=left,
                        height=BAR,
                        color=STEP_COLORS[key],
                        edgecolor=style.SURFACE,
                        linewidth=0.8,
                        zorder=2,
                    )
                    if share >= LABEL_FROM:
                        ax.text(
                            left + share / 2,
                            y,
                            f"{percent[key]}%",
                            ha="center",
                            va="center",
                            fontsize=7,
                            color=LABEL_INK[key],
                            zorder=3,
                        )
                left += share
            runs = f"{study['runs']:.2f} runs"
            if study["hosts"] == 1:
                runs = f"{study['seconds']:.1f} s = {runs}"
            ax.text(1.02, y, runs, ha="left", va="center", fontsize=7, color=style.INK)
            ticks.append(y)
            names.append(SOLVER_NAMES.get(study["solver"], study["solver"]))
            y -= 1.0
        y -= GROUP_GAP
    ax.text(
        1.02,
        max(ticks) + 0.62,
        "All steps together",
        ha="left",
        va="center",
        fontsize=7,
        fontweight="bold",
        color=style.INK,
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(min(ticks) - 0.55, max(ticks) + (0.95 if len(groups) > 1 else 0.9))
    ax.set_yticks(ticks)
    ax.set_yticklabels(names)
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Share of the selection's time")


def _count(values: list[int]) -> str:
    low, high = min(values), max(values)
    count = f"{low}" if low == high else f"{low} to {high}"
    return f"{count} instance{'' if high == 1 else 's'}"


def footer(groups: list[tuple[str, list[dict]]]) -> str:
    studies = [s for _, group in groups for s in group]
    first = studies[0]
    seconds = max(s["rule_seconds"] for s in studies)
    share = max(s["rule_share"] for s in studies)
    return (
        f"{first['rows']:,} by {first['cols']:,} LASSO; medians over "
        f"{_count([s['instances'] for s in studies])} per inner solver.  "
        "A run: the method at the a priori values on the same instance.\n"
        f"The rule (step 4) takes at most {seconds:.2g} s, {100 * share:.1g}% "
        "of the selection, and is not drawn."
    )


def figure(groups: list[tuple[str, list[dict]]], stem: Path) -> list[Path]:
    studies = [s for _, group in groups for s in group]
    count = len(studies) + GROUP_GAP * (len(groups) - 1)
    bars_height = BAR_ROW * (count + (0.9 if len(groups) > 1 else 0.6)) + 0.42
    foot = 0.42
    height = CARDS_HEIGHT + 0.22 + bars_height + foot
    fig = style.plt.figure(figsize=(WIDTH, height))
    top = fig.add_axes([0.0, 1.0 - CARDS_HEIGHT / height, 1.0, CARDS_HEIGHT / height])
    _draw_cards(top, cards(studies))
    label_room, right_room = 1.72, 1.34
    bars = fig.add_axes(
        [
            label_room / WIDTH,
            (foot + 0.42) / height,
            (WIDTH - label_room - right_room) / WIDTH,
            (bars_height - 0.42) / height,
        ]
    )
    _draw_bars(bars, groups)
    fig.text(
        0.0,
        0.0,
        footer(groups),
        ha="left",
        va="bottom",
        fontsize=6.5,
        linespacing=1.35,
        color=style.INK,
    )
    return style.save(fig, stem)


def main(argv: list[str] | None = None) -> list[Path]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--label", nargs="+", default=None, help="one per directory (its name)"
    )
    parser.add_argument("--output", type=Path, default=None, help="path without suffix")
    args = parser.parse_args(argv)
    labels = args.label or [d.name for d in args.results_dir]
    if len(labels) != len(args.results_dir):
        parser.error("--label needs one value per --results-dir")
    groups = [
        (label, load(d)) for label, d in zip(labels, args.results_dir, strict=True)
    ]
    style.apply()
    stem = args.output or args.results_dir[0] / "selection_process"
    written = figure(groups, stem)
    for path in written:
        print(path)
    return written


if __name__ == "__main__":
    main()
