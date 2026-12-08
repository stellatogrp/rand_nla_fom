"""Gradient descent versus proximal point when the optimal stepsize is noisy.

    python -m numerical_experiments.noisy_stepsizes              # run and draw
    python -m numerical_experiments.noisy_stepsizes --plot-only  # redraw
    python -m numerical_experiments.noisy_stepsizes --random-data  # sigma sweep

Huber regression with a linear predictor, ``min_x f(x) = sum_i
huber_M((Ax - b)_i)``, on one instance drawn by ``make_huber`` (Gaussian
design, Gaussian noise, 10% gross outliers), smaller than the main study's
so that the trials take seconds.  With ``--random-data`` trial ``j`` draws
its own instance instead, from seed ``seed + j``, with its own ``L``,
``mu``, ``h``, and ``f*`` (results in ``noisy_stepsizes_random_data/``).
Both methods start at the origin
with the same nominal stepsize ``h``, by default the optimal constant
stepsize of gradient descent, ``h = 2 / (L + mu)``, with ``L = ||A||_2^2``
and ``mu`` the smallest eigenvalue of the Hessian ``A_S' A_S`` at the
minimizer (``S`` the residuals inside ``[-M, M]``): ``f`` is not strongly
convex, but it is around its minimizer.  The proximal point method has no
finite optimal stepsize (its rate improves monotonically in the stepsize),
so it gets the same ``h``, which makes the two methods the explicit and the
implicit Euler step of gradient flow with one stepsize.

At iteration ``k`` of trial ``j`` both methods use a noisy stepsize ``h_k``
built from ``xi_k`` iid standard normal, drawn from ``default_rng(j)`` and
shared by the two methods, under one of two noise models (``--models``):

    constant  h_k = h max(1 + sigma xi_k, 0)                std. dev. sigma h
    relative  h_k = max(h + sigma ||grad f(x_k)|| xi_k, 0)  sigma ||grad f(x_k)||

with ``x_k`` the current iterate of the method at hand, so relative noise
fades as the method converges.  A negative draw is clipped to zero (no
step), since the proximal step is undefined for a negative stepsize; the
clipping raises the mean stepsize (by 8% at constant ``sigma = 1``, 40% at
``sigma = 2``).  Each model sweeps its own ``sigma`` grid (``--noise``,
``--relative-noise``).

    gradient descent  x+ = x - h_k grad f(x)
    proximal point    x+ = argmin_y f(y) + ||y - x||^2 / (2 h_k)

The proximal step is solved to machine precision by semismooth Newton
(:func:`proximal_step`).  The minimizer is CVXPY's (Clarabel), polished by
proximal steps with a huge stepsize.  A run counts as diverged, and stops,
once ``f(x_k) - f*`` exceeds ``1e6 (f(x_0) - f*)``.  Tables in
``results/numerical_experiments/noisy_stepsizes/``: ``instance.csv`` (the
constants, one row per instance), ``trajectories.csv`` (relative gap per
model, noise level, trial, method, and iteration), ``runs.csv`` (one row per
run), and ``summary.csv`` (one row per model and noise level).  Figures:
``trials_<model>`` (every trial at up to four noise levels) and ``sweep``
(iterations to ``1e-8`` against ``sigma``).
"""

from __future__ import annotations

import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

# Workers are spawned and re-import this module, so the limits are in place
# before NumPy loads there as well.
for _variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_variable, "1")

import numpy as np  # noqa: E402

from . import style  # noqa: E402
from ._io import read_columns, write_rows  # noqa: E402
from .problems import HuberFit, make_huber  # noqa: E402
from .study import DEFAULT_RESULTS_DIR  # noqa: E402

STUDY = "noisy_stepsizes"
METHODS = {"gd": "Gradient descent", "ppm": "Proximal point"}
COLORS = {"gd": style.OKABE_ITO["blue"], "ppm": style.OKABE_ITO["vermillion"]}
MARKERS = {"gd": "o", "ppm": "s"}
MODELS = {
    "constant": r"Constant noise: $h_k = h\,\max(1 + \sigma\xi_k,\ 0)$",
    "relative": r"Relative noise: $h_k = \max(h + \sigma\|\nabla f(x_k)\|\,\xi_k,\ 0)$",
}
DIVERGED = 1e6  # relative gap at which a run is stopped as diverged
TOLERANCE = 1e-8  # relative gap behind the iteration counts
FLOOR = 1e-16  # gaps below rounding level are drawn here


def proximal_step(problem: HuberFit, v: np.ndarray, h: float) -> np.ndarray:
    """``argmin_y f(y) + ||y - v||^2 / (2h)`` by semismooth Newton.

    ``f`` is piecewise quadratic, so once the set of residuals inside
    ``(-M, M)`` stops changing, a full Newton step lands on the exact
    minimizer.  A step is accepted when it passes the Armijo test, or when it
    lowers the gradient norm without raising the objective by more than its
    rounding error: near the solution the decrease of the objective falls
    below that error and the Armijo test alone would stall.
    """
    A, b, M = problem.A, problem.b, problem.threshold

    def residual_and_gradient(y):
        r = A @ y - b
        return r, A.T @ np.clip(r, -M, M) + (y - v) / h

    def phi(y):
        return problem.objective(y) + float((y - v) @ (y - v)) / (2 * h)

    x = v.copy()
    r, grad = residual_and_gradient(x)
    floor = 1e-13 * (1.0 + np.linalg.norm(grad))
    for _ in range(100):
        inside = np.abs(r) < M
        hessian = A[inside].T @ A[inside] + np.eye(x.size) / h
        d = -np.linalg.solve(hessian, grad)
        value, slope, norm = phi(x), float(grad @ d), np.linalg.norm(grad)
        t = 1.0
        while True:
            y = x + t * d
            r_y, grad_y = residual_and_gradient(y)
            change = phi(y) - value
            armijo = change <= 1e-4 * t * slope
            flat = change <= 1e-12 * (1.0 + abs(value))
            if armijo or (flat and np.linalg.norm(grad_y) < norm) or t < 1e-10:
                break
            t /= 2
        x, r, grad = y, r_y, grad_y
        settled = t == 1.0 and np.array_equal(np.abs(r) < M, inside)
        if settled or np.linalg.norm(grad) <= floor:
            break
    return x


def setup(
    seed: int, n: int, m: int, threshold: float, step: float | None = None
) -> dict:
    """The instance constants: ``L``, ``mu``, the stepsizes, and ``f*``."""
    problem = make_huber(seed, n=n, m=m, threshold=threshold)
    L = float(np.linalg.norm(problem.A, 2) ** 2)
    truth = problem.ground_truth()
    x_star = truth.x
    for _ in range(10):
        x_star = proximal_step(problem, x_star, 1e8 / L)
    inside = np.abs(problem.A @ x_star - problem.b) < problem.threshold
    mu = float(np.linalg.eigvalsh(problem.A[inside].T @ problem.A[inside])[0])
    h = 2.0 / (L + mu) if step is None else step / L
    f_star = problem.objective(x_star)
    return dict(
        seed=seed,
        n=n,
        m=m,
        threshold=threshold,
        L=L,
        mu=mu,
        h=h,
        h_times_L=h * L,
        f_star=f_star,
        f0_gap=problem.objective(np.zeros(n)) - f_star,
        grad_norm_star=float(np.linalg.norm(problem.gradient(x_star))),
        cvxpy_gap=truth.value - f_star,
        cvxpy_status=truth.status,
    )


def stepsize(model: str, h: float, noise: float, xi: float, grad_norm: float):
    """The noisy stepsize of iteration ``k``; a negative draw is clipped to 0."""
    if model == "constant":
        return h * max(1.0 + noise * xi, 0.0)
    return max(h + noise * grad_norm * xi, 0.0)


def run_trial(task: tuple) -> tuple[str, float, int, int, dict]:
    """Both methods on one noise draw; the relative gap at every iteration."""
    instance, model, noise, trial, iterations = task
    problem = make_huber(
        instance["seed"], instance["n"], instance["m"], instance["threshold"]
    )
    xis = np.random.default_rng(trial).standard_normal(iterations)
    runs = {}
    for method in METHODS:
        x = np.zeros(problem.n)
        g = problem.gradient(x)
        gaps = [1.0]
        with np.errstate(over="ignore", invalid="ignore"):
            for xi in xis:
                h_k = stepsize(model, instance["h"], noise, xi, np.linalg.norm(g))
                if h_k > 0:
                    x = (
                        x - h_k * g
                        if method == "gd"
                        else proximal_step(problem, x, h_k)
                    )
                    g = problem.gradient(x)
                gap = (problem.objective(x) - instance["f_star"]) / instance["f0_gap"]
                if not gap <= DIVERGED:  # also catches NaN
                    break
                gaps.append(gap)
        runs[method] = np.array(gaps)
    return model, noise, trial, instance["seed"], runs


def first_below(gaps: np.ndarray, level: float) -> float:
    hits = np.flatnonzero(gaps <= level)
    return float(hits[0]) if hits.size else float("nan")


def summarize(runs: list[dict], trials: int) -> list[dict]:
    """Per model and noise level: iterations to ``TOLERANCE`` and who is faster."""
    summary = []
    for model, noise in dict.fromkeys((r["model"], r["noise"]) for r in runs):
        row = dict(model=model, noise=noise, trials=trials)
        counts = {}
        for method in METHODS:
            rows = [
                r
                for r in runs
                if (r["model"], r["noise"], r["method"]) == (model, noise, method)
            ]
            reached = np.array([r["iterations_to_tolerance"] for r in rows])
            counts[method] = np.where(np.isnan(reached), np.inf, reached)
            row[f"{method}_diverged"] = sum(r["diverged"] for r in rows)
            row[f"{method}_reached"] = int(np.isfinite(reached).sum())
            for q in (10, 50, 90):
                row[f"{method}_iterations_p{q}"] = float(
                    np.percentile(counts[method], q, method="inverted_cdf")
                )
        row["ppm_faster"] = int((counts["ppm"] < counts["gd"]).sum())
        row["gd_faster"] = int((counts["gd"] < counts["ppm"]).sum())
        summary.append(row)
    return summary


def run(args, directory: Path) -> None:
    seeds = [args.seed + j for j in range(args.trials if args.random_data else 1)]
    grids = {"constant": args.noise, "relative": args.relative_noise}
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        instances = list(
            pool.map(
                setup,
                seeds,
                [args.n] * len(seeds),
                [args.m] * len(seeds),
                [args.threshold] * len(seeds),
                [args.step] * len(seeds),
            )
        )
        write_rows(directory / "instance.csv", instances)
        for key in ("L", "mu", "h_times_L", "grad_norm_star"):
            values = [instance[key] for instance in instances]
            print(
                f"{key} over {len(values)} instance(s): min {min(values):.4g}, "
                f"median {np.median(values):.4g}, max {max(values):.4g}"
            )
        tasks = [
            (instances[trial if args.random_data else 0], model, noise, trial, k)
            for model in args.models
            for noise in grids[model]
            for trial in range(args.trials)
            for k in [args.iterations]
        ]
        results = pool.map(run_trial, tasks, chunksize=4)
        # Streamed: a full sweep has about a million (model, noise, trial,
        # method, iteration) rows.  Gaps keep seven significant digits.
        runs = []
        with (directory / "trajectories.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["model", "noise", "trial", "method", "iteration", "gap"])
            for model, noise, trial, seed, by_method in results:
                for method, gaps in by_method.items():
                    writer.writerows(
                        (model, noise, trial, method, k, f"{g:.6e}")
                        for k, g in enumerate(gaps)
                    )
                    runs.append(
                        dict(
                            model=model,
                            noise=noise,
                            trial=trial,
                            seed=seed,
                            method=method,
                            diverged=len(gaps) <= args.iterations,
                            iterations_to_tolerance=first_below(gaps, TOLERANCE),
                            final_gap=gaps[-1],
                        )
                    )
    write_rows(directory / "runs.csv", runs)
    summary = summarize(runs, args.trials)
    write_rows(directory / "summary.csv", summary)
    print(f"Iterations to a relative gap of {TOLERANCE:g} (p10 / median / p90):")
    for row in summary:
        parts = [
            f"{m}: {row[f'{m}_iterations_p10']:g} / {row[f'{m}_iterations_p50']:g} / "
            f"{row[f'{m}_iterations_p90']:g}, {row[f'{m}_reached']} reached"
            for m in METHODS
        ]
        print(
            f"  {row['model']:8s} sigma = {row['noise']:<5g} "
            + "; ".join(parts)
            + f"; ppm faster in {row['ppm_faster']}, gd in {row['gd_faster']}"
        )


def draw_trials(table, model: str, instances: int, directory: Path) -> list[Path]:
    """Up to four noise levels of one model: every trial thin, the median thick."""
    import matplotlib.pyplot as plt

    noises = sorted(set(table["noise"]))
    if len(noises) > 4:
        picks = np.round(np.linspace(0, len(noises) - 1, 4)).astype(int)
        noises = [noises[i] for i in picks]
    iterations = int(table["iteration"].max())
    ks = np.arange(iterations + 1)
    top = 3.0 * max(1.0, float(np.nanmax(table["gap"])))
    columns = min(len(noises), 2)
    rows = -(-len(noises) // columns)
    height = 0.9 + 2.0 * rows if columns > 1 else 3.4
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(style.TEXT_WIDTH if columns > 1 else 4.4, height),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for ax in axes.flat[len(noises) :]:
        ax.set_visible(False)
    for ax, noise in zip(axes.flat, noises, strict=False):
        counts = []
        for method, label in METHODS.items():
            keep = (table["noise"] == noise) & (table["method"] == method)
            trials = table["trial"][keep].astype(int)
            # Missing entries (after divergence) stay +inf, so a median past
            # the point where half the runs diverged is +inf, not optimistic.
            grid = np.full((trials.max() + 1, iterations + 1), np.inf)
            grid[trials, table["iteration"][keep].astype(int)] = np.maximum(
                table["gap"][keep], FLOOR
            )
            ax.plot(ks, grid.T, color=COLORS[method], lw=0.4, alpha=0.15)
            ax.plot(
                ks,
                np.median(grid, axis=0),
                color=COLORS[method],
                lw=1.8,
                marker=MARKERS[method],
                markersize=4,
                markevery=max(iterations // 6, 1),
                label=f"{label} ({method.upper()}), median",
            )
            reached = int((grid <= TOLERANCE).any(axis=1).sum())
            diverged = int(np.isinf(grid[:, -1]).sum())
            counts.append(
                f"{method.upper()} {reached}/{grid.shape[0]}"
                + (f" ({diverged} diverged)" if diverged else "")
            )
        exponent = round(np.log10(TOLERANCE))
        ax.set_title(
            rf"$\sigma = {noise:g}$: reached $10^{{{exponent}}}$ in "
            + ", ".join(counts)
        )
        ax.set_yscale("log")
        ax.set_ylim(FLOOR / 3, top)
        ax.set_xlim(0, iterations)
    for ax in axes[-1]:
        ax.set_xlabel("Iteration $k$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$(f(x_k) - f^\star)\,/\,(f(x_0) - f^\star)$")
    handles, labels = axes[0][0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=style.INK_SECONDARY, lw=0.6))
    labels.append("Individual trials (thin)")
    data = f"{instances} random instances" if instances > 1 else "one instance"
    if columns == 1:
        # The lower left of a convergence plot is empty: the legend goes there.
        axes[0][0].legend(handles, labels, loc="lower left")
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / height))
    else:
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.42 / height))
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=3,
            bbox_to_anchor=(0.5, 1 - 0.17 / height),
        )
    # After the layout pass, which would otherwise reserve room for it twice.
    fig.suptitle(f"{MODELS[model]} ({data})", y=1.0, va="top", fontsize=8.5)
    return style.save(fig, directory / f"trials_{model}")


def draw_sweep(runs: dict, iterations: int, directory: Path) -> list[Path]:
    """Iterations to ``TOLERANCE`` (median and 10-90% band) and share reached."""
    import matplotlib.pyplot as plt

    models = [m for m in MODELS if m in set(runs["model"])]
    fig, axes = plt.subplots(
        2,
        len(models),
        figsize=(style.TEXT_WIDTH, 4.2),
        sharey="row",
        squeeze=False,
        gridspec_kw=dict(height_ratios=(1.6, 1.0)),
    )
    exponent = round(np.log10(TOLERANCE))
    for column, model in enumerate(models):
        top, bottom = axes[0][column], axes[1][column]
        for method, label in METHODS.items():
            keep = (runs["model"] == model) & (runs["method"] == method)
            noises = np.array(sorted(set(runs["noise"][keep])))
            quantiles, shares = [], []
            for noise in noises:
                counts = runs["iterations_to_tolerance"][
                    keep & (runs["noise"] == noise)
                ]
                counts = np.where(np.isnan(counts), np.inf, counts)
                quantiles.append(
                    np.percentile(counts, (10, 50, 90), method="inverted_cdf")
                )
                shares.append(100.0 * np.isfinite(counts).mean())
            low, median, high = np.array(quantiles).T
            # A quantile that never reached the tolerance is drawn at the budget
            # (band) or left out (median); the lower panel shows how many did.
            top.fill_between(
                noises,
                np.minimum(low, iterations),
                np.minimum(high, iterations),
                color=COLORS[method],
                alpha=style.BAND_ALPHA,
                lw=0,
            )
            top.plot(
                noises,
                np.where(np.isfinite(median), median, np.nan),
                color=COLORS[method],
                marker=MARKERS[method],
                markersize=4,
                label=f"{label} ({method.upper()}), median and 10–90%",
            )
            bottom.plot(
                noises,
                shares,
                color=COLORS[method],
                marker=MARKERS[method],
                markersize=4,
            )
        top.axhline(iterations, color=style.INK_SECONDARY, lw=0.8, ls=":")
        top.text(
            noises[0],
            iterations,
            " Iteration budget",
            va="bottom",
            ha="left",
            fontsize=6.5,
            color=style.INK,
        )
        top.set_ylim(0, iterations * 1.1)
        top.set_title(MODELS[model])
        bottom.set_ylim(-5, 105)
        bottom.set_xlabel(r"Noise level $\sigma$")
        top.set_xlim(noises[0], noises[-1])
        bottom.set_xlim(noises[0], noises[-1])
    axes[0][0].set_ylabel(rf"Iterations to reach $10^{{{exponent}}}$")
    axes[1][0].set_ylabel(rf"Trials reaching $10^{{{exponent}}}$ (%)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    return style.save(fig, directory / "sweep")


def draw(directory: Path) -> list[Path]:
    style.apply()
    table = read_columns(directory / "trajectories.csv")
    runs = read_columns(directory / "runs.csv")
    instances = len(read_columns(directory / "instance.csv")["seed"])
    for columns in (table, runs):  # tables written before the relative model
        columns.setdefault("model", np.full(len(columns["noise"]), "constant"))
    paths = []
    for model in MODELS:
        keep = table["model"] == model
        if keep.any():
            part = {key: column[keep] for key, column in table.items()}
            paths += draw_trials(part, model, instances, directory)
    if any(len(set(runs["noise"][runs["model"] == m])) > 1 for m in MODELS):
        paths += draw_sweep(runs, int(table["iteration"].max()), directory)
    return paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--trials", type=int, default=100, help="noise draws per level")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODELS),
        default=list(MODELS),
        help="noise models: constant (standard deviation sigma h) or relative "
        "(standard deviation sigma ||grad f(x_k)||)",
    )
    parser.add_argument(
        "--noise",
        type=float,
        nargs="+",
        default=[round(0.25 * i, 2) for i in range(11)],
        help="sigma grid of the constant model",
    )
    parser.add_argument(
        "--relative-noise",
        type=float,
        nargs="+",
        default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.6],
        help="sigma grid of the relative model",
    )
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument(
        "--step",
        type=float,
        default=None,
        help="nominal stepsize in units of 1/L (default: 2/(L + mu))",
    )
    parser.add_argument(
        "--random-data",
        action="store_true",
        help="draw a new instance for every trial (seed + trial)",
    )
    parser.add_argument("--seed", type=int, default=0, help="(first) instance seed")
    parser.add_argument("--n", type=int, default=100, help="features")
    parser.add_argument("--m", type=int, default=300, help="observations")
    parser.add_argument("--threshold", type=float, default=0.5, help="Huber M")
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 12))
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument(
        "--name",
        default=None,
        help=f"subdirectory of the results (default: {STUDY}, or "
        f"{STUDY}_random_data with --random-data)",
    )
    parser.add_argument(
        "--plot-only", action="store_true", help="only redraw from the tables"
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    name = args.name or (f"{STUDY}_random_data" if args.random_data else STUDY)
    directory = args.results_dir / name
    if not args.plot_only:
        run(args, directory)
    for path in draw(directory):
        print(path)


if __name__ == "__main__":
    main()
