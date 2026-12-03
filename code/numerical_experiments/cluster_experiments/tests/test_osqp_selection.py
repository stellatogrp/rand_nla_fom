"""Parameter selection for inexact OSQP: the strategies, the runner, the tables."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace

import pytest

from inexact_osqp import heuristics, solvers
from inexact_osqp import run as base
from inexact_osqp.qp import LassoQP
from osqp_selection import run as runner
from osqp_selection import strategies, summarize
from osqp_selection.strategies import Costs, Parameters
from studies.problems import Instance

ROOT = runner.ROOT
START = Parameters(1.0, 1.0, 0.1, 1, 1.6)
COSTS = Costs(0.016, 0.019)  # seconds, as timed on the full design
EPS = 1e-8


@pytest.fixture(scope="module")
def small():
    spec = json.loads((ROOT / "datasets" / "random.json").read_text())["random_normal"]
    instance = Instance(
        "lasso",
        0,
        dict(
            dataset="random_normal",
            orientation="native",
            matrix_source=dict(spec, rows=300, cols=150),
            lambda_ratio=0.01,
            data_dir="data",
        ),
    )
    p = instance.problem
    truth = instance.ground_truth({}, instance.smoothness())
    d = p.A.shape[1]
    qp = LassoQP(p.A, p.target, p.regularization)
    x_star, y_star = qp.solution(truth.x[:d] - truth.x[d:])
    return qp, heuristics.Distance.from_pair(qp, x_star, y_star, "oracle")


def _cost(qp, solver, p, distance):
    return strategies.predicted(qp, solver, p, EPS, distance, COSTS)["cost"]


# -- the strategies ----------------------------------------------------------------


@pytest.mark.parametrize("solver", solvers.WITH_CONSTANTS)
def test_predicted_is_the_paper_bound(small, solver):
    qp, distance = small
    p = Parameters(0.7, 1.3, 0.05, 4, 1.6)
    bound = strategies.predicted(qp, solver, p, EPS, distance, COSTS)
    work = heuristics.work(
        qp, solver, p.rho, p.tau, p.sigma, p.theta, p.stride, EPS, distance
    )
    assert bound["work"] == pytest.approx(work, rel=1e-12)
    alpha, c0 = solvers.constants(qp, solver, p.rho, p.tau)
    # Lemma lem:check-frequency-s-star: c_in w + c_test (1 + w / s) per outer
    # iteration, w = N + 1 / log(1 / alpha).
    inner = heuristics.per_outer(p.sigma, p.theta, p.stride, alpha, c0)
    w = inner + 1.0 / math.log(1.0 / alpha)
    per_outer = COSTS.c_in * w + COSTS.c_test * (1.0 + w / p.stride)
    assert bound["cost"] == pytest.approx(bound["outer"] * per_outer, rel=1e-12)
    assert math.isnan(strategies.predicted(qp, solver, p, EPS, distance)["cost"])


@pytest.mark.parametrize(
    "p",
    [
        Parameters(1.0, 1.0, 0.3, 1, 1.6),  # sigma above (2 - theta) / theta
        Parameters(1.0, 1.0, 1.0, 1, 1.0),
        Parameters(1.0, 1.0, 0.1, 1, 0.0),
        Parameters(1.0, 1.0, 0.1, 1, 2.0),
    ],
)
def test_inadmissible_parameters_have_no_bound(small, p):
    qp, distance = small
    bound = strategies.predicted(qp, "gmres_schur", p, EPS, distance, COSTS)
    assert bound == dict(outer=math.inf, work=math.inf, cost=math.inf)


@pytest.mark.parametrize("solver", solvers.WITH_CONSTANTS)
def test_separate_applies_each_rule_once(small, solver):
    qp, distance = small
    chosen = strategies.separate(qp, solver, START, EPS, distance, COSTS)
    choice, *_ = heuristics.search(
        qp, solver, START.sigma, START.theta, START.stride, EPS, distance
    )
    alpha, c0 = solvers.constants(qp, solver, choice.rho, choice.tau)
    sigma = heuristics.sigma_star(alpha, c0, START.theta, START.stride)
    stride = heuristics.stride_best(
        COSTS.c_in, COSTS.c_test, sigma, START.theta, alpha, c0
    )
    assert chosen == Parameters(choice.rho, choice.tau, sigma, stride, START.theta)
    # The rules alone change their own parameter only.
    assert strategies.sigma_only(qp, solver, START) == Parameters(
        1.0,
        1.0,
        heuristics.sigma_star(*solvers.constants(qp, solver, 1.0, 1.0), 1.6, 1),
        1,
        1.6,
    )
    alone = strategies.stride_only(qp, solver, START, COSTS)
    assert (alone.rho, alone.tau, alone.sigma, alone.theta) == (1.0, 1.0, 0.1, 1.6)


@pytest.mark.parametrize("solver", solvers.WITH_CONSTANTS)
def test_alternating_is_the_rule_of_the_earlier_campaign(small, solver):
    qp, distance = small
    chosen, rounds = strategies.alternating(qp, solver, START, EPS, distance, COSTS)
    arguments = argparse.Namespace(grid_sigma=START.sigma, theta=START.theta, eps=EPS)
    rho, tau, sigma, stride, count = base.joint(
        qp, solver, arguments, distance, COSTS.c_in, COSTS.c_test
    )
    assert chosen == Parameters(rho, tau, sigma, stride, START.theta)
    assert rounds == count


@pytest.mark.parametrize("solver", solvers.WITH_CONSTANTS)
def test_joint_minimizes_the_cost_bound(small, solver):
    """No other strategy has a lower predicted cost, and no nearby point does."""
    qp, distance = small
    common = (qp, solver, START, EPS, distance)
    joint = strategies.joint(*common, COSTS)
    best = _cost(qp, solver, joint, distance)
    others = dict(
        apriori=START,
        rho_tau=strategies.rho_tau(*common)[0],
        sigma_only=strategies.sigma_only(qp, solver, START),
        stride_only=strategies.stride_only(qp, solver, START, COSTS),
        separate=strategies.separate(*common, COSTS),
        alternating=strategies.alternating(*common, COSTS)[0],
    )
    for name, other in others.items():
        assert best <= _cost(qp, solver, other, distance) * (1 + 1e-9), name
    assert joint.theta == START.theta
    assert 0.0 < joint.sigma < heuristics.sigma_limit(joint.theta)
    for factor in (0.9, 1.1):
        for field in ("rho", "tau", "sigma"):
            moved = replace(joint, **{field: getattr(joint, field) * factor})
            if moved.sigma >= heuristics.sigma_limit(moved.theta):
                continue
            assert best <= _cost(qp, solver, moved, distance) * (1 + 1e-9)
    # The stride is the integer minimizer at the chosen point.
    for stride in (joint.stride - 1, joint.stride + 1):
        if stride >= 1:
            moved = replace(joint, stride=stride)
            assert best <= _cost(qp, solver, moved, distance)


@pytest.mark.parametrize("solver", solvers.WITH_CONSTANTS)
def test_a_free_theta_stays_admissible_and_is_no_worse(small, solver):
    qp, distance = small
    fixed = strategies.joint(qp, solver, START, EPS, distance, COSTS)
    free = strategies.joint(qp, solver, START, EPS, distance, COSTS, free_theta=True)
    assert 0.0 < free.theta < 2.0
    assert 0.0 < free.sigma < heuristics.sigma_limit(free.theta)
    assert _cost(qp, solver, free, distance) <= _cost(qp, solver, fixed, distance) * (
        1 + 1e-9
    )


# -- the runner --------------------------------------------------------------------


def _arguments(tmp_path, *extra):
    return [
        "--allow-local",
        "--rows",
        "300",
        "--cols",
        "150",
        "--seeds",
        "0",
        "--grid-rhos",
        "0.1",
        "1",
        "--grid-taus",
        "1",
        "10",
        "--calibration-repetitions",
        "3",
        "--repeats",
        "2",
        "--results-dir",
        str(tmp_path),
        "--name",
        "tiny",
        *extra,
    ]


def _parameters(args) -> dict:
    """A parameters row with recognizable selection times."""
    p = dict(smoothness_seconds=1.0, pilot_seconds=10.0, calibration_seconds=100.0)
    for i, label in enumerate(runner.SELECTED):
        p.update(
            {
                f"{label}_rho": 2.0,
                f"{label}_tau": 3.0,
                f"{label}_sigma": 0.05,
                f"{label}_stride": 4,
                f"{label}_theta": 1.6,
                f"{label}_seconds": 0.001 * (i + 1),
            }
        )
    return p


def test_heuristic_seconds_charge_what_each_rule_used(tmp_path):
    args = runner.build_parser().parse_args(_arguments(tmp_path))
    p = _parameters(args)
    configs = {c["label"]: c for c in runner.configurations(args, p)}

    def own(label):
        return p[f"{label}_seconds"]

    charge = {label: c["heuristic_seconds"] for label, c in configs.items()}
    # A priori values, OSQP's defaults, and the grid cost nothing.
    for label in ("exact", "apriori", "exact_osqp", "apriori_osqp"):
        assert charge[label] == 0.0
    assert all(
        c["heuristic_seconds"] == 0.0 for c in configs.values() if c["group"] == "grid"
    )
    # ||D|| for the constants; the calibration for a stride; the pilot run
    # for a pilot distance; and the rule's own computation.
    assert charge["sigma_only"] == pytest.approx(1.0 + own("sigma_only"))
    assert charge["stride_only"] == pytest.approx(101.0 + own("stride_only"))
    assert charge["rho_tau_oracle"] == pytest.approx(1.0 + own("rho_tau_oracle"))
    assert charge["rho_tau_pilot"] == pytest.approx(11.0 + own("rho_tau_pilot"))
    for strategy in ("separate", "alternating", "joint", "joint_theta"):
        label = f"{strategy}_oracle"
        assert charge[label] == pytest.approx(101.0 + own(label))
        label = f"{strategy}_pilot"
        assert charge[label] == pytest.approx(111.0 + own(label))
    # The stored choice is what runs.
    joint = configs["joint_pilot"]
    assert (joint["rho"], joint["tau"], joint["sigma"], joint["stride"]) == (
        2.0,
        3.0,
        0.05,
        4,
    )
    assert (
        configs["apriori_osqp"]["rho"] == 0.1 and configs["apriori_osqp"]["tau"] == 1e-6
    )
    assert configs["exact"]["exact"] and configs["exact"]["sigma"] == 0.0
    # The strategies come first, the grid last and is never replayed.
    groups = [c["group"] for c in runner.configurations(args, p)]
    first_grid = groups.index("grid")
    assert set(groups[first_grid:]) == {"grid"}
    assert not any(c["replay"] for c in configs.values() if c["group"] == "grid")
    assert not configs["apriori_osqp"]["replay"] and configs["joint_pilot"]["replay"]


def test_only_fast_converged_runs_are_timed_again(tmp_path):
    args = runner.build_parser().parse_args(
        _arguments(tmp_path, "--repeats", "3", "--repeat-below", "120")
    )
    configs = runner.configurations(args, _parameters(args))
    strategies_ = [c["label"] for c in configs if c["group"] != "grid"]
    grid = [c["label"] for c in configs if c["group"] == "grid"]
    first = {
        label: dict(converged="True", seconds="5.0") for label in strategies_ + grid
    }
    first["exact"] = dict(converged="True", seconds="120.0")  # too slow
    first["apriori_osqp"] = dict(converged="False", seconds="600.0")  # censored
    order = runner._keys(runner.schedule(args, configs, first))
    again = [label for label in strategies_ if label not in ("exact", "apriori_osqp")]
    expected = [(label, 0) for label in strategies_]
    expected += [(label, repeat) for repeat in (1, 2) for label in again]
    expected += [(label, 0) for label in grid]
    assert order == expected
    # Before a first timing exists, its repeats stay scheduled.
    assert ("joint_pilot", 2) in runner._keys(runner.schedule(args, configs, {}))


def test_study_runs_resumes_and_summarizes(tmp_path):
    arguments = _arguments(tmp_path)
    directory = runner.main(arguments)
    rows = runner.read_tables(directory, "runs")
    labels = {r["label"] for r in rows}
    assert set(runner.SELECTED) <= labels
    assert {"exact", "apriori", "exact_osqp", "apriori_osqp"} <= labels
    assert {"grid_rho0.1_tau1", "grid_rho1_tau1", "grid_rho1_tau10"} <= labels
    assert all(r["converged"] == "True" for r in rows)
    assert set(rows[0]) == set(runner.RUN_FIELDS)
    # Every run but the grid's is timed twice, with the same counts.
    for label in labels:
        repeats = sorted(r["repeat"] for r in rows if r["label"] == label)
        assert repeats == (["0"] if label.startswith("grid") else ["0", "1"])
    assert all(r["repeat_identical"] == "True" for r in rows if r["repeat"] == "1")
    assert all(r["repeat_identical"] == "" for r in rows if r["repeat"] == "0")
    # The replay runs with the first timing of the strategies only.
    for r in rows:
        replayed = (
            r["repeat"] == "0"
            and r["group"] != "grid"
            and not r["label"].endswith("_osqp")
        )
        assert r["replay_identical"] == ("True" if replayed else "")
    # Each run is made with the stored choice of its rule, theta included,
    # and is charged what that rule used.
    (parameters,) = runner.read_tables(directory, "parameters")
    assert set(parameters) == set(runner.PARAMETER_FIELDS)
    for label in runner.SELECTED:
        for r in (r for r in rows if r["label"] == label):
            for field in ("rho", "tau", "sigma", "stride", "theta"):
                assert float(r[field]) == float(parameters[f"{label}_{field}"])
            used = float(parameters["smoothness_seconds"])
            used += float(parameters[f"{label}_seconds"])
            if label.endswith("_pilot"):
                used += float(parameters["pilot_seconds"])
            if label not in ("sigma_only", "rho_tau_oracle", "rho_tau_pilot"):
                used += float(parameters["calibration_seconds"])
            assert float(r["heuristic_seconds"]) == pytest.approx(used)
            assert float(r["total_seconds"]) == pytest.approx(
                float(r["seconds"]) + used
            )
    for r in rows:
        if r["label"] == "apriori" or r["label"] == "grid_rho1_tau1":
            assert [float(r[k]) for k in ("rho", "tau", "sigma", "stride")] == [
                1.0,
                1.0,
                0.1,
                1.0,
            ]
            assert float(r["heuristic_seconds"]) == 0.0
    assert float(parameters["joint_theta_pilot_theta"]) != 1.6
    count = len(rows)
    runner.main(arguments)
    assert len(runner.read_tables(directory, "runs")) == count

    summarize.main(["--results-dir", str(tmp_path)])
    for name, fields in summarize.FIELDS.items():
        table = base._read(tmp_path / f"{name}.csv")
        assert table and set(table[0]) == set(fields)
    summary = base._read(tmp_path / "summary.csv")
    for row in summary:
        for check in ("decrease", "outer", "work"):
            assert row[f"{check}_failed"] == "0"
        assert row["theory_unavailable"] == "0" and row["repeats_differ"] == "0"
        assert row["certificate_ok"] == row["instances"] == "1"
        replayed = row["group"] != "grid" and not row["label"].endswith("_osqp")
        assert row["decrease_passed"] == ("1" if replayed else "0")
    effects = {
        (r["label"], r["baseline"], r["quantity"]): r
        for r in base._read(tmp_path / "effects.csv")
    }
    # The a priori run and its twin on the grid are one deterministic run.
    twin = effects[("grid_apriori", "apriori", "inner_steps")]
    assert float(twin["median_ratio"]) == 1.0 and twin["both"] == "1"
    assert ("joint_pilot", "separate_pilot", "total_seconds") in effects
    assert ("rho_tau_pilot", "apriori_osqp", "seconds") in effects

    from plots import osqp_selection as figures

    written = {path.name for path in figures.main(["--results-dir", str(tmp_path)])}
    assert {
        "rho_tau.png",
        "strategies.png",
        "convergence.png",
        "overview.png",
    } <= written


def test_an_interrupted_seed_resumes_where_it_stopped(tmp_path):
    arguments = _arguments(tmp_path, "--groups", "apriori", "joint", "grid")
    directory = runner.main(arguments)
    runs_path = directory / "seed0" / "runs.csv"
    before = runner.read_tables(directory, "runs")
    histories = runner.read_tables(directory, "histories")
    lines = runs_path.read_text().splitlines(keepends=True)
    # Lose the last two runs, and cut the one before short.
    runs_path.write_text("".join(lines[:-3]) + lines[-3][: len(lines[-3]) // 2])
    runner.main(arguments)
    after = runner.read_tables(directory, "runs")
    assert [(r["label"], r["repeat"]) for r in after] == [
        (r["label"], r["repeat"]) for r in before
    ]
    for old, new in zip(before, after, strict=True):
        assert all(old[k] == new[k] for k in runner.COUNTS)
    # One trajectory per first timing, never two.
    again = runner.read_tables(directory, "histories")
    assert [(r["label"], r["k"]) for r in again] == [
        (r["label"], r["k"]) for r in histories
    ]


def test_settings_change_is_refused(tmp_path):
    arguments = _arguments(tmp_path, "--groups", "apriori")
    runner.main(arguments)
    with pytest.raises(SystemExit, match="other settings"):
        runner.main([*arguments, "--apriori-sigma", "0.05"])


def test_an_instance_is_never_timed_in_two_environments(tmp_path, monkeypatch):
    arguments = _arguments(tmp_path, "--groups", "apriori")
    directory = runner.main(arguments)
    runs_path = directory / "seed0" / "runs.csv"
    lines = runs_path.read_text().splitlines(keepends=True)
    runs_path.write_text("".join(lines[:-1]))  # one timing still to make
    monkeypatch.setattr(base, "timing_environment", lambda: "node-b|cpu-b")
    with pytest.raises(SystemExit, match="another environment"):
        runner.main(arguments)
    runner.main([*arguments, "--force"])
    rows = runner.read_tables(directory, "runs")
    assert {r["timing_environment"] for r in rows} == {"node-b|cpu-b"}


@pytest.mark.parametrize(
    "extra",
    [
        ["--apriori-sigma", "0.3"],  # not below (2 - theta) / theta at 1.6
        ["--repeats", "0"],
        ["--osqp-tau", "0"],
        ["--grid-rhos", "-1"],
    ],
)
def test_inadmissible_settings_are_refused(tmp_path, extra):
    with pytest.raises(SystemExit):
        runner.main(_arguments(tmp_path, *extra))


def test_computing_outside_slurm_needs_the_flag(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    arguments = [a for a in _arguments(tmp_path) if a != "--allow-local"]
    with pytest.raises(SystemExit, match="Slurm allocation"):
        runner.main(arguments)


# -- the tables --------------------------------------------------------------------


def _run(label, group, converged, inner, seconds, selection=0.0, **extra):
    row = dict(
        study="s",
        seed=0,
        label=label,
        group=group,
        converged=converged,
        outer_iterations=10.0,
        inner_steps=float(inner),
        products=float(4 * inner),
        seconds=seconds,
        total_seconds=seconds + selection,
        rho=1.0,
        tau=1.0,
        theta=1.6,
        mixed_environment=False,
    )
    row.update(extra)
    return row


def _ratio(entries, label, baseline, quantity="inner_steps"):
    (entry,) = [
        e
        for e in entries
        if (e["label"], e["baseline"], e["quantity"]) == (label, baseline, quantity)
    ]
    return entry


def test_ratios_pair_runs_and_mark_censored_ones_as_bounds():
    runs = [
        _run("apriori", "apriori", True, 100, 10.0),
        _run("apriori_osqp", "apriori", False, 5000, 600.0),
        _run("rho_tau_pilot", "single", True, 80, 8.0, selection=1.0),
        _run("joint_pilot", "joint", False, 900, 600.0, selection=3.0),
        _run("grid_a", "grid", True, 100, 10.5),
        _run("grid_b", "grid", True, 60, 7.0, rho=10.0),
        _run("grid_c", "grid", False, 4000, 600.0, rho=0.1),
    ]
    entries = summarize.ratios(runs)
    paired = _ratio(entries, "rho_tau_pilot", "apriori")
    assert paired["outcome"] == "both" and paired["ratio"] == 0.8
    # The selection time is the label's and the baseline's own.
    total = _ratio(entries, "rho_tau_pilot", "apriori", "total_seconds")
    assert total["ratio"] == pytest.approx(9.0 / 10.0)
    # A censored baseline: the ratio is an upper bound; a censored label: a
    # lower bound; neither is a paired ratio of effects.csv.
    upper = _ratio(entries, "rho_tau_pilot", "apriori_osqp")
    assert upper["outcome"] == "label_only" and upper["ratio"] == 80 / 5000
    lower = _ratio(entries, "joint_pilot", "apriori")
    assert lower["outcome"] == "baseline_only" and lower["ratio"] == 9.0
    assert _ratio(entries, "joint_pilot", "apriori_osqp")["outcome"] == "neither"
    assert math.isnan(_ratio(entries, "joint_pilot", "apriori_osqp")["ratio"])
    assert _ratio(entries, "sigma_only", "apriori")["outcome"] == "missing"
    # The grid baselines: best converged, the median with the censored last,
    # and the twin of the a priori pair.
    best = _ratio(entries, "rho_tau_pilot", "grid_best")
    assert best["baseline_label"] == "grid_b" and best["ratio"] == 80 / 60
    assert best["rank"] == 2 and best["candidates"] == 2
    assert _ratio(entries, "grid_median", "apriori")["baseline_label"] == "apriori"
    assert _ratio(entries, "rho_tau_pilot", "grid_median")["baseline_label"] == "grid_a"
    twin = _ratio(entries, "grid_apriori", "apriori", "seconds")
    assert twin["ratio"] == pytest.approx(1.05)
    effects = {
        (e["label"], e["baseline"], e["quantity"]): e
        for e in summarize.effects(entries)
    }
    effect = effects[("rho_tau_pilot", "apriori_osqp", "inner_steps")]
    assert effect["both"] == 0 and effect["label_only"] == 1
    assert math.isnan(effect["median_ratio"])
    assert effect["label_only_bound"] == 80 / 5000
    assert ("sigma_only", "apriori", "inner_steps") not in effects


def test_no_time_ratio_across_timing_environments():
    runs = [
        _run("apriori", "apriori", True, 100, 10.0, mixed_environment=True),
        _run("joint_pilot", "joint", True, 50, 4.0, mixed_environment=True),
    ]
    entries = summarize.ratios(runs)
    assert _ratio(entries, "joint_pilot", "apriori")["ratio"] == 0.5
    timed = _ratio(entries, "joint_pilot", "apriori", "seconds")
    assert timed["outcome"] == "mixed_environment" and math.isnan(timed["ratio"])


def test_repeats_collapse_to_the_median_time():
    def timing(repeat, seconds, identical=""):
        return dict(
            study="s",
            seed="0",
            label="joint_pilot",
            group="joint",
            repeat=str(repeat),
            converged="True",
            seconds=str(seconds),
            heuristic_seconds="2.0",
            repeat_identical=identical,
            timing_environment="A",
            eps="1e-8",
            dual_residual="1e-9",
            primal_residual="1e-9",
            replay_identical="",
            inner_steps="50",
        )

    rows = [timing(1, 9.0, "True"), timing(0, 5.0), timing(2, 6.0, "True")]
    (run,) = summarize.instances(rows)
    assert run["seconds"] == 6.0 and run["total_seconds"] == 8.0
    assert (run["seconds_min"], run["seconds_max"], run["timings"]) == (5.0, 9.0, 3)
    assert run["repeats_identical"] and run["certificate_ok"]
    assert run["inner_steps"] == "50" and not run["mixed_environment"]
    rows[2]["repeat_identical"] = "False"
    assert not summarize.instances(rows)[0]["repeats_identical"]


# -- the campaign ------------------------------------------------------------------


def test_campaign_task_list():
    """Every line parses; the seeds of a study share its settings; one seed each."""
    lines = (ROOT / "studies_v4" / "studies.txt").read_text().splitlines()
    settings, seeds = {}, {}
    for line in lines:
        args = runner.build_parser().parse_args(line.split())
        assert args.name and len(args.seeds) == 1
        assert (ROOT / args.dataset_spec).exists()
        values = {k: str(v) for k, v in vars(args).items() if k != "seeds"}
        assert settings.setdefault(args.name, values) == values
        seeds.setdefault(args.name, []).append(args.seeds[0])
    assert all(sorted(s) == list(range(10)) for s in seeds.values())
    assert len(lines) == 10 * len(settings)
    assert {s["solver"] for s in settings.values()} == set(solvers.WITH_CONSTANTS)
    # The data source of the earlier studies, unchanged.
    assert json.loads((ROOT / "studies_v4" / "random.json").read_text()) == (
        json.loads((ROOT / "studies_v2" / "random.json").read_text())
    )
