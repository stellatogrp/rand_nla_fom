"""The ablation of the selection phase: its steps, the start point, the tables."""

from __future__ import annotations

import csv
import json
import statistics
from dataclasses import replace

import numpy as np
import pytest

from inexact_osqp import drs, heuristics
from inexact_osqp import run as base
from inexact_osqp.qp import LassoQP
from osqp_ablation import run as runner
from osqp_ablation import summarize
from osqp_selection import run as selection
from studies.problems import Instance

ROOT = runner.ROOT
SOLVER = "gmres_schur"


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
    args = selection.method_args(runner.build_parser().parse_args(["--solver", SOLVER]))
    return instance, LassoQP(p.A, p.target, p.regularization), args


# -- the steps ---------------------------------------------------------------------


def test_the_baseline_norm_is_the_norm_of_the_studies(small):
    instance, _, _ = small
    A = instance.problem.A
    value, products = runner.singular_value(A, "arpack")
    assert value == instance._largest_singular_value()
    loose, fewer = runner.singular_value(A, "arpack", 0.1)
    # Lanczos approaches the largest singular value from below.
    assert 0 < fewer < products and 0.9 * value <= loose <= value * (1.0 + 1e-12)
    other, _ = runner.singular_value(A, "propack", maxiter=1000)
    assert other == pytest.approx(value, rel=1e-10)
    with pytest.raises(ValueError):
        runner.singular_value(A, "power")


def test_the_pilot_is_the_pilot_of_the_campaign(small):
    _, qp, args = small
    found = runner.pilot(qp, SOLVER, args, args.pilot_eps)
    stored = base.pilot_distance(qp, SOLVER, args)
    d = found.distance
    assert (d.a, d.b, d.c, d.e) == tuple(stored[f"pilot_{k}"] for k in "abce")
    assert (found.outer, found.inner, found.status) == (
        stored["pilot_outer"],
        stored["pilot_inner"],
        stored["pilot_status"],
    )
    assert runner.pilot(qp, SOLVER, args, 1.0).inner < found.inner


def test_the_calibration_depth_is_restored(small):
    _, qp, args = small
    before = base.CALIBRATION_DEPTH
    c_in, c_test = runner.calibrate(qp, args, 2, 3)
    assert c_in > 0.0 and c_test > 0.0 and base.CALIBRATION_DEPTH == before
    with pytest.raises(RuntimeError), runner.calibration_depth(3):
        assert base.CALIBRATION_DEPTH == 3
        raise RuntimeError
    assert base.CALIBRATION_DEPTH == before


# -- the start point -----------------------------------------------------------------


def test_a_zero_start_is_the_default_run(small):
    _, qp, args = small
    p = selection.apriori(args)
    cold = runner.timed_run(qp, args, 0, p)
    zeros = (np.zeros(qp.n), np.zeros(qp.mc), np.zeros(qp.n), np.zeros(qp.mc))
    same = runner.timed_run(qp, args, 0, p, zeros)
    assert cold["converged"]
    assert all(same[c] == cold[c] for c in runner.COUNTS)
    assert same["dual_residual"] == cold["dual_residual"]
    with pytest.raises(ValueError):
        drs.solve(qp, SOLVER, 1.0, 1.0, 1.6, 0.1, 1, 1e-8, start=(np.zeros(1),) * 4)


@pytest.mark.parametrize("rho", [1.0, 3.0])
def test_a_solution_starts_at_the_fixed_point_for_every_rho(small, rho):
    """``W = (x, A x - y / rho)``: nothing is left to do, whatever ``rho`` is."""
    _, qp, args = small
    solved = runner.pilot(qp, SOLVER, args, 1e-10)
    p = replace(selection.apriori(args), rho=rho)
    warm = runner.timed_run(qp, args, 0, p, runner.start_from(solved, rho))
    assert warm["converged"]
    assert (warm["outer_iterations"], warm["inner_steps"]) == (1, 0)
    assert max(warm["dual_residual"], warm["primal_residual"]) <= args.eps


def test_the_pilot_pair_saves_work(small):
    _, qp, args = small
    p = selection.apriori(args)
    found = runner.pilot(qp, SOLVER, args, args.pilot_eps)
    warm = runner.timed_run(qp, args, 0, p, runner.start_from(found, p.rho))
    cold = runner.timed_run(qp, args, 0, p)
    assert warm["converged"] and warm["inner_steps"] < cold["inner_steps"]
    assert max(warm["dual_residual"], warm["primal_residual"]) <= args.eps
    # The start is copied: the pilot's pair is not modified by the run.
    again = runner.pilot(qp, SOLVER, args, args.pilot_eps)
    assert np.array_equal(found.x, again.x) and np.array_equal(found.y, again.y)


# -- the runner ----------------------------------------------------------------------


def _arguments(tmp_path, *extra):
    return [
        "--allow-local",
        "--rows",
        "300",
        "--cols",
        "150",
        "--seeds",
        "0",
        "--calibration-repetitions",
        "3",
        "--short-calibration",
        "2",
        "2",
        "--repeats",
        "2",
        "--path-factors",
        "3",
        # The pilot tolerance is absolute: on this tiny instance a run to 1
        # stops before the distance is usable and the rule's choice diverges.
        "--loose-pilot-eps",
        "0.1",
        "--results-dir",
        str(tmp_path),
        "--name",
        "tiny",
        *extra,
    ]


def _read(path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def test_a_start_from_the_pilot_takes_the_choice_of_the_same_steps():
    by_label = {v.label: v for v in runner.VARIANTS}
    assert len(by_label) == len(runner.VARIANTS)
    assert runner.rule_source(by_label["warm_start"]) == "baseline"
    assert runner.rule_source(by_label["combined_warm"]) == "combined"
    for v in runner.VARIANTS:
        source = by_label[runner.rule_source(v)]
        assert source.start == "zero"
        assert (source.norm, source.pilot, source.calibration, source.strategy) == (
            v.norm,
            v.pilot,
            v.calibration,
            v.strategy,
        )
        if v.start == "zero":
            assert source is v
    with pytest.raises(ValueError):
        runner.rule_source(runner.Variant("x", "", "propack", "", "", start="pilot"))


def test_study_runs_and_charges_each_variant_its_steps(tmp_path, monkeypatch):
    starts = []
    start_from = runner.start_from

    def recorded(found, rho):
        starts.append((found.outer, found.inner))
        return start_from(found, rho)

    monkeypatch.setattr(runner, "start_from", recorded)
    directory = runner.main(_arguments(tmp_path))
    monkeypatch.undo()
    folder = directory / "seed0"
    variants = {
        (v["variant"], float(v["problem"])): v for v in _read(folder / "variants.csv")
    }
    components = _read(folder / "components.csv")
    runs = _read(folder / "runs.csv")
    assert {label for label, f in variants if f == 1.0} == {
        "apriori",
        *(v.label for v in runner.VARIANTS),
    }
    assert {label for label, f in variants if f == 3.0} == {
        "apriori",
        *runner.PATH_VARIANTS,
    }
    assert all(v["status"] == "ok" for v in variants.values())

    def median(kind, name, factor=1.0):
        return statistics.median(
            float(c["seconds"])
            for c in components
            if (c["kind"], c["name"], float(c["problem"])) == (kind, name, factor)
        )

    def seconds(label, step, factor=1.0):
        return float(variants[(label, factor)][f"{step}_seconds"])

    # Every step is timed once per round, and a variant is charged the median.
    for kind, names in (
        ("norm", ("arpack", "arpack_loose", "propack")),
        ("pilot", ("standard", "loose")),
        ("calibration", ("full", "short")),
    ):
        for name in names:
            timings = [c for c in components if (c["kind"], c["name"]) == (kind, name)]
            assert {c["repeat"] for c in timings if c["problem"] == "1.0"} == {
                "0",
                "1",
            }
    charged = dict(
        baseline=("arpack", "standard", "full"),
        calibration_short=("arpack", "standard", "short"),
        calibration_none=("arpack", "standard", ""),
        norm_loose=("arpack_loose", "standard", "full"),
        pilot_loose=("arpack", "loose", "full"),
        warm_start=("arpack", "standard", "full"),
        stride_alone=("arpack", "", "full"),
        norm_propack=("propack", "standard", "full"),
        combined=("arpack_loose", "loose", "short"),
        combined_warm=("arpack_loose", "loose", "short"),
    )
    assert set(charged) == {v.label for v in runner.VARIANTS}
    for label, (norm, pilot, calibration) in charged.items():
        assert seconds(label, "norm") == pytest.approx(median("norm", norm))
        assert seconds(label, "pilot") == pytest.approx(
            median("pilot", pilot) if pilot else 0.0
        )
        assert seconds(label, "calibration") == pytest.approx(
            median("calibration", calibration) if calibration else 0.0
        )
    for v in variants.values():
        parts = sum(float(v[f"{step}_seconds"]) for step in summarize.STEPS)
        assert float(v["selection_seconds"]) == pytest.approx(parts)
    assert float(variants[("apriori", 1.0)]["selection_seconds"]) == 0.0

    def choice(label, factor=1.0):
        v = variants[(label, factor)]
        return tuple(v[k] for k in ("rho", "tau", "sigma", "stride", "theta"))

    # The start from the pilot's pair keeps the baseline's choice; the stride
    # alone keeps the a priori pair and sigma.
    warm = variants[("warm_start", 1.0)]
    assert warm["start"] == "pilot" and choice("warm_start") == choice("baseline")
    assert warm["run"] != variants[("baseline", 1.0)]["run"]
    assert float(warm["start_seconds"]) > 0.0
    # The four options together: the choice of the cheaper selection, and the
    # run started from the pair of the pilot run it paid for, the loose one.
    both = variants[("combined_warm", 1.0)]
    assert both["start"] == "pilot" and both["option"] == "1+2+3+4"
    assert choice("combined_warm") == choice("combined")
    assert both["run"] not in {variants[("combined", 1.0)]["run"], warm["run"]}
    assert float(both["start_seconds"]) > 0.0
    assert float(both["rule_seconds"]) == float(
        variants[("combined", 1.0)]["rule_seconds"]
    )
    assert float(variants[("combined", 1.0)]["start_seconds"]) == 0.0
    pairs = {
        c["name"]: (int(c["outer_iterations"]), int(c["inner_steps"]))
        for c in components
        if (c["kind"], c["problem"], c["repeat"]) == ("pilot", "1.0", "0")
    }
    assert pairs["loose"] != pairs["standard"]
    assert starts == [pairs["standard"], pairs["loose"]] * 2
    started = {r["run"] for r in runs if r["start"] == "pilot"}
    assert started == {warm["run"], both["run"]}
    assert choice("stride_alone")[:3] == choice("apriori")[:3]
    # The loose norm is the inflated estimate from below.
    norms = {c["name"]: c for c in components if c["kind"] == "norm"}
    exact = float(norms["arpack"]["value"])
    raw = float(norms["arpack_loose"]["raw_value"])
    assert raw <= exact * (1.0 + 1e-12)
    assert float(norms["arpack_loose"]["value"]) == pytest.approx(1.05 * raw)
    assert float(variants[("norm_loose", 1.0)]["norm_value"]) == pytest.approx(
        1.05 * raw
    )
    # The other problem of the design: lambda times 3, the same norm and costs.
    assert float(variants[("apriori", 3.0)]["lam"]) == pytest.approx(
        3.0 * float(variants[("apriori", 1.0)]["lam"])
    )
    fresh, reuse = variants[("path_fresh", 3.0)], variants[("path_reuse_setup", 3.0)]
    assert fresh["run"] == reuse["run"] and choice("path_fresh", 3.0) == choice(
        "path_reuse_setup", 3.0
    )
    assert seconds("path_fresh", "pilot", 3.0) == pytest.approx(
        median("pilot", "standard", 3.0)
    )
    assert seconds("path_fresh", "norm", 3.0) == seconds("baseline", "norm")
    assert seconds("path_reuse_setup", "norm", 3.0) == 0.0
    assert seconds("path_reuse_setup", "calibration", 3.0) == 0.0
    assert seconds("path_reuse_setup", "pilot", 3.0) == seconds(
        "path_fresh", "pilot", 3.0
    )
    assert choice("path_reuse_all", 3.0) == choice("baseline")
    assert float(variants[("path_reuse_all", 3.0)]["selection_seconds"]) == 0.0
    # Every run converged with the certificate; a repeat retraces the first.
    assert all(r["converged"] == "True" for r in runs)
    assert all(r["repeat_identical"] == "True" for r in runs)
    assert all(
        max(float(r["dual_residual"]), float(r["primal_residual"])) <= 1e-8
        for r in runs
    )
    assert {r["repeat"] for r in runs} == {"0", "1"}
    assert {v["run"] for v in variants.values()} == {r["run"] for r in runs}

    # A finished seed is not computed again; other settings are refused.
    before = (folder / "runs.csv").read_text()
    runner.main(_arguments(tmp_path))
    assert (folder / "runs.csv").read_text() == before
    with pytest.raises(SystemExit):
        runner.main(_arguments(tmp_path, "--pilot-eps", "0.1"))

    # The tables.
    tables = summarize.main(["--results-dir", str(tmp_path)])
    rows = {(r["variant"], r["problem"]): r for r in tables["ablation"]}
    apriori = rows[("apriori", 1.0)]
    assert (apriori["selection_ratio"], apriori["run_ratio"]) == (0.0, 1.0)
    baseline = rows[("baseline", 1.0)]
    assert baseline["total_vs_baseline"] == pytest.approx(1.0)
    assert baseline["total_ratio"] == pytest.approx(
        baseline["selection_ratio"] + baseline["run_ratio"]
    )
    short = rows[("calibration_short", 1.0)]
    assert short["reference"] == "baseline"
    assert short["selection_vs_baseline"] == pytest.approx(
        short["selection_seconds"] / baseline["selection_seconds"]
    )
    assert rows[("path_reuse_all", 3.0)]["reference"] == "path_fresh"
    assert rows[("path_reuse_all", 3.0)]["apriori_seconds"] == pytest.approx(
        rows[("apriori", 3.0)]["run_seconds"]
    )
    for name in ("ablation", "effects", "steps"):
        assert (tmp_path / f"{name}.csv").exists()
    step = {(s["kind"], s["name"], s["problem"]): s for s in tables["steps"]}
    assert step[("norm", "arpack", 1.0)]["max_relative_error"] == 0.0
    assert (
        step[("norm", "arpack_loose", 1.0)]["median_products"]
        < (step[("norm", "arpack", 1.0)]["median_products"])
    )
    assert (
        step[("pilot", "loose", 1.0)]["median_inner"]
        < (step[("pilot", "standard", 1.0)]["median_inner"])
    )
    assert step[("calibration", "full", 1.0)]["median_cost_ratio"] > 0.0


@pytest.mark.parametrize(
    "extra",
    [
        ["--path-factors", "1"],
        ["--path-factors", "2", "2"],
        ["--norm-inflation", "0.9"],
        ["--loose-pilot-eps", "0"],
        ["--short-calibration", "0", "3"],
    ],
)
def test_inadmissible_settings_are_refused(tmp_path, extra):
    with pytest.raises(SystemExit):
        runner.main(_arguments(tmp_path, *extra))


def test_computing_outside_slurm_needs_the_flag(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    arguments = [a for a in _arguments(tmp_path) if a != "--allow-local"]
    with pytest.raises(SystemExit):
        runner.main(arguments)


def test_a_failed_norm_step_skips_its_variant(tmp_path):
    """PROPACK at its default limit does not converge: the variant has no run."""
    directory = runner.main(
        _arguments(
            tmp_path, "--rows", "3000", "--cols", "1500", "--propack-maxiter", "2"
        )
    )
    variants = {v["variant"]: v for v in _read(directory / "seed0" / "variants.csv")}
    assert variants["norm_propack"]["status"].startswith("the norm step propack")
    assert variants["norm_propack"]["run"] == ""
    assert variants["baseline"]["status"] == "ok"
    tables = summarize.summarize(tmp_path)
    row = next(r for r in tables["ablation"] if r["variant"] == "norm_propack")
    assert row.get("total_ratio", "") == ""
    step = next(
        s for s in tables["steps"] if (s["kind"], s["name"]) == ("norm", "propack")
    )
    assert step["failed"] == 1


# -- the tables ----------------------------------------------------------------------


def _variant(label, problem, selection_seconds, run, status="ok", **steps):
    row = dict(
        study="s",
        solver=SOLVER,
        rows=10,
        cols=5,
        seed="0",
        problem=str(problem),
        lam="0.1",
        variant=label,
        option="",
        strategy="joint",
        start="zero",
        status=status,
        norm="",
        pilot="",
        calibration="",
        rho="1.0",
        tau="1.0",
        sigma="0.1",
        stride="1",
        theta="1.6",
        norm_seconds="0.0",
        pilot_seconds="0.0",
        calibration_seconds="0.0",
        rule_seconds="0.0",
        start_seconds="0.0",
        selection_seconds=str(selection_seconds),
        predicted_cost="",
        run=run,
    )
    row.update({f"{k}_seconds": str(v) for k, v in steps.items()})
    return row


def _timing(run, repeat, seconds, converged=True, inner=100):
    return dict(
        study="s",
        seed="0",
        run=run,
        repeat=str(repeat),
        seconds=str(seconds),
        converged=str(converged),
        outer_iterations="10",
        inner_steps=str(inner),
        products="200",
        timing_environment="here",
    )


def test_ratios_are_paired_with_the_a_priori_run_and_the_baseline():
    variants = [
        _variant("apriori", 1.0, 0.0, "apriori@1"),
        _variant("baseline", 1.0, 6.0, "baseline@1", norm=2.0, pilot=1.0),
        _variant("cheap", 1.0, 1.0, "baseline@1"),
        _variant("slow", 1.0, 1.0, "slow@1"),
        _variant("apriori", 3.0, 0.0, "apriori@3"),
        _variant("path_fresh", 3.0, 4.0, "path_fresh@3"),
        _variant("path_reuse_all", 3.0, 0.0, "path_reuse_all@3"),
        _variant("failed", 1.0, 0.0, "", status="the norm step failed"),
    ]
    runs = [
        *(_timing("apriori@1", k, s) for k, s in enumerate((4.0, 5.0, 3.0))),
        *(
            _timing("baseline@1", k, s, inner=120)
            for k, s in enumerate((3.0, 2.0, 9.0))
        ),
        _timing("slow@1", 0, 600.0, converged=False),
        _timing("apriori@3", 0, 10.0),
        _timing("path_fresh@3", 0, 8.0),
        _timing("path_reuse_all@3", 0, 6.0),
    ]
    rows = {
        (r["variant"], r["problem"]): r for r in summarize.instances(variants, runs)
    }
    baseline = rows[("baseline", 1.0)]
    # Medians of the timings: 4 s a priori, 3 s at the chosen parameters.
    assert (baseline["apriori_seconds"], baseline["run_seconds"]) == (4.0, 3.0)
    assert (baseline["run_seconds_min"], baseline["run_seconds_max"]) == (2.0, 9.0)
    assert baseline["selection_ratio"] == 1.5 and baseline["run_ratio"] == 0.75
    assert baseline["total_ratio"] == 2.25 and baseline["inner_ratio"] == 1.2
    assert (baseline["norm_ratio"], baseline["pilot_ratio"]) == (0.5, 0.25)
    cheap = rows[("cheap", 1.0)]
    assert cheap["selection_vs_baseline"] == pytest.approx(1.0 / 6.0)
    assert cheap["run_vs_baseline"] == 1.0
    assert cheap["total_vs_baseline"] == pytest.approx(4.0 / 9.0)
    # A run that did not converge has no run or total ratio.
    slow = rows[("slow", 1.0)]
    assert slow["converged"] is False and slow["selection_ratio"] == 0.25
    assert (slow["run_ratio"], slow["total_ratio"], slow["total_vs_baseline"]) == (
        "",
        "",
        "",
    )
    # The other problem is paired with its own a priori run and fresh selection.
    reuse = rows[("path_reuse_all", 3.0)]
    assert reuse["reference"] == "path_fresh" and reuse["total_ratio"] == 0.6
    assert reuse["total_vs_baseline"] == pytest.approx(6.0 / 12.0)
    assert rows[("failed", 1.0)]["status"] == "the norm step failed"
    assert "total_ratio" not in rows[("failed", 1.0)]

    effects = {
        (e["variant"], e["problem"], e["quantity"]): e
        for e in summarize.effects(list(rows.values()))
    }
    total = effects[("baseline", 1.0, "total_ratio")]
    assert (total["instances"], total["with_ratio"], total["median"]) == (1, 1, 2.25)
    assert total["below_one"] == 0
    assert effects[("slow", 1.0, "total_ratio")]["with_ratio"] == 0
    assert effects[("path_reuse_all", 3.0, "run_ratio")]["below_one"] == 1


def test_source_hash_covers_the_method_and_not_the_summary():
    import hashlib

    digest = hashlib.sha256()
    paths = [ROOT / "osqp_ablation" / "__init__.py", ROOT / "osqp_ablation" / "run.py"]
    paths += sorted((ROOT / "osqp_selection").glob("*.py"))
    paths += sorted((ROOT / "inexact_osqp").glob("*.py"))
    paths += [ROOT / "studies" / "problems.py"]
    for path in paths:
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    assert runner.source_hash() == digest.hexdigest()
    assert heuristics.delta_for(1.0, 1.0, 1e-2, 1e-2) == 1e-2


# -- the campaign --------------------------------------------------------------------


@pytest.mark.parametrize("campaign", ["studies_v4_ablation", "studies_v4_ablation_v2"])
def test_campaign_task_list(campaign):
    """The tasks of studies_v4, with this campaign's copy of its data source."""
    lines = (ROOT / campaign / "studies.txt").read_text().splitlines()
    reference = (ROOT / "studies_v4" / "studies.txt").read_text().splitlines()
    assert [line.replace(f"{campaign}/", "studies_v4/") for line in lines] == reference
    for line in lines:
        args = runner.build_parser().parse_args(line.split())
        runner.validate(args)
        assert args.name and len(args.seeds) == 1
        assert (ROOT / args.dataset_spec).exists()
    assert json.loads((ROOT / campaign / "random.json").read_text()) == json.loads(
        (ROOT / "studies_v4" / "random.json").read_text()
    )
