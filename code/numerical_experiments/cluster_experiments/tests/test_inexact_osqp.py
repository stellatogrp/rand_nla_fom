"""Tests of inexact OSQP on the LASSO (``inexact_osqp``) against dense algebra."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from inexact_osqp import checks, drs, heuristics, solvers
from inexact_osqp import run as runner
from inexact_osqp.qp import LassoQP
from studies.problems import Instance

ROOT = runner.ROOT


def _instance(rows=80, cols=40, seed=0):
    spec = json.loads((ROOT / "datasets" / "random.json").read_text())["random_normal"]
    spec = dict(spec, rows=rows, cols=cols)
    instance = Instance(
        "lasso",
        seed,
        dict(
            dataset="random_normal",
            orientation="native",
            matrix_source=spec,
            lambda_ratio=0.01,
            data_dir="data",
        ),
    )
    return instance


@pytest.fixture(scope="module")
def small():
    instance = _instance()
    p = instance.problem
    L = instance.smoothness()
    truth = instance.ground_truth({}, L)
    d = p.A.shape[1]
    beta = truth.x[:d] - truth.x[d:]
    qp = LassoQP(p.A, p.target, p.regularization)
    x_star, y_star = qp.solution(beta)
    return dict(qp=qp, beta=beta, value=truth.value, x=x_star, y=y_star)


def test_operators_match_the_dense_qp(small):
    qp = small["qp"]
    P, A, q = qp.dense()
    rng = np.random.default_rng(1)
    x = rng.standard_normal(qp.n)
    y = rng.standard_normal(qp.mc)
    assert np.allclose(qp.A(x), A @ x)
    assert np.allclose(qp.At(y), A.T @ y)
    assert np.allclose(qp.P(x), P @ x)
    X = rng.standard_normal((qp.n, 3))
    assert np.allclose(qp.A_dense_block(X), A @ X)
    assert np.allclose(qp.At_dense_block(A @ X), A.T @ (A @ X))
    assert np.allclose(q, qp.q)
    assert math.isclose(qp.norm_A, np.linalg.norm(A, 2), rel_tol=1e-8)


@pytest.mark.parametrize("rho", [0.01, 0.3, 1.0, 2.5, 40.0])
def test_closed_form_spectrum(small, rho):
    qp = small["qp"]
    P, A, _ = qp.dense()
    eigenvalues = np.linalg.eigvalsh(P + rho * A.T @ A)
    low, high = qp.schur_spectrum(rho)
    assert math.isclose(low, eigenvalues[0], rel_tol=1e-8)
    assert math.isclose(high, eigenvalues[-1], rel_tol=1e-8)


def test_wide_design_spectrum():
    instance = _instance(rows=30, cols=60)
    p = instance.problem
    qp = LassoQP(p.A, p.target, p.regularization)
    P, A, _ = qp.dense()
    for rho in (0.2, 3.0):
        eigenvalues = np.linalg.eigvalsh(P + rho * A.T @ A)
        low, high = qp.schur_spectrum(rho)
        assert math.isclose(low, eigenvalues[0], rel_tol=1e-8)
        assert math.isclose(high, eigenvalues[-1], rel_tol=1e-8)


def test_reference_pair_solves_the_kkt_conditions(small):
    qp, x, y = small["qp"], small["x"], small["y"]
    assert np.linalg.norm(qp.P(x) + qp.q + qp.At(y)) < 1e-10
    z = qp.A(x)
    assert np.linalg.norm(z - qp.project(z)) < 1e-12
    # y is in the normal cone at z: nonpositive on the bounds, complementary.
    bounds = y[qp.m :]
    assert bounds.max() < 1e-10
    assert np.abs(bounds * z[qp.m :]).max() < 1e-10
    assert math.isclose(qp.lasso_objective(x), small["value"], rel_tol=1e-10)


def test_check_quantities(small):
    qp = small["qp"]
    rho, tau = 0.7, 1.3
    rng = np.random.default_rng(2)
    x, nu = rng.standard_normal(qp.n), rng.standard_normal(qp.mc)
    w_x, w_z = rng.standard_normal(qp.n), rng.standard_normal(qp.mc)
    c = drs.check(qp, x, nu, w_x, w_z, rho, tau)
    P, A, q = qp.dense()
    K = np.block([[P + tau * np.eye(qp.n), A.T], [A, -np.eye(qp.mc) / rho]])
    rhs = np.concatenate((tau * w_x - q, w_z))
    r = K @ np.concatenate((x, nu)) - rhs
    assert np.allclose(c.r_x, r[: qp.n]) and np.allclose(c.r_z, r[qp.n :])
    e = np.concatenate((x + c.h / tau - w_x, A @ x - nu / rho - w_z))
    zeta = np.concatenate((c.h / tau, c.primal))
    H = np.concatenate((np.full(qp.n, tau), np.full(qp.mc, rho)))
    assert math.isclose(c.e, math.sqrt(H @ e**2), rel_tol=1e-10)
    assert math.isclose(c.zeta, math.sqrt(H @ zeta**2), rel_tol=1e-10)
    assert math.isclose(c.p, math.sqrt(H @ (e - zeta) ** 2), rel_tol=1e-10)


def _exact_resolvent(qp, w_x, w_z, rho, tau):
    P, A, q = qp.dense()
    K = np.block([[P + tau * np.eye(qp.n), A.T], [A, -np.eye(qp.mc) / rho]])
    solution = np.linalg.solve(K, np.concatenate((tau * w_x - q, w_z)))
    return solution[: qp.n], solution[qp.n :]


def test_reordered_map_reproduces_osqp(small):
    """``S_k = (2F - I) W_k`` maps the reordered iteration onto OSQP's updates."""
    qp = small["qp"]
    P, A, q = qp.dense()
    rho, tau, theta = 0.8, 0.5, 1.6
    rng = np.random.default_rng(3)
    w_x, w_z = rng.standard_normal(qp.n), rng.standard_normal(qp.mc)
    x_t, _ = _exact_resolvent(qp, w_x, w_z, rho, tau)
    s_x, s_z = 2 * x_t - w_x, 2 * (A @ x_t) - w_z
    # An OSQP state with S_0 = (x_0, z_0 + y_0/rho) and y_0 in N_Z(z_0).
    x, z = s_x.copy(), qp.project(s_z)
    y = rho * (s_z - z)
    K = np.block([[P + tau * np.eye(qp.n), A.T], [A, -np.eye(qp.mc) / rho]])
    for _ in range(6):
        # OSQP (eq:osqp-consensus-updates), one step.
        solution = np.linalg.solve(K, np.concatenate((tau * x - q, z - y / rho)))
        x_tilde, nu = solution[: qp.n], solution[qp.n :]
        z_tilde = z + (nu - y) / rho
        x_next = theta * x_tilde + (1 - theta) * x
        z_next = qp.project(theta * z_tilde + (1 - theta) * z + y / rho)
        y = y + rho * (theta * z_tilde + (1 - theta) * z - z_next)
        x, z = x_next, z_next
        # The reordered map with an exact solve.
        x_t, nu_t = _exact_resolvent(qp, w_x, w_z, rho, tau)
        c = drs.check(qp, x_t, nu_t, w_x, w_z, rho, tau)
        w_x = w_x - theta * c.h / tau
        w_z = w_z - theta * c.primal
        x_t, _ = _exact_resolvent(qp, w_x, w_z, rho, tau)
        assert np.allclose(2 * x_t - w_x, x, atol=1e-9)
        assert np.allclose(2 * (A @ x_t) - w_z, z + y / rho, atol=1e-9)


@pytest.mark.parametrize("solver", solvers.SOLVERS)
def test_inner_solvers_reach_the_kkt_solution(small, solver):
    qp = small["qp"]
    rho, tau = 0.6, 0.9
    rng = np.random.default_rng(4)
    w_x, w_z = rng.standard_normal(qp.n), rng.standard_normal(qp.mc)
    x0, nu0 = rng.standard_normal(qp.n), rng.standard_normal(qp.mc)
    exact_x, _ = _exact_resolvent(qp, w_x, w_z, rho, tau)
    inner = solvers.make(solver, qp, rho, tau, rank=8, seed=0)
    c = drs.check(qp, x0, nu0, w_x, w_z, rho, tau)
    inner.begin(w_x, w_z, x0, nu0, c.r_x, c.r_z)
    inner.advance(400)
    x, nu = inner.pair()
    final = drs.check(qp, x, nu, w_x, w_z, rho, tau)
    assert final.e <= 1e-8 * c.e
    assert np.allclose(x, exact_x, atol=1e-7)


@pytest.mark.parametrize("solver", solvers.WITH_CONSTANTS)
@pytest.mark.parametrize("rho,tau", [(0.3, 2.0), (2.0, 0.2)])
def test_inner_contraction_constants(small, solver, rho, tau):
    """``||e^j||_H^2 <= C_0 alpha^j ||e^0||_H^2`` from a warm start."""
    qp = small["qp"]
    alpha, c0 = solvers.constants(qp, solver, rho, tau)
    assert 0.0 < alpha < 1.0 and c0 >= 1.0
    rng = np.random.default_rng(5)
    w_x, w_z = rng.standard_normal(qp.n), rng.standard_normal(qp.mc)
    x, nu = rng.standard_normal(qp.n), rng.standard_normal(qp.mc)
    c = drs.check(qp, x, nu, w_x, w_z, rho, tau)
    e0 = c.e
    inner = solvers.make(solver, qp, rho, tau)
    inner.begin(w_x, w_z, x, nu, c.r_x, c.r_z)
    for j in range(1, 30):
        inner.advance(1)
        x_j, nu_j = inner.pair()
        e = drs.check(qp, x_j, nu_j, w_x, w_z, rho, tau).e
        if e < 1e-12 * e0:
            break
        assert e**2 <= c0 * alpha**j * e0**2 * (1 + 1e-9)


def test_relaxed_constants():
    for sigma in (0.05, 0.3, 0.7):
        assert math.isclose(
            heuristics.c_relaxed(sigma, 1.0), (1 - sigma) / (1 + sigma), rel_tol=1e-12
        )
    assert heuristics.sigma_limit(1.6) == pytest.approx(0.25)
    assert heuristics.sigma_limit(1.0) == 1.0
    assert heuristics.c_relaxed(0.2499, 1.6) > 0.0
    assert heuristics.c_relaxed(0.2501, 1.6) < 0.0


@pytest.mark.parametrize("theta", [1.0, 1.6])
def test_sigma_star_minimizes_the_bound(theta):
    alpha, c0, stride = 0.3, 50.0, 2
    star = heuristics.sigma_star(alpha, c0, theta, stride)
    limit = heuristics.sigma_limit(theta)
    assert 0.0 < star < limit

    def bound(sigma):
        return (
            stride * math.log(1 / alpha) + heuristics.log_d(sigma, theta, c0)
        ) / heuristics.c_relaxed(sigma, theta)

    grid = np.geomspace(1e-6, limit * (1 - 1e-6), 20_000)
    assert bound(star) <= min(bound(s) for s in grid) * (1 + 1e-9)


def test_stride_choice_is_the_better_integer():
    args = (2e-3, 3e-3, 0.1, 1.6, 0.4, 30.0)
    star = heuristics.stride_star(*args)
    best = heuristics.stride_best(*args)
    assert best in (max(1, math.floor(star)), math.ceil(star))
    exact = heuristics.stride_exact(*args)
    costs = [heuristics.stride_cost(s, *args, relaxed=False) for s in range(1, 200)]
    assert exact == 1 + int(np.argmin(costs))


def test_distance_and_delta(small):
    qp, x, y = small["qp"], small["x"], small["y"]
    distance = heuristics.Distance.from_pair(qp, x, y, "oracle")
    rho, tau = 0.4, 2.0
    w_star_z = qp.A(x) - y / rho
    direct = tau * (x @ x) + rho * (w_star_z @ w_star_z)
    assert math.isclose(distance.squared(rho, tau), direct, rel_tol=1e-10)
    eps = 1e-6
    delta = heuristics.delta_for(rho, tau, eps, eps)
    # ||zeta||_H <= delta implies both residual norms are at most eps.
    assert delta / math.sqrt(1 / tau) <= eps * (1 + 1e-12)
    assert delta / math.sqrt(rho) <= eps * (1 + 1e-12)


def test_search_finds_the_grid_minimum(small):
    qp, x, y = small["qp"], small["x"], small["y"]
    distance = heuristics.Distance.from_pair(qp, x, y, "oracle")
    choice, axis, _, values = heuristics.search(
        qp, "gmres_schur", 0.1, 1.6, 1, 1e-8, distance
    )
    assert choice.work <= np.nanmin(values) * (1 + 1e-12)
    assert math.isclose(
        choice.work,
        heuristics.work(
            qp, "gmres_schur", choice.rho, choice.tau, 0.1, 1.6, 1, 1e-8, distance
        ),
    )


@pytest.mark.parametrize("solver", solvers.SOLVERS)
@pytest.mark.parametrize("theta", [1.0, 1.6])
def test_inexact_osqp_converges_and_checks_hold(small, solver, theta):
    qp = small["qp"]
    rho, tau, sigma, eps = 1.0, 0.5, 0.1, 1e-9
    delta = heuristics.delta_for(rho, tau, eps, eps)
    diagnostics = drs.Diagnostics(qp, rho, tau, small["x"], small["y"], exact=True)
    trace = drs.solve(
        qp,
        solver,
        rho,
        tau,
        theta,
        sigma,
        2,
        delta,
        rank=8,
        diagnostics=diagnostics,
        gate_eps=eps,
    )
    assert trace.converged
    certificate = checks.certificate(
        qp,
        trace.x,
        trace.nu,
        trace.zbar,
        rho,
        dict(value=small["value"], beta=small["beta"]),
    )
    assert certificate["dual_residual"] <= eps
    assert certificate["primal_residual"] <= eps
    # A run stops at the first pass of the common test: by the paper's terminal
    # test (then its quantities are within the tolerance in force at the end)
    # or earlier, at an accepted pair.
    assert trace.accepted_by[-1] in ("terminal", "kkt")
    if trace.accepted_by[-1] == "terminal":
        bound = trace.delta_final * math.sqrt(tau) * (1 + 1e-9)
        assert certificate["h_residual"] <= bound
    assert certificate["objective_error"] < 1e-7
    alpha, c0 = solvers.constants(qp, solver, rho, tau)
    result = checks.theory_checks(
        trace,
        sigma,
        theta,
        2,
        trace.delta_final,
        alpha,
        c0,
        relative=solver != "nystrom_schur",
    )
    assert result["decrease_violation"] <= 1e-10
    assert result["ratio_violation"] <= 1e-10
    assert result["outer_ratio"] <= 1.0
    if solver != "nystrom_schur":
        assert result["per_step_violations"] == 0
        assert result["total_ratio"] <= 1.0


def test_near_exact_baseline_converges(small):
    qp = small["qp"]
    rho, tau, eps = 1.0, 0.5, 1e-9
    delta = heuristics.delta_for(rho, tau, eps, eps)
    trace = drs.solve(
        qp, "cg_schur", rho, tau, 1.6, 0.0, 1, delta, exact_tolerance=1e-12
    )
    assert trace.converged
    assert set(trace.accepted_by[:-1]) <= {"exact", "stalled"}


def test_study_runs_resumes_and_summarizes(tmp_path):
    arguments = [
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
        "--sigmas",
        "0.05",
        "0.2",
        "0.5",
        "--strides",
        "1",
        "3",
        "--calibration-repetitions",
        "3",
        "--results-dir",
        str(tmp_path),
        "--name",
        "tiny",
    ]
    directory = runner.main(arguments)
    rows = runner.read_tables(directory, "runs")
    labels = {r["label"] for r in rows}
    assert {"exact", "osqp", "rho_tau_oracle", "sigma_star", "stride_star"} <= labels
    assert "all_oracle" in labels and "all_pilot" in labels
    # sigma 0.5 is not admissible at theta = 1.6.
    assert "sigma0.5" not in labels
    assert all(r["converged"] == "True" for r in rows)
    assert set(rows[0]) == set(runner.RUN_FIELDS)
    count = len(rows)
    runner.main(arguments)
    assert len(runner.read_tables(directory, "runs")) == count
    from inexact_osqp import summarize

    summarize.main(["--results-dir", str(tmp_path)])
    table = runner._read(tmp_path / "summary.csv")
    for row in table:
        if row["group"] == "osqp":
            continue
        n = row["instances"]
        for check in ("decrease", "outer", "work"):
            assert row[f"{check}_failed"] == "0"
        assert row["theory_unavailable"] == "0" and row["replay_diverged"] == "0"
        if row["group"] != "grid":  # replayed: actually checked
            assert row["decrease_passed"] == n and row["outer_passed"] == n
        assert row["certificate_ok"] == n
    from plots import inexact_osqp as figures

    written = figures.main(["--results-dir", str(tmp_path)])
    assert any(path.name == "rho_tau.png" for path in written)
    assert any(path.name == "sweeps.png" for path in written)


def test_settings_change_is_refused(tmp_path):
    base = [
        "--allow-local",
        "--rows",
        "200",
        "--cols",
        "100",
        "--groups",
        "exact",
        "--results-dir",
        str(tmp_path),
        "--name",
        "s",
    ]
    runner.main(base)
    with pytest.raises(SystemExit):
        runner.main([*base, "--eps", "1e-6"])


@pytest.mark.parametrize("campaign", ["inexact_osqp_v1", "inexact_osqp_v2"])
def test_campaign_task_list(campaign):
    """Every line parses; the seeds of a study share its settings; one seed each."""
    lines = (ROOT / campaign / "studies.txt").read_text().splitlines()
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
    assert json.loads((ROOT / campaign / "random.json").read_text()) == (
        json.loads((ROOT / "studies_v2" / "random.json").read_text())
    )


def test_campaign_v2_runs_the_studies_of_v1():
    """v2 changes the code, not the studies: the same lines but the spec path."""
    v1 = (ROOT / "inexact_osqp_v1" / "studies.txt").read_text()
    v2 = (ROOT / "inexact_osqp_v2" / "studies.txt").read_text()
    assert v2 == v1.replace(
        "inexact_osqp_v1/random.json", "inexact_osqp_v2/random.json"
    )


# -- measurement fairness (the adversarial review of 2026-11-17) ---------------


def _osqp_updates(qp, rho, tau, theta, steps):
    """``eq:osqp-consensus-updates`` with one scalar ``rho``, from zero."""
    P, A, q = qp.dense()
    K = np.block([[P + tau * np.eye(qp.n), A.T], [A, -np.eye(qp.mc) / rho]])
    x, z, y = np.zeros(qp.n), np.zeros(qp.mc), np.zeros(qp.mc)
    for _ in range(steps):
        solution = np.linalg.solve(K, np.concatenate((tau * x - q, z - y / rho)))
        x_tilde, nu = solution[: qp.n], solution[qp.n :]
        z_tilde = z + (nu - y) / rho
        x_next = theta * x_tilde + (1 - theta) * x
        z_next = qp.project(theta * z_tilde + (1 - theta) * z + y / rho)
        y = y + rho * (theta * z_tilde + (1 - theta) * z - z_next)
        x, z = x_next, z_next
    return x, y


def _osqp_iterates(qp, options, steps):
    import osqp
    import scipy.sparse as sp

    P, q, A, lower, upper = qp.osqp_data()
    model = osqp.OSQP()
    settings = dict(options, max_iter=steps, check_termination=0, time_limit=1e6)
    settings.update({k: v for k, v in options.items() if k == "check_termination"})
    model.setup(P=sp.triu(P, format="csc"), q=q, A=A, l=lower, u=upper, **settings)
    result = model.solve(raise_error=False)
    return result.x, result.y


def test_osqp_fixed_is_the_scalar_rho_iteration(small):
    """``osqp_fixed`` runs exactly the scalar-rho OSQP updates the paper reorders."""
    qp = small["qp"]
    args = runner.build_parser().parse_args(["--theta", "1.6"])
    config = dict(osqp="fixed", rho=0.7, tau=0.4)
    options = runner.osqp_options(args, config)
    assert options["rho_is_vec"] is False and options["scaling"] == 0
    x, y = _osqp_iterates(qp, options, 7)
    x_ref, y_ref = _osqp_updates(qp, 0.7, 0.4, 1.6, 7)
    assert np.allclose(x, x_ref, atol=1e-8) and np.allclose(y, y_ref, atol=1e-8)
    # OSQP's default rho vector (10^3 rho on the equality rows) is another
    # iteration: the test can tell them apart.
    x_vec, _ = _osqp_iterates(qp, dict(options, rho_is_vec=True), 7)
    assert not np.allclose(x_vec, x_ref, atol=1e-6)


class _Setup:
    """The parts of ``run.Setup`` that ``run_osqp`` and ``run_one`` use."""

    def __init__(self, data, seed=0):
        self.qp, self.seed = data["qp"], seed
        self.x_star, self.y_star = data["x"], data["y"]
        self.reference = dict(value=data["value"], beta=data["beta"])
        self.oracle = heuristics.Distance.from_pair(
            self.qp, self.x_star, self.y_star, "oracle"
        )


@pytest.mark.parametrize("kind", ["default", "untouched", "fixed"])
def test_osqp_rows_meet_the_common_certificate(small, kind):
    args = runner.build_parser().parse_args(["--eps", "1e-10", "--time-limit", "60"])
    config = dict(osqp=kind, rho=1.0, tau=0.5, heuristic_seconds=0.25)
    row, _ = runner.run_osqp(args, _Setup(small), config, dict(label=kind))
    assert row["converged"] and row["stopped_by"] == "converged"
    assert row["dual_residual"] <= 1e-10 and row["primal_residual"] <= 1e-10
    assert row["osqp_rounds"] >= 1 and row["osqp_eps_abs"] <= 1e-10
    # Setup-inclusive, like an inexact run's seconds.
    assert math.isclose(row["seconds"], row["setup_seconds"] + row["solve_seconds"])
    assert math.isclose(row["total_seconds"], row["seconds"] + 0.25)


def test_osqp_continues_when_infinity_norms_pass_but_euclidean_do_not(small):
    """At ``eps = 1e-10`` OSQP's infinity-norm stop misses the Euclidean one."""
    qp = small["qp"]
    args = runner.build_parser().parse_args(["--eps", "1e-10", "--time-limit", "60"])
    config = dict(osqp="fixed", rho=1.0, tau=0.5, heuristic_seconds=0.0)
    options = runner.osqp_options(args, config)
    x, y = _osqp_iterates(qp, dict(options, check_termination=25), 100_000)
    first = checks.certificate(qp, x, y)
    # The first stop of OSQP alone would fail the common certificate ...
    assert max(first["dual_residual"], first["primal_residual"]) > 1e-10
    row, _ = runner.run_osqp(args, _Setup(small), config, dict(label="fixed"))
    # ... so the row continues, tighter, and passes it with every round charged.
    assert row["converged"] and row["osqp_rounds"] > 1
    assert row["dual_residual"] <= 1e-10 and row["primal_residual"] <= 1e-10


def _row(label, group, converged, inner, seconds, heuristic=0.0, **extra):
    return dict(
        study="s",
        seed="0",
        label=label,
        group=group,
        converged=str(converged),
        inner_steps=str(inner),
        seconds=str(seconds),
        total_seconds=str(seconds + heuristic),
        heuristic_seconds=str(heuristic),
        **extra,
    )


def test_ratios_are_setup_inclusive_and_like_for_like():
    from inexact_osqp import summarize

    rows = [
        _row("all_oracle", "all", True, 50, 12.0),
        # OSQP: 100 s of factorization and 1 s of solve, no inner iterations.
        _row("osqp", "osqp", True, "", 101.0),
        _row("exact", "exact", True, 200, 20.0, heuristic=1.0),
    ]
    out = {(r["heuristic"], r["against"]): r for r in summarize.heuristic_rows(rows)}
    against_osqp = out["all_oracle", "osqp"]
    assert math.isclose(against_osqp["seconds_ratio"], 12.0 / 101.0)
    assert math.isclose(against_osqp["total_ratio"], 12.0 / 101.0)
    assert "inner_ratio" not in against_osqp  # OSQP has no inner iterations
    against_exact = out["all_oracle", "exact"]
    assert math.isclose(against_exact["seconds_ratio"], 12.0 / 20.0)
    assert math.isclose(against_exact["total_ratio"], 12.0 / 21.0)


def test_failed_heuristics_get_no_ratio_or_rank():
    from inexact_osqp import summarize

    rows = [
        _row("rho_tau_oracle", "rho_tau", False, 1, 0.5, heuristic=0.1),
        _row("grid_rho1_tau1", "grid", True, 100, 5.0),
        _row("grid_rho1_tau10", "grid", True, 300, 9.0),
    ]
    (entry,) = summarize.heuristic_rows(rows)
    assert entry["outcome"] == "not_converged" and not entry["converged"]
    assert entry["value"] == 1.0
    for key in ("inner_ratio", "seconds_ratio", "total_ratio", "rank"):
        assert key not in entry


def test_timed_runs_compute_no_diagnostics_and_replays_retrace_them(small):
    args = runner.build_parser().parse_args(
        ["--solver", "gmres_schur", "--eps", "1e-8"]
    )
    setup = _Setup(small)
    sweep = dict(
        label="sigma0.1",
        group="sigma",
        rho=1.0,
        tau=0.5,
        sigma=0.1,
        stride=2,
        heuristic_seconds=0.0,
    )
    row, history = runner.run_one(args, setup, "t", sweep)
    assert row["converged"] and row["replay_identical"] is True
    assert math.isfinite(row["initial_distance"]) and row["per_step_violations"] == 0
    assert all(math.isfinite(h["dist"]) for h in history)
    grid = dict(sweep, label="grid_rho1_tau0.5", group="grid")
    row, history = runner.run_one(args, setup, "t", grid)
    assert row["replay_identical"] == "" and math.isnan(row["initial_distance"])
    # The timed run itself never evaluates the diagnostics.
    trace = drs.solve(small["qp"], "gmres_schur", 1.0, 0.5, 1.6, 0.1, 2, 1e-8)
    assert trace.dist == [] and trace.residual == []


def test_heuristic_seconds_charge_every_heuristic_parameter():
    args = runner.build_parser().parse_args(
        ["--grid-rhos", "1", "--grid-taus", "1", "--sigmas", "0.1", "--strides", "1"]
    )
    p = dict(
        oracle_rho=1.0,
        oracle_tau=0.5,
        pilot_rho=2.0,
        pilot_tau=0.4,
        smoothness_seconds=1.0,
        search_seconds=0.01,
        pilot_seconds=2.0,
        pilot_search_seconds=0.02,
        sigma_star=0.03,
        sigma_star_seconds=0.001,
        stride_best=2,
        calibration_seconds=3.0,
        pilot_calibration_seconds=4.0,
        all_oracle_rho=1.0,
        all_oracle_tau=0.4,
        all_oracle_sigma=0.02,
        all_oracle_stride=3,
        all_oracle_seconds=0.05,
        all_pilot_rho=1.1,
        all_pilot_tau=0.4,
        all_pilot_sigma=0.02,
        all_pilot_stride=3,
        all_pilot_seconds=0.06,
    )
    cost = {c["label"]: c["heuristic_seconds"] for c in runner.configurations(args, p)}
    pair = 1.0 + 0.01
    assert cost["grid_rho1_tau1"] == 0.0 and cost["osqp"] == 0.0
    assert cost["osqp_untouched"] == 0.0
    for label in ("exact", "osqp_fixed", "rho_tau_oracle", "sigma0.1", "stride1"):
        assert math.isclose(cost[label], pair)
    assert math.isclose(cost["rho_tau_pilot"], 1.0 + 2.0 + 0.02)
    assert math.isclose(cost["sigma_star"], pair + 0.001)
    assert math.isclose(cost["stride_star"], pair + 3.0)
    # The joint paths: ||D||, the first search (which picks the calibration
    # pair), the calibration there, and the alternation's own searches.
    assert math.isclose(cost["all_oracle"], 1.0 + 0.01 + 3.0 + 0.05)
    assert math.isclose(cost["all_pilot"], 1.0 + 2.0 + 0.02 + 4.0 + 0.06)
    # Every row that uses a heuristic's output is charged at least the
    # norm estimate and a search; nothing that uses none is charged.
    for label, seconds in cost.items():
        if label.startswith(("grid", "osqp")) and label != "osqp_fixed":
            assert seconds == 0.0
        else:
            assert seconds >= 1.0 + 0.01


def test_setup_counts_against_the_same_budget_for_every_method(small, monkeypatch):
    """A slow setup is censored the same way for OSQP and for an inexact run."""
    import time as clock

    setup = _Setup(small)
    sweep = dict(
        label="sigma0.1",
        group="sigma",
        rho=1.0,
        tau=0.5,
        sigma=0.1,
        stride=1,
        heuristic_seconds=0.0,
    )
    osqp_config = dict(osqp="default", rho=1.0, tau=0.5, heuristic_seconds=0.0)
    generous = runner.build_parser().parse_args(["--time-limit", "60"])
    assert runner.run_one(generous, setup, "t", sweep)[0]["converged"]
    assert runner.run_osqp(generous, setup, osqp_config, dict(label="osqp"))[0][
        "converged"
    ]
    # A setup of 0.3 s against a budget of 0.2 s: both censored.
    tight = runner.build_parser().parse_args(["--time-limit", "0.2"])
    make = solvers.make

    def slow_make(*arguments, **options):
        clock.sleep(0.3)
        return make(*arguments, **options)

    monkeypatch.setattr(solvers, "make", slow_make)
    row, _ = runner.run_one(tight, setup, "t", dict(sweep, label="slow"))
    assert row["stopped_by"] == "time_limit" and not row["converged"]
    assert row["setup_seconds"] >= 0.3
    import osqp

    original = osqp.OSQP.setup

    def slow_setup(self, *arguments, **options):
        clock.sleep(0.3)
        return original(self, *arguments, **options)

    monkeypatch.setattr(osqp.OSQP, "setup", slow_setup)
    row, _ = runner.run_osqp(tight, setup, osqp_config, dict(label="osqp"))
    assert row["stopped_by"] == "time_limit" and not row["converged"]
    assert row["setup_seconds"] >= 0.3 and row["osqp_rounds"] == 0


def test_reporting_columns_are_off_the_clock(small, monkeypatch):
    """The LASSO columns of the certificate never enter any method's seconds."""
    import time as clock

    original = checks.certificate

    def slow_certificate(*arguments, **options):
        clock.sleep(0.5)
        return original(*arguments, **options)

    monkeypatch.setattr(checks, "certificate", slow_certificate)
    setup = _Setup(small)
    args = runner.build_parser().parse_args(["--time-limit", "60"])
    config = dict(osqp="fixed", rho=1.0, tau=0.5, heuristic_seconds=0.0)
    row, _ = runner.run_osqp(args, setup, config, dict(label="osqp_fixed"))
    assert row["converged"] and row["seconds"] < 0.5
    sweep = dict(
        label="sigma0.1",
        group="sigma",
        rho=1.0,
        tau=0.5,
        sigma=0.1,
        stride=1,
        heuristic_seconds=0.0,
    )
    row, _ = runner.run_one(args, setup, "t", sweep)
    assert row["converged"] and row["seconds"] < 0.5


def test_failed_baselines_stay_visible_in_the_figures():
    from plots import inexact_osqp as figures

    def run(seed, label, group, converged, total):
        return dict(
            seed=str(seed),
            label=label,
            group=group,
            converged=str(converged),
            total_seconds=str(total),
            seconds=str(total),
        )

    runs = [
        run(0, "exact", "exact", True, 10.0),
        run(0, "all_oracle", "all", True, 2.0),
        run(0, "grid_rho1_tau1", "grid", True, 3.0),
        # Instance 1: the near-exact run fails, the heuristic converges.
        run(1, "exact", "exact", False, 600.0),
        run(1, "all_oracle", "all", True, 4.0),
        run(1, "grid_rho1_tau1", "grid", False, 600.0),
    ]
    result = figures.outcomes(runs)
    assert result.instances == 2 and result.baseline == 1
    assert result.ran["all_oracle"] == 2 and result.converged["all_oracle"] == 2
    assert result.ratios["all_oracle"] == [0.2]  # paired instances only
    assert result.ran["best_grid"] == 2 and result.converged["best_grid"] == 1
    # A study whose baseline never converges still gets its panel.
    never = [r for r in runs if r["seed"] == "1"]
    figures.style.apply()
    fig, ax = figures.style.plt.subplots()
    figures._ratio_panel(ax, never, "t")
    texts = [t.get_text() for t in ax.texts]
    assert any("No instance" in t for t in texts)
    assert any("1 of 1 converged" in t for t in texts)
    figures.style.plt.close(fig)
    # A study with a converged baseline but none of the compared rows (a
    # solver without verified constants runs only its sweeps) says so, not
    # that the baseline failed.
    sweeps_only = [
        run(0, "exact", "exact", True, 10.0),
        run(0, "sigma0.1", "sigma", True, 3.0),
        run(0, "stride1", "stride", True, 3.0),
    ]
    fig, ax = figures.style.plt.subplots()
    figures._ratio_panel(ax, sweeps_only, "t")
    texts = [t.get_text() for t in ax.texts]
    assert any("None of the compared rows" in t for t in texts)
    assert not any("No instance" in t for t in texts)
    figures.style.plt.close(fig)


def test_the_deadline_comes_before_the_terminal_test(small, monkeypatch):
    """A terminal check that ends after the time limit is censored, as for OSQP."""
    qp = small["qp"]
    now = [0.0]

    class Slow:
        """An inner solver each of whose advances takes 2 s of the fake clock."""

        steps = restarts = setup_products = 0

        def begin(self, *arguments):
            pass

        def advance(self, stride):
            now[0] += 2.0
            self.steps += stride

        def pair(self):
            return np.zeros(qp.n), np.zeros(qp.mc)

    real = drs.check
    calls = [0]

    def scripted(*arguments):
        c = real(*arguments)
        calls[0] += 1
        if calls[0] == 1:
            c.e = math.inf  # the first check accepts nothing
        else:
            c.zeta = 0.0  # every later check passes the terminal test
        return c

    monkeypatch.setattr(drs.time, "perf_counter", lambda: now[0])
    monkeypatch.setattr(solvers, "make", lambda *a, **k: Slow())
    monkeypatch.setattr(drs, "check", scripted)
    trace = drs.solve(qp, "gmres_schur", 1.0, 0.5, 1.6, 0.1, 1, 1e-8, time_limit=1.0)
    assert calls[0] == 2
    assert not trace.converged and trace.stopped_by == "time_limit"
    # Within the budget the same terminal check is accepted.
    now[0], calls[0] = 0.0, 0
    trace = drs.solve(qp, "gmres_schur", 1.0, 0.5, 1.6, 0.1, 1, 1e-8, time_limit=3.0)
    assert trace.converged and trace.seconds <= 3.0


def test_a_kkt_test_that_crosses_the_deadline_is_censored(small, monkeypatch):
    """The common KKT test is on the clock: a pass that ends late is censored."""
    qp = small["qp"]
    now = [0.0]
    real = drs.check

    def terminal(*arguments):
        c = real(*arguments)
        c.zeta = 0.0  # the paper's terminal test passes at once
        return c

    def slow_kkt(qp, c, rho):
        now[0] += 2.0  # the KKT test takes 2 s of the fake clock, and passes
        return 0.0, 0.0

    monkeypatch.setattr(drs.time, "perf_counter", lambda: now[0])
    monkeypatch.setattr(drs, "check", terminal)
    monkeypatch.setattr(drs, "kkt_test", slow_kkt)
    trace = drs.solve(
        qp, "gmres_schur", 1.0, 0.5, 1.6, 0.1, 1, 1e-8, time_limit=1.0, gate_eps=1e-8
    )
    assert not trace.converged and trace.stopped_by == "time_limit"
    now[0] = 0.0
    trace = drs.solve(
        qp, "gmres_schur", 1.0, 0.5, 1.6, 0.1, 1, 1e-8, time_limit=3.0, gate_eps=1e-8
    )
    assert trace.converged and trace.seconds <= 3.0


def test_diagnostic_exact_solves_are_certified_or_unavailable():
    """On an ill-conditioned design a diagnostic is right or nan, never wrong."""
    import scipy.sparse as sp

    singular = np.logspace(0.0, 6.0, 100)
    qp = LassoQP(sp.diags(singular).tocsr(), np.ones(100), 0.1, norm_D=1e6)
    rho = tau = 1.0
    rng = np.random.default_rng(6)
    w_x, w_z = rng.standard_normal(qp.n), rng.standard_normal(qp.mc)
    diagnostics = drs.Diagnostics(qp, rho, tau, None, None, exact=True)
    value = diagnostics.residual(w_x, w_z)
    P, A, q = qp.dense()
    Q = P + tau * np.eye(qp.n) + rho * A.T @ A
    x = np.linalg.solve(Q, tau * w_x - q + rho * A.T @ w_z)
    Ax = A @ x
    nu = rho * (Ax - w_z)
    h = P @ x + q + A.T @ nu
    primal = Ax - qp.project(Ax + nu / rho)
    direct = math.sqrt((h @ h) / tau + rho * (primal @ primal))
    if math.isnan(value):
        assert diagnostics.failures == 1
    else:
        assert diagnostics.failures == 0
        assert abs(value - direct) <= 1e-6 * max(direct, 1.0)


def test_unavailable_residuals_are_never_counted_as_violations(small):
    qp = small["qp"]
    rho, tau, sigma, eps = 1.0, 0.5, 0.1, 1e-9
    delta = heuristics.delta_for(rho, tau, eps, eps)
    diagnostics = drs.Diagnostics(qp, rho, tau, small["x"], small["y"], exact=True)
    trace = drs.solve(
        qp, "gmres_schur", rho, tau, 1.6, sigma, 1, delta, diagnostics=diagnostics
    )
    alpha, c0 = solvers.constants(qp, "gmres_schur", rho, tau)
    complete = checks.theory_checks(trace, sigma, 1.6, 1, delta, alpha, c0, True)
    trace.residual[3] = math.nan
    partial = checks.theory_checks(trace, sigma, 1.6, 1, delta, alpha, c0, True)
    assert partial["residual_failures"] == 1
    assert partial["per_step_checked"] == complete["per_step_checked"] - 1
    assert partial["per_step_violations"] == complete["per_step_violations"] == 0
    trace.residual[0] = math.nan  # without ||R(W_0)|| no total bound
    assert math.isnan(
        checks.theory_checks(trace, sigma, 1.6, 1, delta, alpha, c0, True)[
            "total_ratio"
        ]
    )


def test_natural_map_kkt_residual(small):
    """Zero at the KKT pair, robust to rounding, and bounded by complementary pairs."""
    qp, x, y = small["qp"], small["x"], small["y"]
    dual, primal = qp.kkt_residuals(x, y)
    assert dual < 1e-10 and primal < 1e-10
    # Rounding-size multipliers on active bounds do not inflate the residual
    # (a sign-based pairing would put z = 0 there and report ||Ax||).
    noisy = y.copy()
    active = np.flatnonzero(qp.A(x)[qp.m :] > 1e-3) + qp.m
    noisy[active] = -1e-17
    assert qp.kkt_residuals(x, noisy)[1] < 1e-10
    # For a multiplier in the normal cone at a feasible z, the second residual
    # is at most 2 ||Ax - z||.
    rng = np.random.default_rng(7)
    shifted = x + 1e-3 * rng.standard_normal(qp.n)
    Ax = qp.A(shifted)
    z = qp.project(Ax + y)
    m_cone = (Ax + y) - z  # in the normal cone at z
    assert qp.kkt_residuals(shifted, m_cone)[1] <= 2 * np.linalg.norm(Ax - z) + 1e-12


def test_the_kkt_gate_holds_where_the_terminal_test_alone_does_not():
    """The review's scalar case: rho = 100, tau = 0.01 in the default grid."""
    import scipy.sparse as sp

    qp = LassoQP(sp.csr_matrix([[1.0]]), np.array([1.0]), 0.1)
    rho, tau, theta, sigma, eps = 100.0, 0.01, 1.6, 0.1, 1e-8
    delta = heuristics.delta_for(rho, tau, eps, eps)
    plain = drs.solve(qp, "cg_schur", rho, tau, theta, sigma, 1, delta)
    gated = drs.solve(qp, "cg_schur", rho, tau, theta, sigma, 1, delta, gate_eps=eps)
    reference = dict(value=0.5 * 0.1**2 + 0.1 * 0.9, beta=np.array([0.9]))
    alone = checks.certificate(qp, plain.x, plain.nu, plain.zbar, rho, reference)
    held = checks.certificate(qp, gated.x, gated.nu, gated.zbar, rho, reference)
    # The paper's terminal test passes with a KKT residual far above eps ...
    assert plain.converged and alone["h_residual"] <= eps
    assert alone["dual_residual"] > 10 * eps
    # ... the gate goes on, tighter, until the common KKT test holds.
    assert gated.converged and gated.tightenings >= 1
    assert held["dual_residual"] <= eps and held["primal_residual"] <= eps
    assert held["lasso_residual"] <= 10 * eps


def _with(monkeypatch, *, advance=0.0, pair=0.0, clock=None):
    """Wrap every inner solver: delays per advance and per pair (real or fake)."""
    import time as real_time

    make = solvers.make

    def wrapped(*arguments, **options):
        inner = make(*arguments, **options)
        original_advance, original_pair = inner.advance, inner.pair

        def slow_advance(stride):
            if clock is not None:
                clock[0] += advance
            elif advance:
                real_time.sleep(advance)
            original_advance(stride)

        def slow_pair():
            if pair:
                real_time.sleep(pair)
            return original_pair()

        inner.advance, inner.pair = slow_advance, slow_pair
        return inner

    monkeypatch.setattr(solvers, "make", wrapped)


def test_theory_checks_count_only_the_work_the_timed_run_did(small, monkeypatch):
    """A final inner solve cut by the deadline is not completed by the replay."""
    now = [0.0]
    monkeypatch.setattr(drs.time, "perf_counter", lambda: now[0])
    _with(monkeypatch, advance=2.0, clock=now)
    args = runner.build_parser().parse_args(["--time-limit", "1", "--eps", "1e-8"])
    # tau small: the first check of the first subproblem cannot be accepted.
    config = dict(
        label="sigma0.1",
        group="sigma",
        rho=1.0,
        tau=0.001,
        sigma=0.1,
        stride=1,
        heuristic_seconds=0.0,
    )
    row, history = runner.run_one(args, _Setup(small), "t", config)
    assert row["stopped_by"] == "time_limit" and row["inner_steps"] == 1
    assert row["replay_identical"] is True  # interrupted last iteration allowed
    assert row["k_delta"] == 0  # the timed run accepted nothing
    if math.isfinite(row["total_ratio"]):
        assert math.isclose(row["total_ratio"] * row["total_bound"], 1.0)
    assert [h["steps"] for h in history] == [1]


def test_check_cost_includes_forming_the_iterate(small, monkeypatch):
    """``c_test`` times ``inner.pair()`` and the check, as the loop runs them."""
    _with(monkeypatch, pair=0.02)
    args = runner.build_parser().parse_args(
        ["--solver", "gmres_schur", "--calibration-repetitions", "3"]
    )
    c_in, c_test = runner.calibrate(small["qp"], args, 1.0, 0.5)
    assert c_test >= 0.02 and c_in < 0.02


def _tiny(tmp_path, *extra):
    return [
        "--allow-local",
        "--rows",
        "200",
        "--cols",
        "100",
        "--groups",
        "exact",
        "--calibration-repetitions",
        "2",
        "--results-dir",
        str(tmp_path),
        "--name",
        "tiny",
        *extra,
    ]


def _spoil_reference(monkeypatch, bad_calls):
    """``ground_truth`` returns a non-optimal point on the given calls."""
    from studies.problems import Instance

    original = Instance.ground_truth
    calls = [0]

    def spoiled(self, settings, smoothness=None):
        truth = original(self, settings, smoothness)
        calls[0] += 1
        if calls[0] in bad_calls:
            truth.x = truth.x.copy()
            truth.x[0] += 1e-3  # a LASSO point that is not optimal
        return truth

    monkeypatch.setattr(Instance, "ground_truth", spoiled)
    return calls


def test_an_inaccurate_reference_is_retried_then_refused(tmp_path, monkeypatch):
    calls = _spoil_reference(monkeypatch, bad_calls={1, 2})
    with pytest.raises(SystemExit, match="fails validation"):
        runner.main(_tiny(tmp_path))
    assert calls[0] == 2  # retried once
    assert runner.read_tables(tmp_path / "tiny", "runs") == []  # nothing written


def test_a_retried_reference_is_validated_and_recorded(tmp_path, monkeypatch):
    _spoil_reference(monkeypatch, bad_calls={1})
    directory = runner.main(_tiny(tmp_path))
    (parameters,) = runner.read_tables(directory, "parameters")
    assert parameters["truth_retried"] == "True"
    assert float(parameters["truth_kkt_primal"]) <= runner.REFERENCE_FACTOR * 1e-8


def test_partial_force_never_mixes_studies(tmp_path):
    directory = runner.main(_tiny(tmp_path, "--seeds", "0", "1"))
    seed1 = (directory / "seed1" / "runs.csv").read_text()
    # Same settings: --force reruns seed 0 alone and leaves seed 1 as it was.
    runner.main(_tiny(tmp_path, "--seeds", "0", "--force"))
    assert (directory / "seed1" / "runs.csv").read_text() == seed1
    assert {r["seed"] for r in runner.read_tables(directory, "runs")} == {"0", "1"}
    # Other settings: refused even with --force, nothing deleted.
    with pytest.raises(SystemExit, match="another --name"):
        runner.main(_tiny(tmp_path, "--seeds", "0", "--force", "--eps", "1e-6"))
    assert (directory / "seed0" / "runs.csv").exists()
    # Tables made with other settings are never aggregated with the study's.
    own = directory / "seed1" / "settings.json"
    changed = json.loads(own.read_text())
    changed["eps"] = 1e-6
    own.write_text(json.dumps(changed))
    with pytest.raises(SystemExit, match="incompatible"):
        runner.read_tables(directory, "runs")


def test_restarted_schur_gmres_is_not_held_to_the_unrestarted_bound(small):
    """Across several restart boundaries the Chebyshev constants do not apply."""
    args = runner.build_parser().parse_args(
        ["--solver", "gmres_schur", "--restart", "2", "--eps", "1e-8"]
    )
    config = dict(
        label="sigma0.01",
        group="sigma",
        rho=10.0,
        tau=0.01,  # ill-conditioned: many steps per subproblem, many restarts
        sigma=0.01,
        stride=1,
        heuristic_seconds=0.0,
    )
    row, _ = runner.run_one(args, _Setup(small), "t", config)
    assert row["converged"] and row["restarts"] >= 3
    assert row["contraction"] == "restarted"
    assert math.isnan(row["per_step_violations"]) and math.isnan(row["total_ratio"])
    # The outer checks do not depend on the inner solver and still run.
    assert row["decrease_violation"] <= 1e-10 and row["outer_ratio"] <= 1.0
    # Without restarts the same configuration is checked against its bound.
    unrestarted = runner.build_parser().parse_args(
        ["--solver", "gmres_schur", "--eps", "1e-8"]
    )
    row, _ = runner.run_one(unrestarted, _Setup(small), "t", config)
    assert row["restarts"] == 0 and row["contraction"] == "deterministic"
    assert row["per_step_violations"] == 0
    # The KKT-system bound holds step by step, so restarts keep it.
    assert solvers.bound_holds("gmres_kkt", restarts=5)
    assert not solvers.bound_holds("gmres_schur", restarts=1)


def test_osqp_matrix_construction_is_on_the_clock(small, monkeypatch):
    import time as clock

    qp = small["qp"]
    original = type(qp).osqp_data

    def slow_data(self):
        clock.sleep(0.3)
        return original(self)

    monkeypatch.setattr(type(qp), "osqp_data", slow_data)
    config = dict(osqp="default", rho=1.0, tau=0.5, heuristic_seconds=0.0)
    generous = runner.build_parser().parse_args(["--time-limit", "60"])
    row, _ = runner.run_osqp(generous, _Setup(small), config, dict(label="osqp"))
    assert row["converged"] and row["setup_seconds"] >= 0.3
    tight = runner.build_parser().parse_args(["--time-limit", "0.2"])
    row, _ = runner.run_osqp(tight, _Setup(small), config, dict(label="osqp"))
    assert row["stopped_by"] == "time_limit" and not row["converged"]

    def failing_data(self):
        raise MemoryError("lifted matrices")

    monkeypatch.setattr(type(qp), "osqp_data", failing_data)
    row, _ = runner.run_osqp(generous, _Setup(small), config, dict(label="osqp"))
    assert row["stopped_by"] == "setup_failed" and "lifted" in row["error"]


@pytest.mark.parametrize("solver", solvers.SOLVERS)
def test_a_failed_kkt_test_never_ends_in_convergence(solver):
    """The review's reproducer: tightening once left zeta below the new delta."""
    import scipy.sparse as sp

    qp = LassoQP(sp.csr_matrix([[100.0]]), np.array([1e-9]), 1e-9)
    rho, tau, theta, sigma, eps = 100.0, 0.01, 1.6, 0.1, 1e-6
    delta = heuristics.delta_for(rho, tau, eps, eps)
    trace = drs.solve(
        qp, solver, rho, tau, theta, sigma, 1, delta, rank=1, gate_eps=eps
    )
    certificate = checks.certificate(qp, trace.x, trace.nu, trace.zbar, rho)
    # The gate failed at least once (where it used to accept anyway), the run
    # went on, and it converged only with the KKT test passed.
    assert trace.tightenings >= 1 and trace.converged
    assert certificate["dual_residual"] <= eps
    assert certificate["primal_residual"] <= eps
    assert trace.delta_final < delta


def test_an_interrupted_write_leaves_one_trajectory_per_run(tmp_path):
    """Killed after a history append, before its runs.csv row: resume cleanly."""
    from collections import defaultdict

    arguments = _tiny(tmp_path, "--groups", "exact", "sigma", "--sigmas", "0.1")
    directory = runner.main(arguments)
    runs_path = directory / "seed0" / "runs.csv"
    lines = runs_path.read_text().splitlines(keepends=True)
    removed = lines[-1].split(",")[5]  # the label of the last run
    # The runs.csv row of the last run was never written, and the history
    # file ends in a row cut short by the kill.
    runs_path.write_text("".join(lines[:-1]))
    with (directory / "seed0" / "histories.csv").open("a") as handle:
        handle.write(f"tiny,random_normal,200,100,0,{removed},0,1.0")
    runner.main(arguments)  # resume
    histories = runner.read_tables(directory, "histories")
    by_run = defaultdict(list)
    for row in histories:
        by_run[row["label"]].append(int(row["k"]))
    runs = runner.read_tables(directory, "runs")
    assert {r["label"] for r in runs} == set(by_run)
    for label, ks in by_run.items():
        assert ks == sorted(set(ks)), f"{label} has more than one trajectory"
        assert ks[0] == 0
    assert runner.committed_histories(directory) == histories


def test_a_runs_row_cut_short_is_redone_not_taken_as_a_result(tmp_path, capsys):
    """Killed inside the runs.csv append: the run is redone on resume."""
    arguments = _tiny(tmp_path, "--groups", "exact", "sigma", "--sigmas", "0.1")
    directory = runner.main(arguments)
    runs_path = directory / "seed0" / "runs.csv"
    lines = runs_path.read_text().splitlines(keepends=True)
    label = lines[-1].split(",")[5]
    # Only the first six fields of the last row reached the disk.
    runs_path.write_text("".join(lines[:-1]) + ",".join(lines[-1].split(",")[:6]))
    # Aggregation skips the partial row, loudly, instead of reading a result.
    rows = runner.read_tables(directory, "runs")
    assert label not in {r["label"] for r in rows}
    assert "incomplete rows skipped" in capsys.readouterr().err
    runner.main(arguments)  # resume: the run is redone
    rows = runner.read_tables(directory, "runs")
    labels = [r["label"] for r in rows]
    assert labels.count(label) == 1 and len(labels) == len(set(labels))
    assert all(runner.complete(r, "runs") for r in rows)
    assert "incomplete rows skipped" not in capsys.readouterr().err


def test_a_study_runs_every_osqp_row_at_a_cadence_that_does_not_divide_50(tmp_path):
    directory = runner.main(
        _tiny(tmp_path, "--groups", "exact", "osqp", "--kkt-every", "20")
    )
    rows = {r["label"]: r for r in runner.read_tables(directory, "runs")}
    assert {"osqp", "osqp_untouched", "osqp_fixed"} <= set(rows)
    for label in ("osqp", "osqp_untouched", "osqp_fixed"):
        assert rows[label]["converged"] == "True", rows[label]["stopped_by"]


def test_a_table_from_before_the_later_columns_is_read_not_skipped(tmp_path, capsys):
    """An earlier schema lacks columns; a truncated line lacks values."""
    import csv

    arguments = _tiny(tmp_path, "--groups", "exact", "sigma", "--sigmas", "0.1")
    directory = runner.main(arguments)
    runs_path = directory / "seed0" / "runs.csv"
    with runs_path.open() as handle:
        rows = list(csv.DictReader(handle))
    later = runner.LATER_FIELDS["runs"]
    earlier = [f for f in runner.table_fields("runs") if f not in later]
    with runs_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=earlier, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    read = runner.read_tables(directory, "runs")
    assert {r["label"] for r in read} == {r["label"] for r in rows}
    assert all(runner.complete(r, "runs") for r in read)
    assert "incomplete rows skipped" not in capsys.readouterr().err
    # In the earlier schema too, a line cut short is still incomplete ...
    lines = runs_path.read_text().splitlines(keepends=True)
    runs_path.write_text("".join(lines[:-1]) + ",".join(lines[-1].split(",")[:6]))
    assert len(runner.read_tables(directory, "runs")) == len(rows) - 1
    assert "incomplete rows skipped" in capsys.readouterr().err
    # ... and so is a current-schema line that lacks a later column's value.
    full = dict(rows[0], **{f: "" for f in later})
    assert runner.complete(full, "runs")
    assert not runner.complete(dict(full, osqp_own_stop=None), "runs")


def test_diverged_replays_are_reported_unavailable_not_passed(capsys, tmp_path):
    from inexact_osqp import summarize

    def row(replay, decrease):
        return dict(
            study="s",
            rows="1",
            cols="1",
            seed="0",
            label="sigma0.1",
            group="sigma",
            solver="gmres_schur",
            contraction="deterministic",
            exact_tolerance="",
            converged="True",
            eps="1e-8",
            dual_residual="1e-9",
            primal_residual="1e-9",
            replay_identical=replay,
            decrease_violation=decrease,
            decrease_eligible="5",
            decrease_checked="5" if decrease != "nan" else "0",
            ratio_violation="0",
            outer_ratio="0.5" if decrease != "nan" else "nan",
            per_step_violations="0" if decrease != "nan" else "nan",
            total_ratio="0.5" if decrease != "nan" else "nan",
            outer_iterations="100",
            per_step_checked="100" if decrease != "nan" else "0",
            residual_failures="0",
        )

    (summary,) = summarize.summarize_study(
        [row("True", "0"), dict(row("False", "nan"), seed="1")]
    )
    assert summary["replay_diverged"] == 1 and summary["theory_unavailable"] == 1
    assert summary["decrease_passed"] == 1 and summary["decrease_failed"] == 0
    assert summary["outer_passed"] == 1 and summary["work_passed"] == 1
    # The grid, without a replay by design, is "not run", not passed.
    (grid,) = summarize.summarize_study([dict(row("", "nan"), group="grid")])
    assert grid["theory_not_run"] == 1 and grid["decrease_passed"] == 0


def test_partial_per_step_coverage_is_not_a_pass():
    """99 of 100 exact solves uncertified: the work bound is unavailable."""
    from inexact_osqp import summarize

    base = dict(
        study="s",
        rows="1",
        cols="1",
        seed="0",
        label="sigma0.1",
        group="sigma",
        solver="gmres_schur",
        contraction="deterministic",
        exact_tolerance="",
        converged="True",
        eps="1e-8",
        dual_residual="1e-9",
        primal_residual="1e-9",
        replay_identical="True",
        decrease_violation="0",
        decrease_eligible="5",
        decrease_checked="5",
        ratio_violation="0",
        outer_ratio="0.5",
        outer_iterations="100",
        per_step_violations="0",
        total_ratio="0.5",
    )
    partial = dict(base, per_step_checked="1", residual_failures="99")
    (summary,) = summarize.summarize_study([partial])
    assert summary["work_passed"] == 0 and summary["work_failed"] == 0
    assert summary["theory_unavailable"] == 1
    # An observed violation stays a failure, whatever the coverage.
    violated = dict(partial, per_step_violations="1")
    (summary,) = summarize.summarize_study([violated])
    assert summary["work_failed"] == 1
    # Full coverage and no violation: passed.
    full = dict(base, per_step_checked="100", residual_failures="0")
    (summary,) = summarize.summarize_study([full])
    assert summary["work_passed"] == 1 and summary["theory_unavailable"] == 0


def test_the_last_update_of_a_run_cut_by_the_outer_limit_is_checked(small):
    """max_outer = 1: one accepted update, and it is checked (not vacuous)."""
    args = runner.build_parser().parse_args(["--max-outer", "1", "--eps", "1e-8"])
    config = dict(
        label="sigma0.1",
        group="sigma",
        rho=1.0,
        tau=0.5,
        sigma=0.1,
        stride=1,
        heuristic_seconds=0.0,
    )
    row, _ = runner.run_one(args, _Setup(small), "t", config)
    assert row["stopped_by"] == "outer_limit"
    assert row["decrease_eligible"] == 1 and row["decrease_checked"] == 1
    assert math.isfinite(row["decrease_violation"])
    from inexact_osqp import summarize

    text = {k: str(v) for k, v in row.items()}
    assert summarize.checks(text)["decrease"] == "passed"


def test_updates_outside_the_theorem_are_never_a_pass():
    """A stalled update with s beyond the theorem's range: not checked, not passed."""
    from inexact_osqp import summarize

    trace = drs.Trace(
        accepted_by=["stalled", "terminal"],
        e=[1.0, 0.0],
        p=[1.0, 1.0],
        zeta=[1.0, 0.0],
        steps=[1, 0],
        dist=[1.0, 100.0, 100.0],  # the distance grows: the theorem does not apply
    )
    result = checks.theory_checks(trace, 0.1, 1.6, 1, 1e-8, 0.5, 1.0, True)
    assert result["decrease_eligible"] == 1 and result["decrease_outside"] == 1
    assert result["decrease_checked"] == 0 and math.isnan(result["decrease_violation"])
    row = dict(
        group="sigma",
        converged="True",
        eps="1e-8",
        dual_residual="0",
        primal_residual="0",
        replay_identical="True",
        contraction="none",
        exact_tolerance="",
        **{k: str(v) for k, v in result.items()},
    )
    assert summarize.checks(row)["decrease"] == "unavailable"


def test_a_stalled_update_beyond_sigma_voids_the_outer_and_work_bounds():
    """The bounds assume every update met the relative test: none can pass here."""
    from inexact_osqp import summarize

    trace = drs.Trace(
        accepted_by=["relative", "stalled", "terminal"],
        e=[0.05, 0.2, 0.0],  # the stalled update achieved s = 0.2 > sigma = 0.1
        p=[1.0, 1.0, 1.0],
        e0=[1.0, 1.0, 1.0],
        zeta=[1.0, 0.5, 0.0],
        steps=[1, 1, 0],
        dist=[1.0, 0.9, 0.8, 0.8],
        residual=[1.0, 0.5, 1e-9],
    )
    result = checks.theory_checks(trace, 0.1, 1.6, 1, 1e-8, 0.5, 1.0, True)
    assert result["assumption_violations"] == 1
    assert math.isnan(result["outer_ratio"]) and math.isnan(result["total_ratio"])
    assert math.isnan(result["per_step_violations"])
    row = dict(
        group="sigma",
        converged="True",
        eps="1e-8",
        dual_residual="0",
        primal_residual="0",
        replay_identical="True",
        contraction="deterministic",
        exact_tolerance="",
        outer_iterations="3",
        **{k: str(v) for k, v in result.items()},
    )
    states = summarize.checks(row)
    assert states["outer"] == "unavailable" and states["work"] == "unavailable"
    assert "passed" not in (states["outer"], states["work"])


def test_an_instance_is_never_timed_in_two_environments(tmp_path, monkeypatch):
    """Resuming elsewhere is refused; --force reruns the whole seed in one place."""
    arguments = _tiny(tmp_path, "--groups", "exact", "sigma", "--sigmas", "0.1")
    directory = runner.main(arguments)
    runs_path = directory / "seed0" / "runs.csv"
    lines = runs_path.read_text().splitlines(keepends=True)
    runs_path.write_text("".join(lines[:-1]))  # one run still to do
    elsewhere = "node-b|cpu-b"
    monkeypatch.setattr(runner, "timing_environment", lambda: elsewhere)
    with pytest.raises(SystemExit, match="another environment"):
        runner.main(arguments)
    runner.main([*arguments, "--force"])
    rows = runner.read_tables(directory, "runs")
    assert {r["timing_environment"] for r in rows} == {elsewhere}
    (parameters,) = runner.read_tables(directory, "parameters")
    assert parameters["timing_environment"] == elsewhere


def test_no_time_ratio_across_timing_environments():
    from inexact_osqp import summarize
    from plots import inexact_osqp as figures

    rows = [
        _row("all_oracle", "all", True, 50, 1.0, timing_environment="A"),
        _row("exact", "exact", True, 200, 10.0, timing_environment="B"),
    ]
    entry = next(r for r in summarize.heuristic_rows(rows) if r["against"] == "exact")
    assert entry["inner_ratio"] == 0.25  # iterations do not depend on hardware
    assert entry["timing_excluded"] == 1
    assert "seconds_ratio" not in entry and "total_ratio" not in entry
    result = figures.outcomes(rows)
    assert result.mixed == 1 and result.ratios.get("all_oracle", []) == []
    assert result.converged["all_oracle"] == 1


def test_the_kkt_test_at_a_check_equals_the_full_residual(small):
    qp = small["qp"]
    rho, tau = 0.7, 1.3
    rng = np.random.default_rng(9)
    x, nu = rng.standard_normal(qp.n), rng.standard_normal(qp.mc)
    w_x, w_z = rng.standard_normal(qp.n), rng.standard_normal(qp.mc)
    c = drs.check(qp, x, nu, w_x, w_z, rho, tau)
    before = qp.products
    fast = drs.kkt_test(qp, c, rho)
    assert qp.products - before == 1  # one product with A'
    full = qp.kkt_residuals(x, c.nu + rho * c.primal)
    assert np.allclose(fast, full, rtol=1e-12, atol=1e-12)


def test_convergence_is_the_first_pass_of_the_common_test():
    """The review's case: the common target is met long before the terminal test."""
    import scipy.sparse as sp

    qp = LassoQP(sp.eye(2, format="csr"), np.array([1.0, 2.0]), 0.1)
    rho = tau = 100.0
    eps = 1e-5
    delta = heuristics.delta_for(rho, tau, eps, eps)
    trace = drs.solve(
        qp, "cg_schur", rho, tau, 1.6, 0.1, 1, delta, max_outer=2130, gate_eps=eps
    )
    # The KKT target held within 2,130 outer iterations: the run stops there,
    # converged, instead of over-solving to the rho-dependent terminal test.
    assert trace.converged and trace.accepted_by[-1] in ("kkt", "terminal")
    certificate = checks.certificate(qp, trace.x, trace.nu, trace.zbar, rho)
    assert certificate["dual_residual"] <= eps
    assert certificate["primal_residual"] <= eps
    assert trace.kkt_tests >= 1


def _review_qp():
    """The review's OSQP case: a 100 x 50 Gaussian design, scaled down by 10."""
    import scipy.sparse as sp

    rng = np.random.default_rng(6)
    D = rng.standard_normal((100, 50)) / 10.0
    b = rng.standard_normal(100)
    lam = 0.01 * np.abs(D.T @ b).max()
    return LassoQP(sp.csr_matrix(D), b, lam)


class _Bare:
    def __init__(self, qp):
        self.qp, self.reference = qp, {}


def test_osqp_stops_at_its_first_common_pass_up_to_the_cadence():
    qp = _review_qp()
    eps, cadence = 1e-6, 5
    config = dict(osqp="fixed", rho=0.1, tau=0.01, heuristic_seconds=0.0)
    args = runner.build_parser().parse_args(
        ["--eps", str(eps), "--kkt-every", str(cadence), "--time-limit", "60"]
    )
    options = runner.osqp_options(args, config)
    # The first iteration at which the uninterrupted trajectory passes.
    import osqp
    import scipy.sparse as sp

    P, q, A, lower, upper = qp.osqp_data()
    model = osqp.OSQP()
    model.setup(
        P=sp.triu(P, format="csc"),
        q=q,
        A=A,
        l=lower,
        u=upper,
        **dict(options, max_iter=1),
    )
    first = None
    for iteration in range(1, 20_000):
        result = model.solve(raise_error=False)
        if max(qp.kkt_residuals(result.x, result.y)) <= eps:
            first = iteration
            break
    assert first is not None
    row, _ = runner.run_osqp(args, _Bare(qp), config, dict(label="osqp_fixed"))
    assert row["converged"]
    assert row["outer_iterations"] == math.ceil(first / cadence) * cadence


def _osqp_model(qp, options):
    import osqp
    import scipy.sparse as sp

    P, q, A, lower, upper = qp.osqp_data()
    model = osqp.OSQP()
    model.setup(
        P=sp.triu(P, format="csc"),
        q=q,
        A=A,
        l=lower,
        u=upper,
        **dict(options, time_limit=1e6),
    )
    return model


def _lasso(seed, m, d, scale):
    import scipy.sparse as sp

    rng = np.random.default_rng(seed)
    D = rng.standard_normal((m, d)) / scale
    b = rng.standard_normal(m)
    return LassoQP(sp.csr_matrix(D), b, 0.01 * np.abs(D.T @ b).max())


@pytest.mark.parametrize("cadence", [1, 7, 20, 25, 50, 75, 100])
@pytest.mark.parametrize("interval", [0, 50])
def test_osqp_chunks_end_at_every_test_and_every_rho_step(cadence, interval):
    budget, done, ends = 600, 0, []
    while done < budget:
        size = runner.osqp_chunk(done, cadence, interval, budget - done)
        assert size >= 1 and (not interval or size <= interval)
        done += size
        ends.append(done)
    wanted = {k for k in range(1, budget + 1) if k % cadence == 0}
    if interval:
        wanted |= {k for k in range(1, budget + 1) if k % interval == 0}
    assert set(ends) == wanted | {budget}


def test_osqp_ignores_schedule_changes_after_setup():
    """Why ``run_osqp`` takes OSQP's ``rho`` step itself between chunks."""
    qp = _review_qp()
    options = dict(eps_abs=1e-8, eps_rel=0.0, check_termination=0, max_iter=300)
    model = _osqp_model(qp, options)
    model.update_settings(adaptive_rho_interval=25)
    assert model.settings.adaptive_rho_interval == 25  # the Python side only
    assert model._solver.get_settings().adaptive_rho_interval == 50
    changed = model.solve(raise_error=False)
    default = _osqp_model(qp, options).solve(raise_error=False)
    assert np.array_equal(changed.x, default.x)


def _uninterrupted(qp, options, iterations):
    model = _osqp_model(qp, dict(options, max_iter=iterations))
    return model, model.solve(raise_error=False)


def test_chunked_default_osqp_is_one_uninterrupted_call():
    """OSQP's own adaptive-rho schedule (every 50 iterations) survives chunks."""
    qp = _review_qp()
    args = runner.build_parser().parse_args([])
    options = runner.osqp_options(args, dict(osqp="default"))
    assert "adaptive_rho_interval" not in options  # OSQP's default schedule
    cadence = args.kkt_every
    model = _osqp_model(qp, options)
    live = model._solver.get_settings()
    assert (live.adaptive_rho, live.adaptive_rho_interval) == (1, 50)
    steps = 0
    for k in range(1, 13):
        model.update_settings(max_iter=cadence)
        result = model.solve(raise_error=False)
        if k * cadence % 50 == 0:
            steps += runner.osqp_adapt(model, result.info.rho_estimate)
    whole_model, whole = _uninterrupted(qp, options, 12 * cadence)
    assert whole.info.rho_updates >= 1  # the schedule matters here
    assert np.array_equal(result.x, whole.x) and np.array_equal(result.y, whole.y)
    assert result.info.rho_updates == 0 and steps == whole.info.rho_updates
    rho = model._solver.get_settings().rho
    assert rho == whole_model._solver.get_settings().rho


@pytest.mark.parametrize("cadence", [25, 20, 75])
def test_osqp_row_stops_where_osqps_uninterrupted_call_first_passes(cadence):
    """At any cadence, with OSQP's rho steps inside and between chunks."""
    qp, eps = _review_qp(), 1e-8
    args = runner.build_parser().parse_args(
        ["--eps", str(eps), "--time-limit", "60", "--kkt-every", str(cadence)]
    )
    options = runner.osqp_options(args, dict(osqp="default"))
    first = None
    for k in range(1, 60):
        _, result = _uninterrupted(qp, options, k * cadence)
        if max(qp.kkt_residuals(result.x, result.y)) <= eps:
            first = k * cadence
            break
    assert first is not None and result.info.rho_updates >= 1
    config = dict(osqp="default", heuristic_seconds=0.0)
    row, _ = runner.run_osqp(args, _Bare(qp), config, dict(label="osqp"))
    assert row["converged"] and row["outer_iterations"] == first
    # The same iterate as the uninterrupted call's, adaptations included.
    assert (row["dual_residual"], row["primal_residual"]) == qp.kkt_residuals(
        result.x, result.y
    )
    assert row["osqp_rho_updates"] >= 1 and row["osqp_own_stop"] == ""


def test_the_deadline_holds_after_a_rho_step(monkeypatch):
    """A refactorization between chunks that spends the budget ends the run."""
    qp = _review_qp()
    now = [0.0]
    monkeypatch.setattr(runner.time, "perf_counter", lambda: now[0])
    real = runner.osqp_adapt

    def slow(model, estimate):
        now[0] += 100.0  # longer than the whole budget
        return real(model, estimate)

    monkeypatch.setattr(runner, "osqp_adapt", slow)
    args = runner.build_parser().parse_args(["--eps", "1e-8", "--time-limit", "60"])
    config = dict(osqp="default", heuristic_seconds=0.0)
    row, _ = runner.run_osqp(args, _Bare(qp), config, dict(label="osqp"))
    # The first step is at OSQP's 50th iteration; no chunk runs after it.
    assert row["stopped_by"] == "time_limit" and not row["converged"]
    assert row["outer_iterations"] == 50 and row["seconds"] >= 60


def test_a_rho_step_is_not_charged_twice_against_osqps_limit(monkeypatch):
    """OSQP charges the refactorization since its last call to the next call.

    After each step that changes ``rho``, a fake clock leaves three quarters
    of that step's own (real) time in the budget: more than the step left of
    it before, less than all.  Charged twice, the next call would stop at
    once on OSQP's own time limit; charged once, the run goes on.
    """
    qp = _lasso(2, 800, 400, 1.0)
    now = [0.0]
    monkeypatch.setattr(runner.time, "perf_counter", lambda: now[0])
    real, steps = runner.osqp_adapt, []

    def costly(model, estimate):
        changed = real(model, estimate)
        if changed:
            spent = float(model._solver.info.update_time)
            assert spent > 0.0
            steps.append(spent)
            now[0] = 60.0 - 0.75 * spent
        return changed

    monkeypatch.setattr(runner, "osqp_adapt", costly)
    args = runner.build_parser().parse_args(["--eps", "1e-6", "--time-limit", "60"])
    config = dict(osqp="default", heuristic_seconds=0.0)
    row, _ = runner.run_osqp(args, _Bare(qp), config, dict(label="osqp"))
    assert steps, "no rho step changed rho: the test needs one"
    assert row["converged"], row["stopped_by"]


def test_untouched_osqp_converging_at_its_own_stop_is_osqps_own_call():
    qp, eps = _review_qp(), 1e-8
    args = runner.build_parser().parse_args(["--eps", str(eps), "--time-limit", "60"])
    options = runner.osqp_options(args, dict(osqp="untouched"))
    # Nothing of OSQP's own iteration or stopping rule is overridden.
    assert set(options) == {"eps_abs", "eps_rel", "max_iter", "time_limit", "verbose"}
    model = _osqp_model(qp, options)
    own = model.solve(raise_error=False)
    assert own.info.status == "solved"
    assert max(qp.kkt_residuals(own.x, own.y)) <= eps
    config = dict(osqp="untouched", heuristic_seconds=0.0)
    row, _ = runner.run_osqp(args, _Bare(qp), config, dict(label="osqp_untouched"))
    assert row["converged"] and row["osqp_rounds"] == 1
    assert row["outer_iterations"] == row["osqp_own_stop"] == own.info.iter
    assert (row["dual_residual"], row["primal_residual"]) == qp.kkt_residuals(
        own.x, own.y
    )
    assert row["osqp_rho_updates"] == own.info.rho_updates
    assert row["rho"] == model._solver.get_settings().rho


@pytest.mark.parametrize("cadence", [25, 20, 75])
def test_untouched_osqp_resumes_as_one_more_call_when_its_stop_fails(cadence):
    """OSQP's own infinity-norm stop at eps = 1e-11 misses the common test."""
    qp, eps = _lasso(2, 200, 100, 1.0), 1e-11
    args = runner.build_parser().parse_args(
        ["--eps", str(eps), "--time-limit", "60", "--kkt-every", str(cadence)]
    )
    options = runner.osqp_options(args, dict(osqp="untouched"))
    model = _osqp_model(qp, options)
    own = model.solve(raise_error=False)
    assert own.info.status == "solved"
    assert max(qp.kkt_residuals(own.x, own.y)) > eps
    # The reference: OSQP's own call, then one more call from its iterate
    # with its own test off, of k * cadence iterations; the first k that
    # passes the common test.
    first = None
    for k in range(1, 40):
        model = _osqp_model(qp, options)
        model.solve(raise_error=False)
        model.update_settings(check_termination=0, max_iter=k * cadence)
        result = model.solve(raise_error=False)
        if max(qp.kkt_residuals(result.x, result.y)) <= eps:
            first = k
            break
    assert first is not None
    # The resumed call adapts rho on the way (every 50 of its iterations).
    assert first * cadence > 50 and result.info.rho_updates > own.info.rho_updates
    config = dict(osqp="untouched", heuristic_seconds=0.0)
    row, _ = runner.run_osqp(args, _Bare(qp), config, dict(label="osqp_untouched"))
    assert row["converged"] and row["osqp_own_stop"] == own.info.iter
    assert row["outer_iterations"] == own.info.iter + first * cadence
    # OSQP's own call, then a call per chunk: to each test and each rho step.
    done, chunks = 0, 0
    while done < first * cadence:
        done += runner.osqp_chunk(done, cadence, 50, first * cadence - done)
        chunks += 1
    assert row["osqp_rounds"] == 1 + chunks
    assert (row["dual_residual"], row["primal_residual"]) == qp.kkt_residuals(
        result.x, result.y
    )


def test_inexact_runs_stop_within_the_cadence_of_their_first_pass(small):
    qp = small["qp"]
    rho, tau, eps = 1.0, 0.5, 1e-8
    delta = heuristics.delta_for(rho, tau, eps, eps)

    def solve(every):
        return drs.solve(
            qp, "cg_schur", rho, tau, 1.6, 0.1, 1, delta, gate_eps=eps, kkt_every=every
        )

    every_pair, cadence = solve(1), solve(5)
    assert every_pair.converged and cadence.converged
    first = len(every_pair.steps)
    assert first <= len(cadence.steps) < first + 5
    assert cadence.kkt_tests < every_pair.kkt_tests


@pytest.mark.parametrize("stride", [1, 20])
def test_inner_budgets_are_never_exceeded(small, stride):
    """Converging on the last permitted step counts; one step less does not."""
    qp = small["qp"]
    rho, tau, eps = 1.0, 0.5, 1e-8
    delta = heuristics.delta_for(rho, tau, eps, eps)

    def solve(**budget):
        return drs.solve(
            qp, "cg_schur", rho, tau, 1.6, 0.1, stride, delta, gate_eps=eps, **budget
        )

    free = solve()
    assert free.converged
    needed = free.inner_steps
    exact = solve(max_inner=needed)
    assert exact.converged and exact.inner_steps == needed
    short = solve(max_inner=needed - 1)
    assert short.inner_steps <= needed - 1
    if stride == 1:
        # Step by step, one step less cannot reach the same check.
        assert not short.converged and short.stopped_by == "inner_limit"
    else:
        # A cut-short last stride may pass earlier, within the smaller budget.
        assert short.converged or short.stopped_by == "inner_limit"
    # A stride larger than what is left is cut to the budget.
    tiny = solve(max_inner=2)
    assert tiny.inner_steps <= 2 and not tiny.converged
    per_outer = solve(max_inner_per_outer=1)
    assert max(per_outer.steps) <= 1


def test_osqp_respects_an_outer_budget_below_the_cadence():
    qp = _review_qp()
    config = dict(osqp="fixed", rho=0.1, tau=0.01, heuristic_seconds=0.0)
    args = runner.build_parser().parse_args(
        ["--eps", "1e-6", "--max-outer", "10", "--time-limit", "60"]
    )
    assert args.kkt_every > 10
    row, _ = runner.run_osqp(args, _Bare(qp), config, dict(label="osqp_fixed"))
    assert row["outer_iterations"] <= 10
    if not row["converged"]:
        assert row["stopped_by"] == "outer_limit"


def test_non_positive_budgets_are_refused(tmp_path):
    for flag in ("--max-outer", "--max-inner", "--kkt-every"):
        with pytest.raises(SystemExit, match="must be positive"):
            runner.main(_tiny(tmp_path, flag, "0"))


@pytest.mark.parametrize("stride", [1, 10_000])
def test_the_deadline_holds_inside_a_stride(small, monkeypatch, stride):
    """Each inner step costs 1 ms of a fake clock; the budget is 10 ms."""
    now = [0.0]
    monkeypatch.setattr(drs.time, "perf_counter", lambda: now[0])
    _with(monkeypatch, advance=0.001, clock=now)
    trace = drs.solve(
        small["qp"],
        "gmres_kkt",
        1.0,
        0.5,
        1.6,
        1e-12,  # sigma: the relative test does not accept early
        stride,
        1e-14,
        time_limit=0.01,
        restart=2,
        gate_eps=1e-14,
    )
    assert trace.stopped_by == "time_limit" and not trace.converged
    # About ten steps fit in the budget, whatever the stride.
    assert trace.inner_steps <= 11
    assert trace.seconds <= 0.01 + 0.001 + 1e-12
