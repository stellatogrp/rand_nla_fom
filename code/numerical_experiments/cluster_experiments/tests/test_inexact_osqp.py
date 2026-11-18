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
        qp, solver, rho, tau, theta, sigma, 2, delta, rank=8, diagnostics=diagnostics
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
    assert certificate["h_residual"] <= eps and certificate["primal_residual"] <= eps
    assert certificate["objective_error"] < 1e-7
    alpha, c0 = solvers.constants(qp, solver, rho, tau)
    result = checks.theory_checks(
        trace, sigma, theta, 2, delta, alpha, c0, relative=solver != "nystrom_schur"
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
        assert row["decrease_ok"] == n and row["outer_ok"] == n and row["work_ok"] == n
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


def test_campaign_v1_task_list():
    """Every line parses; the seeds of a study share its settings; one seed each."""
    lines = (ROOT / "inexact_osqp_v1" / "studies.txt").read_text().splitlines()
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
    assert json.loads((ROOT / "inexact_osqp_v1" / "random.json").read_text()) == (
        json.loads((ROOT / "studies_v2" / "random.json").read_text())
    )
