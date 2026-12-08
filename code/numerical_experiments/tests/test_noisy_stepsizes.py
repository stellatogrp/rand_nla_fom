"""The exact proximal step and the trial runner of ``noisy_stepsizes``."""

from __future__ import annotations

import numpy as np
import pytest

from numerical_experiments.noisy_stepsizes import proximal_step, run_trial, stepsize
from numerical_experiments.problems import make_huber


@pytest.mark.parametrize("h_times_L", [1e-3, 1.0, 50.0])
def test_proximal_step_is_exact(h_times_L):
    problem = make_huber(3, n=20, m=40)
    L = float(np.linalg.norm(problem.A, 2) ** 2)
    h = h_times_L / L
    v = np.random.default_rng(1).standard_normal(problem.n)
    y = proximal_step(problem, v, h)
    # Optimality of argmin f(y) + ||y - v||^2 / (2h): h grad f(y) + y - v = 0.
    assert np.linalg.norm(h * problem.gradient(y) + y - v) <= 1e-11 * (
        1 + np.linalg.norm(v)
    )


def test_noise_free_trials_agree_and_descend():
    problem = make_huber(3, n=20, m=40)
    L = float(np.linalg.norm(problem.A, 2) ** 2)
    x_star = np.zeros(problem.n)
    for _ in range(20):
        x_star = proximal_step(problem, x_star, 1e8 / L)
    f_star = problem.objective(x_star)
    instance = dict(
        seed=3, n=20, m=40, threshold=0.5, h=1.0 / L, f_star=f_star,
        f0_gap=problem.objective(np.zeros(problem.n)) - f_star,
    )  # fmt: skip
    _, _, _, _, first = run_trial((instance, "constant", 0.0, 0, 30))
    _, _, _, _, second = run_trial((instance, "constant", 0.0, 1, 30))
    # Without noise the relative model is the constant one.
    _, _, _, _, relative = run_trial((instance, "relative", 0.0, 2, 30))
    for method in ("gd", "ppm"):
        gaps = first[method]
        assert gaps.shape == (31,) and gaps[0] == 1.0
        np.testing.assert_array_equal(gaps, second[method])
        np.testing.assert_array_equal(gaps, relative[method])
        # Both methods are descent methods at the stepsize 1/L.
        assert np.all(np.diff(gaps) <= 1e-14)


def test_relative_noise_scales_with_the_gradient():
    assert stepsize("relative", 1.0, 0.5, 2.0, 3.0) == 4.0
    assert stepsize("relative", 1.0, 0.5, -2.0, 3.0) == 0.0
    assert stepsize("constant", 2.0, 0.5, 1.0, 3.0) == 3.0
