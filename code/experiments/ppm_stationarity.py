"""Compare warm-started PPM and constant-step GD on f(x,y) = (m x² + y²)/2.

Run from code/ with uv run python -m experiments.ppm_stationarity.
Both examples have L = 1. The tuned steps attain the smallest possible
number of gradient evaluations among all positive constant GD steps.

For the cancellation example put H = diag(m,1), h = 2γ/(γ+2).
The candidate y = (I-hH)x₀ is accepted at centers xⱼ = x₀-jγHy for
j = 0, 1, 2. The ratios ‖y-xⱼ₊₁‖/‖y-xⱼ‖ are approximately 0.630, 0.426,
0.603 and 3.145, so j = 3 requires a second inner step. Its result is

    y - 2/(γ+2) (y-x₃+γHy) = [I - (4h+h²/2)H + 4h²H²] x₀.

Here h = (4+√2)/7, so 4h² = 1/m and 4h+h²/2 = 1+1/m.
The polynomial factors as (I-H)(I-H/m), which vanishes exactly.
"""

from math import sqrt
from types import SimpleNamespace

import numpy as np

from numerical_experiments.ppm import gradient_descent, inexact_ppm

from ._cli import base_parser
from ._paths import RESULTS, study_dir
from ._results import write_rows


def compare(name, m, start, gamma, sigma, delta, tuned_step):
    hessian = np.array([m, 1.0])
    problem = SimpleNamespace(n=2, gradient=lambda point: hessian * point)
    x0 = np.array(start)
    ppm = inexact_ppm(problem, gamma, 1.0, sigma, b=1, delta=delta, w0=x0)
    tuned = gradient_descent(problem, 1.0, delta, w0=x0, stepsize_ratio=tuned_step)
    plain = gradient_descent(problem, 1.0, delta, w0=x0)

    # After j GD updates, the gradient components are g_i(0)(1-step*λ_i)^j.
    # For any step <= tuned_step the first component rules out an earlier
    # stop. For any larger step the second component does the same.
    j = tuned.iteration[-1] - 1
    assert 0 < 1 - m * tuned_step < 1 and 0 < tuned_step - 1 < 1
    assert abs(m * x0[0]) * (1 - m * tuned_step) ** j > delta
    assert abs(x0[1]) * (tuned_step - 1) ** j > delta
    assert ppm.gradient_evaluations < tuned.gradient_evaluations

    for method, trace in [("PPM", ppm), ("GD tuned", tuned), ("GD 1/L", plain)]:
        assert trace.converged and trace.z_norm[-1] <= delta
        assert trace.gradient_evaluations == 1 + sum(trace.inner)
        yield dict(
            example=name,
            method=method,
            m=m,
            x0=x0[0],
            y0=x0[1],
            delta=delta,
            gamma=gamma if trace is ppm else None,
            sigma=sigma if trace is ppm else None,
            step=2 / (gamma + 2) if trace is ppm else trace.gamma,
            steps_per_solve=" ".join(map(str, trace.inner)) if trace is ppm else None,
            gradient_steps=sum(trace.inner),
            gradient_evaluations=trace.gradient_evaluations,
            gradient_norm=trace.z_norm[-1],
        )


def main():
    args = base_parser(__doc__).parse_args()
    rows = [
        *compare("rational", 13 / 30, (30 / 13, 1), 8 / 3, 24 / 25, 1e-3, 60 / 43),
        *compare(
            "cancellation",
            (9 - 4 * sqrt(2)) / 8,
            (1, 8),
            (6 + 2 * sqrt(2)) / 7,
            3 / 4,
            1e-6,
            34 / 25,
        ),
    ]
    path = study_dir("ppm_stationarity", args.results_dir) / RESULTS
    write_rows(path, rows)
    print(path)


if __name__ == "__main__":
    main()
