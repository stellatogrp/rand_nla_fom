"""The figure of the options' effects (``plots.osqp_ablation_effects``)."""

from __future__ import annotations

import csv
import json

import pytest

from plots import osqp_ablation_effects as figure
from plots.osqp_selection_process import _power

SETTINGS = dict(
    pilot_eps=0.01,
    loose_pilot_eps=1.0,
    calibration_repetitions=30,
    short_calibration=[5, 3],
    norm_tolerance=0.1,
    norm_inflation=1.05,
    propack_maxiter=1000,
    lambda_ratio=0.01,
)
MAIN = [row["variant"] for row in figure.options(SETTINGS)]


def _row(seed, problem, variant, parts, reference_total):
    norm, pilot, calibration, run = parts
    total = norm + pilot + calibration + run
    return dict(
        study="full_cg_schur",
        solver="cg_schur",
        rows=100,
        cols=50,
        seed=seed,
        problem=problem,
        variant=variant,
        status="ok",
        timing_environment="a",
        norm_ratio=norm,
        pilot_ratio=pilot,
        calibration_ratio=calibration,
        run_ratio=run,
        total_ratio=total,
        total_vs_baseline="" if reference_total is None else total / reference_total,
    )


def _results(directory, factors=(3.0,), settings=SETTINGS, seeds=2):
    rows = []
    for seed in range(seeds):
        for index, variant in enumerate(MAIN):
            parts = (0.6 - 0.05 * index, 0.3, 0.5, 0.75)
            rows.append(_row(seed, 1.0, variant, parts, 2.15))
        for factor in factors:
            rows.append(_row(seed, factor, "apriori", (0.0, 0.0, 0.0, 1.0), None))
            rows.append(_row(seed, factor, "path_fresh", (0.6, 0.3, 0.5, 0.7), 2.1))
            rows.append(
                _row(seed, factor, "path_reuse_setup", (0.0, 0.3, 0.0, 0.7), 2.1)
            )
            rows.append(
                _row(seed, factor, "path_reuse_all", (0.0, 0.0, 0.0, 0.66), 2.1)
            )
    rows.append(dict(rows[0], variant="norm_propack", status="norm failed"))
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "ablation.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (directory / "full_cg_schur").mkdir()
    (directory / "full_cg_schur" / "settings.json").write_text(json.dumps(settings))
    return directory


def test_the_rows_are_the_variants_of_the_runner_with_its_settings():
    from osqp_ablation import run as runner

    assert MAIN == [v.label for v in runner.VARIANTS]
    assert [r[0] for r in figure.PATH_ROWS] == [
        v for v in runner.PATH_VARIANTS if v != "apriori"
    ]
    text = {row["variant"]: row["text"] for row in figure.options(SETTINGS)}
    assert text["calibration_short"].startswith("5 samples of 3 inner iterations")
    assert text["norm_loose"] == "Lanczos to tolerance 0.1, inflated by 5%"
    assert text["pilot_loose"] == "stopped at 1 instead of $10^{-2}$"
    assert text["norm_propack"].endswith("iteration limit 1,000")
    other = figure.options(dict(SETTINGS, short_calibration=[7, 2]))
    assert other[1]["text"].startswith("7 samples of 2 inner iterations")


def test_the_header_of_option_6_states_lambda_from_the_settings():
    lines = figure.path_header(0.01, [10.0, 3.0, 0.3])
    assert "LASSO's regularization weight" in lines[0]
    assert lines[1].startswith("minimize ") and r"\lambda\,\|\beta\|_1" in lines[1]
    assert r"$\lambda = 0.01\,\|D^T b\|_\infty$ (1% of the value" in lines[2]
    assert lines[3].endswith("multiplied by 10, 3, and 0.3;")
    assert lines[4].endswith("reused from the problem above.")
    other = figure.path_header(0.05, [3.0, 0.3])
    assert r"$\lambda = 0.05\," in other[2] and "(5% of the value" in other[2]
    assert other[3].endswith("multiplied by 3 and 0.3;")
    assert figure.path_header(0.01, [3.0])[3].endswith("multiplied by 3;")


def test_the_header_of_option_6_needs_one_lambda_ratio(tmp_path):
    directory = _results(tmp_path)
    other = directory / "full_gmres_kkt"
    other.mkdir()
    (other / "settings.json").write_text(json.dumps(dict(SETTINGS, lambda_ratio=0.1)))
    table = directory / "ablation.csv"
    with table.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    more = [dict(r, study="full_gmres_kkt", solver="gmres_kkt") for r in rows]
    with table.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows + more)
    with pytest.raises(SystemExit, match="differ in a setting"):
        figure.main(["--results-dir", str(directory)])


def test_powers_of_ten_and_other_tolerances():
    assert _power(1e-8) == "$10^{-8}$"
    assert _power(0.01) == "$10^{-2}$"
    assert _power(1.0) == "1"
    assert _power(0.012) == "0.012"
    assert _power(0.5) == "0.5"


def test_the_change_is_the_median_ratio_as_a_signed_percentage():
    rows = [dict(total_vs_baseline=v) for v in (0.70, 0.74, 0.80)]
    assert figure.change(rows) == "\N{MINUS SIGN}26%"
    assert figure.change([dict(total_vs_baseline=1.3)]) == "+30%"
    assert figure.change([dict(total_vs_baseline=1.001)]) == "0%"
    assert figure.change([dict(total_vs_baseline="")]) == ""


def test_only_finished_variants_are_loaded(tmp_path):
    (study,) = figure.load(_results(tmp_path))
    assert study["solver"] == "cg_schur"
    assert all(r["status"] == "ok" for r in study["rows"])
    assert len(study["rows"]) == 2 * (len(MAIN) + 4)
    assert "2 instances per inner solver, timed on one host" in figure.footer([study])
    assert [row["variant"] for row in figure.shown([study])] == MAIN


def test_a_variant_the_campaign_did_not_run_has_no_row(tmp_path):
    """A campaign without the last variant (studies_v4_ablation) draws the others."""
    directory = _results(tmp_path)
    table = directory / "ablation.csv"
    with table.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    kept = [r for r in rows if r["variant"] != "combined_warm"]
    assert len(kept) < len(rows)
    with table.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(kept)
    studies = figure.load(directory)
    assert [row["variant"] for row in figure.shown(studies)] == MAIN[:-1]
    # A variant that ran and failed everywhere keeps its row.
    assert "norm_propack" in studies[0]["variants"]
    written = figure.main(["--results-dir", str(directory)])
    assert all(p.stat().st_size > 0 for p in written)


def test_the_figure_is_written_with_and_without_other_problems(tmp_path):
    written = figure.main(["--results-dir", str(_results(tmp_path / "path"))])
    assert [p.name for p in written] == [
        "ablation_effects.png",
        "ablation_effects.pdf",
    ]
    assert all(p.stat().st_size > 0 for p in written)
    alone = _results(tmp_path / "alone", factors=(), seeds=1)
    written = figure.main(
        ["--results-dir", str(alone), "--output", str(tmp_path / "one")]
    )
    assert [p.name for p in written] == ["one.png", "one.pdf"]


def test_a_missing_table_names_the_summary(tmp_path):
    with pytest.raises(SystemExit, match="osqp_ablation.summarize"):
        figure.load(tmp_path)
