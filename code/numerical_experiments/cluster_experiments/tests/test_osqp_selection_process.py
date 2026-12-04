"""The figure of the selection as a process (``plots.osqp_selection_process``)."""

from __future__ import annotations

import csv
import json

import pytest

from plots import osqp_selection_process as figure

SETTINGS = dict(
    apriori_rho=1.0,
    apriori_tau=1.0,
    apriori_sigma=0.1,
    apriori_stride=1,
    pilot_eps=0.01,
    calibration_repetitions=30,
    eps=1e-8,
)


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _results(directory, seconds, hosts=("a",), settings=SETTINGS):
    """A results directory with one study; ``seconds`` per instance: the steps."""
    rows = []
    for seed, (norm, pilot, calibration, rule) in enumerate(seconds):
        selection = norm + pilot + calibration + rule
        rows.append(
            dict(
                study="full_cg_schur",
                solver="cg_schur",
                rows=100,
                cols=50,
                seed=seed,
                problem=1.0,
                variant="baseline",
                status="ok",
                norm_seconds=norm,
                pilot_seconds=pilot,
                calibration_seconds=calibration,
                rule_seconds=rule,
                selection_seconds=selection,
                selection_ratio=selection / 4.0,
                timing_environment=hosts[seed % len(hosts)],
            )
        )
    # Rows the figure must ignore: another variant and another problem.
    rows.append(dict(rows[0], variant="combined", norm_seconds=100.0))
    rows.append(dict(rows[0], problem=3.0, norm_seconds=100.0))
    _write(directory / "ablation.csv", rows)
    step = dict(study="full_cg_schur", problem=1.0, median_products="", median_outer="")
    _write(
        directory / "steps.csv",
        [
            dict(step, kind="norm", name="arpack", median_products=1203.0),
            dict(step, kind="pilot", name="standard", median_outer=36.0),
        ],
    )
    (directory / "full_cg_schur").mkdir()
    (directory / "full_cg_schur" / "settings.json").write_text(json.dumps(settings))
    return directory


def test_percentages_add_up_to_one_hundred():
    shares = dict(norm=0.417, pilot=0.224, calibration=0.358, rule=0.001)
    # 41.7, 22.4, 35.8, 0.1: the floors add to 98, and the two points left go
    # to the largest remainders (0.8 and 0.7).  Plain rounding gives the same
    # here; with 41.5, 22.5, 35.5, 0.5 it would give 102.
    assert figure._percentages(shares) == dict(
        norm=42, pilot=22, calibration=36, rule=0
    )
    even = dict(norm=0.415, pilot=0.225, calibration=0.355, rule=0.005)
    assert sum(figure._percentages(even).values()) == 100


def test_shares_are_medians_over_the_instances_scaled_to_one(tmp_path):
    directory = _results(
        tmp_path, [(2.0, 1.0, 1.0, 0.0), (1.0, 1.0, 2.0, 0.0), (1.0, 2.0, 1.0, 0.0)]
    )
    (study,) = figure.load(directory)
    # Each step is a quarter of two instances and a half of one: median 1/4,
    # so the medians add to 3/4 and are scaled to thirds.
    assert study["shares"]["norm"] == pytest.approx(1 / 3)
    assert study["shares"]["pilot"] == pytest.approx(1 / 3)
    assert study["shares"]["calibration"] == pytest.approx(1 / 3)
    assert study["shares"]["rule"] == 0.0
    assert sum(study["shares"].values()) == pytest.approx(1.0)
    assert study["instances"] == 3 and study["hosts"] == 1
    assert study["seconds"] == pytest.approx(4.0)
    assert study["runs"] == pytest.approx(1.0)
    assert study["products"] == 1203.0 and study["outer"] == 36.0


def test_the_rule_is_reported_at_its_largest(tmp_path):
    directory = _results(tmp_path, [(1.0, 1.0, 1.0, 0.03), (1.0, 1.0, 1.0, 0.01)])
    (study,) = figure.load(directory)
    assert study["rule_seconds"] == pytest.approx(0.03)
    assert study["rule_share"] == pytest.approx(0.03 / 3.03)
    assert "at most 0.03 s" in figure.footer([("here", [study])])


def test_the_figure_is_written_for_one_and_for_two_directories(tmp_path):
    one = _results(tmp_path / "one", [(2.0, 1.0, 1.5, 0.01)])
    two = _results(tmp_path / "two", [(1.0, 1.0, 2.5, 0.01)] * 2, hosts=("a", "b"))
    written = figure.main(["--results-dir", str(one)])
    assert [p.name for p in written] == [
        "selection_process.png",
        "selection_process.pdf",
    ]
    assert all(p.parent == one and p.stat().st_size > 0 for p in written)
    both = figure.main(
        [
            "--results-dir",
            str(one),
            str(two),
            "--label",
            "Workstation",
            "Cluster",
            "--output",
            str(tmp_path / "both"),
        ]
    )
    assert [p.name for p in both] == ["both.png", "both.pdf"]
    # Seconds are stated only where every instance was timed on one host.
    assert figure.load(one)[0]["hosts"] == 1 and figure.load(two)[0]["hosts"] == 2


def test_directories_with_other_settings_are_refused(tmp_path):
    one = _results(tmp_path / "one", [(2.0, 1.0, 1.5, 0.01)])
    two = _results(
        tmp_path / "two",
        [(2.0, 1.0, 1.5, 0.01)],
        settings=dict(SETTINGS, pilot_eps=1.0),
    )
    with pytest.raises(SystemExit, match="differ in a setting"):
        figure.main(["--results-dir", str(one), str(two)])
    with pytest.raises(SystemExit):
        figure.main(["--results-dir", str(one), str(two), "--label", "only one"])


def test_a_missing_table_names_the_summary(tmp_path):
    with pytest.raises(SystemExit, match="osqp_ablation.summarize"):
        figure.load(tmp_path)
