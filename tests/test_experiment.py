import numpy as np
import pytest

from conformal import experiment, scores
from conformal.evaluate import SPLITS, read_csv
from conformal.train import RESULTS


def fake(number=10000, sharpness=2.0, seed=0):
    rng = np.random.default_rng(seed)
    probs = scores.probabilities(rng.normal(0, sharpness, (number, 10)))
    labels = np.minimum((probs.cumsum(axis=1) < rng.random((number, 1))).sum(axis=1), 9)
    return probs, labels


def test_every_method_covers_when_nothing_is_shifted():
    probs, labels = fake()
    weights = np.ones(len(labels))
    raps = {"penalty": 0.1, "k_reg": 1}
    rows = experiment.compare_methods(probs, probs, weights, weights, labels, raps, splits=20)
    assert len(rows) == 3 * (2 + len(experiment.FEW_LABELS))
    for row in rows:
        assert row["coverage"] == pytest.approx(0.9, abs=0.03)
    by_key = {(r["method"], r["labels"], r["score"]): r for r in rows}
    for score in scores.SCORES:
        assert by_key["weighted", 0, score]["coverage"] == by_key["none", 0, score]["coverage"]


def test_streams_report_the_loss_and_the_repair():
    probs, labels = fake()
    rng = np.random.default_rng(1)
    worse = {s: probs for s in experiment.SEVERITIES}
    for s in range(1, 6):
        worse[s] = probs[:, rng.permutation(10)]  # predictions that no longer fit the labels
    raps = {"penalty": 0.1, "k_reg": 1}
    rows, curves = experiment.compare_streams(worse, labels, raps, 2, 5000, gammas=(0.005,))
    found = {(r["stream"], r["method"], r["score"]): r for r in rows}
    assert found["sudden", "none", "lac"]["coverage_after_half"] < 0.6
    assert found["sudden", "aci", "lac"]["coverage"] == pytest.approx(0.9, abs=0.01)
    assert found["sudden", "none", "lac"]["recovery"] == "never"
    assert curves[0]["image"] == experiment.WINDOW


def test_class_shares_follow_the_order_and_the_ratio():
    order = np.random.default_rng(0).permutation(10)
    shares = experiment.class_shares(order, 20)
    assert shares.sum() == pytest.approx(1)
    assert shares[order[0]] / shares[order[-1]] == pytest.approx(20)
    assert np.all(np.diff(shares[order]) < 0)
    assert experiment.class_shares(order, 1) == pytest.approx(np.full(10, 0.1))


def test_a_draw_restricts_the_tested_and_labelled_images():
    probs, labels = fake()
    weights = np.ones(len(labels))
    raps = {"penalty": 0.1, "k_reg": 1}

    def draw(part, seed):
        return part[labels[part] == 0]

    rows = experiment.compare_methods(probs, probs, weights, weights, labels, raps, 3, draw)
    for row in rows:
        assert row["worst_class_coverage"] == pytest.approx(row["coverage"])


def test_shift_results_agree_with_the_clean_results_without_a_shift():
    clean = read_csv(RESULTS / "clean" / "splits.csv")
    rows = read_csv(RESULTS / "shift" / "clean" / "fashion.csv")
    for row in rows:
        if (row["adapted"], row["method"]) != ("0", "none"):
            continue
        values = [
            float(r["coverage"])
            for r in clean
            if (r["dataset"], r["model"], r["score"]) == ("fashion", row["model"], row["score"])
        ]
        assert len(values) == SPLITS
        assert float(row["coverage"]) == pytest.approx(np.mean(values), abs=1e-3)
