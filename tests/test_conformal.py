import numpy as np
import pytest
from scipy.stats import chisquare

from conformal import calibration, scores

ALPHA = 0.1


def synthetic(rng, number, classes=10):
    """Exchangeable data whose labels follow other probabilities than the model reports."""
    logits = rng.normal(0, 2, (number, classes))
    truth = scores.probabilities(logits, 1.7)
    labels = (truth.cumsum(axis=1) < rng.random((number, 1))).sum(axis=1)
    return scores.probabilities(logits), np.minimum(labels, classes - 1)


@pytest.mark.parametrize("name", scores.SCORES)
def test_coverage_follows_the_beta_binomial_distribution(name):
    rng = np.random.default_rng(0)
    number, test_size, trials = 99, 200, 2000
    covered = np.empty(trials, dtype=int)
    for trial in range(trials):
        probs, labels = synthetic(rng, number + test_size)
        values = scores.score(name, probs, rng.random(len(labels)), penalty=0.05, k_reg=2)
        true = values[np.arange(len(labels)), labels]
        covered[trial] = (true[number:] <= calibration.threshold(true[:number], ALPHA)).sum()

    expected = calibration.coverage_distribution(number, test_size, ALPHA)
    assert covered.mean() / test_size == pytest.approx(expected.mean() / test_size, abs=0.003)
    assert covered.std() == pytest.approx(expected.std(), rel=0.07)
    edges = np.unique(expected.ppf(np.linspace(0.1, 0.9, 9)))
    observed = np.bincount(np.searchsorted(edges, covered), minlength=len(edges) + 1)
    share = np.diff(np.concatenate([[0], expected.cdf(edges), [1]]))
    assert chisquare(observed, share * trials).pvalue > 0.001


def test_threshold_takes_the_corrected_quantile():
    values = np.arange(1, 20, dtype=float)
    assert calibration.threshold(values, 0.1) == 18
    assert calibration.threshold(values[::-1], 0.5) == 10


def test_threshold_is_infinite_with_too_few_images():
    assert calibration.threshold(np.zeros(8), 0.1) == np.inf
    assert calibration.threshold(np.zeros(9), 0.1) == 0


@pytest.mark.parametrize("name", scores.SCORES)
def test_sets_are_nested(name):
    rng = np.random.default_rng(1)
    probs, labels = synthetic(rng, 2000)
    values = scores.score(name, probs, rng.random(2000), penalty=0.05, k_reg=2)
    true = values[np.arange(1000), labels[:1000]]
    previous = None
    for alpha in (0.5, 0.2, 0.1, 0.05, 0.01):
        limit = calibration.threshold(true, alpha)
        sets = calibration.prediction_sets(values[1000:], limit)
        if previous is not None:
            assert np.all(previous <= sets)
        previous = sets


def test_raps_without_penalty_equals_aps():
    rng = np.random.default_rng(2)
    probs, _ = synthetic(rng, 100)
    u = rng.random(100)
    assert np.array_equal(scores.raps(probs, u, 0.0, 3), scores.aps(probs, u))


def test_scores_of_a_small_example():
    probs = np.array([[0.2, 0.5, 0.3]])
    u = np.array([0.5])
    assert scores.lac(probs) == pytest.approx(np.array([[0.8, 0.5, 0.7]]))
    assert scores.aps(probs, u) == pytest.approx(np.array([[0.9, 0.25, 0.65]]))
    assert scores.raps(probs, u, 0.1, 1) == pytest.approx(np.array([[1.1, 0.25, 0.75]]))


def test_temperature_is_recovered():
    rng = np.random.default_rng(3)
    logits = rng.normal(0, 2, (20000, 5))
    probs = scores.probabilities(logits, 2.0)
    labels = np.minimum((probs.cumsum(axis=1) < rng.random((20000, 1))).sum(axis=1), 4)
    assert scores.fit_temperature(logits, labels) == pytest.approx(2.0, rel=0.05)


def test_metrics_of_a_small_example():
    sets = np.array([[True, False], [True, True], [False, False], [False, True]])
    labels = np.array([0, 1, 0, 0])
    result = calibration.metrics(sets, labels)
    assert result["coverage"] == 0.5
    assert result["set_size"] == 1.0
    assert result["worst_class_coverage"] == pytest.approx(1 / 3)
    assert result["single_share"] == 0.5
    assert result["empty_share"] == 0.25


def test_split_is_disjoint_and_complete():
    first, second = calibration.split(100, 40, 7)
    assert len(first) == 40
    assert np.array_equal(np.sort(np.concatenate([first, second])), np.arange(100))
