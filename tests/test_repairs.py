import numpy as np
import pytest

from conformal import calibration, repairs

ALPHA = 0.1


def draw(rng, number, shift=0.0):
    """One feature per image. The score grows with it, so a shift of the feature breaks coverage."""
    x = rng.normal(shift, 1, number)
    return x[:, None], x + 0.5 * rng.standard_normal(number)


def test_equal_weights_give_the_usual_threshold():
    values = np.random.default_rng(0).random(199)
    limits = repairs.weighted_thresholds(values, np.ones(199), np.ones(3), ALPHA)
    assert np.all(limits == calibration.threshold(values, ALPHA))


def test_heavy_test_weight_gives_an_infinite_threshold():
    values = np.arange(20.0)
    limits = repairs.weighted_thresholds(values, np.ones(20), np.array([0.5, 5.0]), ALPHA)
    assert limits[0] == 18
    assert limits[1] == np.inf


def test_weighting_repairs_a_covariate_shift():
    rng = np.random.default_rng(1)
    old_x, _ = draw(rng, 4000)
    new_x, _ = draw(rng, 4000, shift=1.0)
    classifier = repairs.DomainClassifier(old_x, new_x)
    calibration_x, calibration_scores = draw(rng, 20000)
    test_x, test_scores = draw(rng, 20000, shift=1.0)

    plain = calibration.threshold(calibration_scores, ALPHA)
    limits = repairs.weighted_thresholds(
        calibration_scores,
        classifier.density_ratio(calibration_x),
        classifier.density_ratio(test_x),
        ALPHA,
    )
    assert np.mean(test_scores <= plain) < 0.75
    assert np.mean(test_scores <= limits) == pytest.approx(0.9, abs=0.015)


def test_classifier_without_a_shift_gives_weights_of_one():
    x, _ = draw(np.random.default_rng(2), 1000)
    ratio = repairs.DomainClassifier(x, x).density_ratio(x)
    assert ratio == pytest.approx(np.ones(1000), abs=1e-4)


def test_effective_size():
    assert repairs.effective_size(np.ones(50)) == pytest.approx(50)
    assert repairs.effective_size(np.array([1.0, 0, 0, 0])) == pytest.approx(1)


@pytest.mark.parametrize("number", (10, 20, 50))
def test_few_new_labels_cover_as_often_as_promised(number):
    rng = np.random.default_rng(3)
    covered = []
    for _ in range(3000):
        _, values = draw(rng, number + 100, shift=2.0)
        covered.append(values[number:] <= calibration.threshold(values[:number], ALPHA))
    expected = calibration.threshold_rank(number, ALPHA) / (number + 1)
    assert np.mean(covered) == pytest.approx(expected, abs=0.005)


def test_adaptive_inference_restores_coverage_after_a_shift():
    rng = np.random.default_rng(4)
    _, old = draw(rng, 2000)
    _, new = draw(rng, 5000, shift=1.0)
    limits = repairs.adaptive_thresholds(old, new, ALPHA, gamma=0.01)
    assert np.mean(new <= calibration.threshold(old, ALPHA)) < 0.75
    assert np.mean(new <= limits) == pytest.approx(0.9, abs=0.01)


def test_adaptive_inference_without_steps_is_split_conformal():
    rng = np.random.default_rng(5)
    _, old = draw(rng, 500)
    _, new = draw(rng, 100)
    limits = repairs.adaptive_thresholds(old, new, ALPHA, gamma=0.0)
    assert np.all(limits == calibration.threshold(old, ALPHA))


def test_adaptive_inference_updates_the_level():
    limits = repairs.adaptive_thresholds(np.arange(1.0, 10.0), np.full(4, 100.0), 0.5, gamma=0.5)
    assert list(limits) == [5, 8, np.inf, 8]


def test_window_coverage_and_recovery_time():
    covered = np.array([1, 1, 1, 1, 0, 0, 1, 1, 1, 1])
    curve = repairs.window_coverage(covered, 2)
    assert list(curve) == [1, 1, 1, 0.5, 0, 0.5, 1, 1, 1]
    assert repairs.recovery_time(curve, 2, change=4, level=0.9) == 4
    assert repairs.recovery_time(curve, 2, change=4, level=1.1) is None
