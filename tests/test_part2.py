"""The transformer head and the protocol on newly collected images, on made-up data."""

import numpy as np
import pytest

from conformal import experiment, part2, real, repeat_rows, shifts, strong


def fake_features(number=3000, seed=0):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 10, number)
    centres = np.random.default_rng(99).normal(0, 2, (10, 8))
    return (centres[labels] + rng.normal(size=(number, 8))).astype(np.float32), labels


def test_head_learns_the_classes_and_the_penalty_shrinks_the_weights():
    x, y = fake_features()
    new_x, new_y = fake_features(seed=1)
    head = strong.fit_head(x, y, 1e-4)
    assert (head(new_x)[0].argmax(1) == new_y).mean() > 0.9
    assert np.abs(strong.fit_head(x, y, 1.0).weights).sum() < np.abs(head.weights).sum()


def test_adapted_head_undoes_a_scaling_of_the_features_and_leaves_the_old_head_alone():
    x, y = fake_features()
    head = strong.fit_head(x, y, 1e-3)
    before = head(x)[0]
    moved = 3 * x + 5
    adapted = head.adapted(moved)
    assert adapted(moved)[0] == pytest.approx(before, abs=1e-2)
    assert np.array_equal(head(x)[0], before)


def test_unlabelled_labelled_and_tested_images_never_overlap():
    for draw in range(real.DRAWS):
        unlabelled, rest = real.unlabelled_draw(2000, draw)
        for seed in range(3):
            pool, tested = real.divide(rest, seed)
            assert (len(unlabelled), len(pool), len(tested)) == (800, 200, 1000)
            assert len(np.unique(np.concatenate([unlabelled, pool, tested]))) == 2000


def test_nearest_distance_finds_a_copy():
    rng = np.random.default_rng(0)
    others = rng.integers(0, 256, (50, 3, 8, 8), dtype=np.uint8)
    images = rng.integers(0, 256, (4, 3, 8, 8), dtype=np.uint8)
    images[2] = others[7]
    distance = real.nearest_distance(images, others)
    assert distance[2] == pytest.approx(0, abs=1e-3)
    assert distance[[0, 1, 3]].min() > 0.2


def division(number=9000, seed=0):
    """Scores and labels of old and new images that follow the same distribution."""
    rng = np.random.default_rng(seed)
    clean, new = rng.random((number, 10)), rng.random((2000, 10))
    labels, clean_labels = rng.integers(0, 10, 2000), rng.integers(0, 10, number)
    parts = np.split(rng.permutation(number), [5000])
    return clean, new, labels, clean_labels, parts, *real.divide(np.arange(2000), seed)


def test_every_method_covers_the_new_images_when_nothing_has_changed():
    found = []
    for seed in range(20):
        clean, new, labels, clean_labels, parts, pool, tested = division(seed=seed)
        weights = np.ones(len(clean)), np.ones(len(new))
        sets = real.judge_division(
            clean, new, weights, labels, clean_labels, parts[0], pool, tested
        )
        assert len(sets) == len(real.METHODS)
        found.append([s[np.arange(len(tested)), labels[tested]].mean() for s, _ in sets])
    coverage = np.mean(found, axis=0)
    assert coverage[0] == coverage[1]  # equal weights change nothing
    assert np.all(np.abs(coverage - 0.9) < 0.04)


def test_stream_reports_the_loss_after_the_change():
    clean, new, labels, clean_labels, parts, _, tested = division()
    new[np.arange(2000), labels] += 0.5  # the true labels now fit worse
    rows = real.judge_stream(clean, new, labels, clean_labels, *parts, tested)
    assert [r["gamma"] for r in rows] == [0.0, *real.GAMMAS]
    assert rows[0]["coverage_before"] == pytest.approx(0.9, abs=0.03)
    assert rows[0]["coverage_after"] < 0.5
    assert rows[2]["coverage_after"] == pytest.approx(0.9, abs=0.02)


def test_ensemble_joins_features_and_averages_probabilities():
    rng = np.random.default_rng(0)
    pairs = [(rng.normal(size=(5, 10)), rng.normal(size=(5, 4))) for _ in range(2)]
    joined = experiment.combine_outputs([experiment.Outputs(p, p, p, p) for p in pairs])
    assert joined.test[1].shape == (5, 8)
    assert np.exp(joined.new[0]).sum(axis=1) == pytest.approx(np.ones(5))


def test_repeated_rows_are_matched_by_their_keys():
    stored = [{"split": str(i), "coverage": f"0.{i}", "set_size": "1"} for i in range(1, 5)]
    again = [{"split": 3, "coverage": 0.3, "set_size": 1.5}]
    found = repeat_rows.differences(stored, again, ("split",))
    assert found == {"coverage": pytest.approx(0), "set_size": pytest.approx(0.5)}
    with pytest.raises(ValueError, match="once"):
        repeat_rows.differences(stored + stored[:1], again, ("split",))


def test_adapted_statistics_help_only_above_the_limits_of_the_plan():
    def helps(gain, ratio):
        found = [
            part2.entry("H5", "set", "resnet", "adapted_gain_over_control", gain),
            part2.entry("H5", "set", "resnet", "size_ratio_50_labels", ratio),
        ]
        return part2.adaptation_helps(found, "set")

    assert not helps(0.009, 0.96)
    assert helps(0.02, 1.0) and helps(0.0, 0.9)


def test_interval_over_kinds_of_shift_uses_the_mean_of_each_kind():
    table = {
        ("resnet", kind, severity, 0, "none", 0, "lac"): {"coverage": i / 10 + severity / 100}
        for i, kind in enumerate(shifts.SHIFTS)
        for severity in range(1, 6)
    }
    mean, half = part2.over_kinds(table, "resnet", 0, "none", 0, "coverage")
    assert mean == pytest.approx(0.28)
    assert half == pytest.approx(2.5706 * np.std(np.arange(6) / 10, ddof=1) / np.sqrt(6), abs=1e-4)
