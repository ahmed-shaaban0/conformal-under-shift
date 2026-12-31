"""The predictors of the coverage, on made-up data."""

import numpy as np
import pytest

from conformal import alarm, alarm_report, predictors


def fake(number=4000, strength=4.0, seed=0):
    """Probabilities that are honest by construction, features and labels."""
    rng = np.random.default_rng(seed)
    logits = strength * rng.random((number, 10))
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    labels = (probs.cumsum(axis=1) > rng.random(number)[:, None]).argmax(axis=1)
    return probs, rng.normal(size=(number, 6)), labels


def test_frechet_distance_of_known_gaussians():
    one, four = np.eye(3), 4 * np.eye(3)
    zero, apart = np.zeros(3), np.array([1.0, 2.0, 2.0])
    assert predictors.frechet(zero, one, zero, one) == pytest.approx(0, abs=1e-9)
    assert predictors.frechet(zero, one, apart, one) == pytest.approx(9)
    assert predictors.frechet(zero, one, zero, four) == pytest.approx(3)  # (2 - 1)^2 each


def test_predictors_agree_with_the_coverage_when_nothing_changes():
    probs, features, labels = fake()
    reference = predictors.Reference(probs, features, labels)
    assert reference.coverage == pytest.approx(0.9, abs=0.001)
    found = reference.read(probs, features)
    assert found["atc"] == pytest.approx(0.9, abs=0.001)
    assert found["doc"] == pytest.approx(reference.coverage)
    assert found["set_mass"] == pytest.approx(0.9, abs=0.02)
    assert found["distance"] == pytest.approx(0, abs=1e-9)
    assert found["size_change"] == pytest.approx(0)


def test_set_mass_follows_an_honest_model_and_misses_an_overconfident_one():
    probs, features, labels = fake()
    reference = predictors.Reference(probs, features, labels)
    flat, moved, flat_labels = fake(strength=2.0, seed=1)
    truth = reference.covered(flat, flat_labels)
    assert reference.read(flat, moved + 1)["set_mass"] == pytest.approx(truth, abs=0.02)
    assert reference.read(flat, moved + 1)["distance"] > 0.5
    # the same outputs with labels drawn at random: nothing without labels can tell
    random = np.random.default_rng(2).integers(0, 10, len(flat))
    assert reference.covered(flat, random) < truth - 0.1


def made_rows(kinds=("noise", "blur", "contrast")):
    """Rows whose coverage is a line in the change of the set size."""
    rng = np.random.default_rng(3)
    rows = []
    for case in ("clean", *kinds):
        for severity in range(1, 6 if case != "clean" else 2):
            inputs = dict(zip(predictors.INPUTS, rng.random(len(predictors.INPUTS)), strict=True))
            coverage = 0.9 - 0.3 * inputs["size_change"]
            rows.append(
                inputs
                | {"case": case, "severity": severity, "reference_coverage": 0.9}
                | {"target": coverage, "truth": coverage}
            )
    return rows


def test_fitted_line_finds_the_kind_it_has_not_seen():
    rows = made_rows()
    train = [r for r in rows if r["case"] != "blur"]
    test = [r for r in rows if r["case"] == "blur"]
    truth = [r["truth"] for r in test]
    assert alarm_report.predict("size", train, test) == pytest.approx(truth, abs=1e-6)
    assert alarm_report.choose(train) == "size"


def test_predictors_never_read_the_truth_or_the_target_of_the_test_rows():
    rows = made_rows()
    train = [r for r in rows if r["case"] != "blur"]
    test = [r for r in rows if r["case"] == "blur"]
    hidden = [r | {"truth": None, "target": None} for r in test]
    for name in (*alarm_report.METHODS[:-1], *alarm_report.BASELINES):
        found = alarm_report.predict(name, train, test)
        assert alarm_report.predict(name, train, hidden) == pytest.approx(found)


def test_error_of_labelled_images_shrinks_and_is_zero_for_certain_coverage():
    assert alarm_report.labelled_error([1.0, 0.0], 20) == pytest.approx([0, 0])
    one, many = (alarm_report.labelled_error([0.6], n)[0] for n in (1, 100))
    assert one == pytest.approx(0.48)  # 0.4 * 0.6 + 0.6 * 0.4
    assert many < 0.05


def test_reference_and_new_images_never_overlap():
    reference, new = alarm.halves(5000)
    assert len(reference) == len(new) == 2500
    assert not set(reference) & set(new)


def test_stored_coverage_needs_every_row():
    row = {"model": "seed0", "adapted": "0", "method": "none", "score": "lac"}
    rows = [row | {"split": str(i), "coverage": f"0.{i}"} for i in range(1, 4)]
    assert alarm.stored_coverage(rows, "seed0", range(1, 3)) == pytest.approx(0.15)
    with pytest.raises(ValueError, match="missing"):
        alarm.stored_coverage(rows, "seed0", range(3, 5))


def test_stored_predictions_follow_from_the_stored_inputs():
    rows = [r for r in alarm_report.load() if (r["dataset"], r["model"]) == ("cifar10", "seed0")]
    stored = [
        r
        for r in alarm_report.load_predictions()
        if (r["dataset"], r["model"]) == ("cifar10", "seed0")
    ]
    again = alarm_report.predictions(rows)
    assert len(again) == len(stored)
    for a, b in zip(again, stored, strict=True):
        assert (a["case"], a["severity"], a["n"]) == (b["case"], b["severity"], b["n"])
        assert a["selected"] == pytest.approx(b["selected"], abs=2e-3)
