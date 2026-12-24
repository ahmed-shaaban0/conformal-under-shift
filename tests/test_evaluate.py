import numpy as np

from conformal import evaluate, scores


def fake_outputs(number=2000):
    rng = np.random.default_rng(0)
    outputs = {}
    for part in ("dev", "test"):
        logits = rng.normal(0, 2, (number, 10))
        probs = scores.probabilities(logits)
        labels = (probs.cumsum(axis=1) < rng.random((number, 1))).sum(axis=1)
        outputs[f"{part}_logits"] = logits
        outputs[f"{part}_labels"] = np.minimum(labels, 9)
    return outputs


def test_evaluate_model_covers_and_reports_every_score():
    settings, rows, classes = evaluate.evaluate_model(
        fake_outputs(), splits=20, calibration_size=1000
    )
    assert settings["raps"]["penalty"] in evaluate.PENALTIES
    assert len(rows) == 20 * len(scores.SCORES)
    for name in scores.SCORES:
        coverage = np.mean([r["coverage"] for r in rows if r["score"] == name])
        assert abs(coverage - 0.9) < 0.02
        assert classes[name].shape == (10,)


def test_summary_averages_over_models():
    rows = [
        {"dataset": "d", "model": model, "score": "lac"} | dict.fromkeys(evaluate.METRICS, value)
        for model, value in (("seed0", 0.8), ("seed1", 1.0))
        for _split in range(2)
    ]
    (entry,) = evaluate.summarise(rows)
    assert entry["count"] == 2
    assert np.isclose(entry["coverage"], 0.9)
    assert np.isclose(entry["coverage_half_width"], 1.2706, atol=1e-3)
