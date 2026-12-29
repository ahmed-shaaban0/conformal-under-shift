"""The saved weights, outputs and result files must agree with each other and with the code."""

import json

import numpy as np
import pytest

from conformal import data, evaluate, real, scores, strong
from conformal.train import RESULTS, SEEDS, load_model

MODELS = [(dataset, seed) for dataset in data.DATASETS for seed in SEEDS[dataset]]


@pytest.mark.parametrize("dataset,seed", MODELS)
def test_saved_weights_and_outputs_match_the_summary_of_the_run(dataset, seed):
    load_model(dataset, seed)
    summary = json.loads((RESULTS / "training" / f"{dataset}-seed{seed}.json").read_text())
    outputs = evaluate.load_outputs(dataset, f"seed{seed}")
    accuracy = (outputs["test_logits"].argmax(axis=1) == outputs["test_labels"]).mean()
    assert accuracy == pytest.approx(summary["test_accuracy"])


@pytest.mark.parametrize("dataset", data.DATASETS)
def test_result_file_can_be_reproduced(dataset):
    saved = evaluate.read_csv(RESULTS / "clean" / "splits.csv")
    outputs = evaluate.load_outputs(dataset, "seed0")
    _, rows, _ = evaluate.evaluate_model(outputs, splits=3)
    for row in rows:
        (match,) = [
            r
            for r in saved
            if (r["dataset"], r["model"], r["score"], int(r["split"]))
            == (dataset, "seed0", row["score"], row["split"])
        ]
        for metric in evaluate.METRICS:
            assert float(match[metric]) == pytest.approx(row[metric], abs=1e-3)


def test_summary_has_every_data_set_and_score():
    rows = evaluate.read_csv(RESULTS / "clean" / "summary.csv")
    found = {(r["dataset"], r["models"], r["score"]) for r in rows}
    assert len(found) == len(data.DATASETS) * 2 * len(scores.SCORES)
    assert all(np.isclose(float(r["coverage"]), 0.9, atol=0.005) for r in rows)


@pytest.mark.parametrize("case", real.CASES)
def test_results_on_new_images_are_complete_and_agree_with_the_values_per_image(case):
    rows = evaluate.read_csv(real.FOLDER / f"{case}.csv")
    splits = real.DRAWS * real.REPEATS
    count = len(real.MODELS) * 2 * splits * len(real.METHODS) * len(scores.SCORES)
    assert len(rows) == count
    with np.load(real.FOLDER / f"{case}-images.npz") as saved:
        covered, tests = saved["covered"], saved["tests"]
    assert tests.sum() == splits * real.TESTED and tests.min() > 0
    means = {}
    for r in rows:
        key = r["model"], int(r["adapted"]), (r["method"], int(r["labels"])), r["score"]
        means.setdefault(key, []).append(float(r["coverage"]))
    for (model, adapted, method, score), values in means.items():
        images = covered[
            real.MODELS.index(model), adapted, real.METHODS.index(method),
            scores.SCORES.index(score),
        ]  # fmt: skip
        assert np.mean(values) == pytest.approx(np.average(images, weights=tests), abs=1e-5)


def test_transformer_outputs_follow_from_the_saved_layer_and_its_settings():
    used = strong.settings()
    with np.load(strong.FOLDER / "outputs.npz") as saved:
        accuracy = (saved["test_logits"].argmax(axis=1) == saved["test_labels"]).mean()
        assert scores.fit_temperature(saved["dev_logits"], saved["dev_labels"]) == pytest.approx(
            used["temperature"], abs=1e-3
        )
    assert accuracy == pytest.approx(used["accuracy"])
    assert strong.load_head().weights.shape == (192, 10)
