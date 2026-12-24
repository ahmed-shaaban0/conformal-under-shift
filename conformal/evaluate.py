"""Conformal prediction on clean test images, from the saved network outputs.

For each data set, each model and the ensemble, the 10,000 test images are divided 100 times
into 5,000 calibration and 5,000 test images. The temperature and the RAPS settings are chosen
on the development images only.
"""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import t

from conformal import calibration, data, scores
from conformal.train import RESULTS, SEEDS

ALPHA = 0.1
SPLITS = 100
CALIBRATION_SIZE = 5000
PENALTIES = (0.001, 0.01, 0.1, 1.0)
K_REGS = (1, 2, 5)
TUNING_SPLITS = 10
METRICS = ("coverage", "set_size", "worst_class_coverage", "single_share", "empty_share")


def load_outputs(dataset, model, results=RESULTS):
    """Saved logits and labels of one model, or of the ensemble of all seeds."""
    if model != "ensemble":
        with np.load(results / "outputs" / f"{dataset}-{model}.npz") as saved:
            return dict(saved)
    members = [load_outputs(dataset, f"seed{seed}", results) for seed in SEEDS[dataset]]
    outputs = dict(members[0])
    for key in ("dev_logits", "test_logits"):
        mean = np.mean([scores.probabilities(m[key]) for m in members], axis=0)
        outputs[key] = np.log(np.maximum(mean, 1e-12))
    return outputs


def tune_raps(probs, labels, alpha=ALPHA):
    """The penalty and k_reg with the smallest sets on halves of the development images."""
    sizes = {}
    rows = np.arange(len(labels))
    for penalty, k_reg in product(PENALTIES, K_REGS):
        total = 0.0
        for seed in range(TUNING_SPLITS):
            first, second = calibration.split(len(labels), len(labels) // 2, seed)
            u = np.random.default_rng([1, seed]).random(len(labels))
            values = scores.raps(probs, u, penalty, k_reg)
            limit = calibration.threshold(values[rows, labels][first], alpha)
            total += calibration.prediction_sets(values[second], limit).sum(axis=1).mean()
        sizes[penalty, k_reg] = total / TUNING_SPLITS
    penalty, k_reg = min(sizes, key=sizes.get)
    return {"penalty": penalty, "k_reg": k_reg}


def evaluate_model(outputs, alpha=ALPHA, splits=SPLITS, calibration_size=CALIBRATION_SIZE):
    """Settings, one row per split and score, and mean coverage of each class per score."""
    temperature = scores.fit_temperature(outputs["dev_logits"], outputs["dev_labels"])
    dev_probs = scores.probabilities(outputs["dev_logits"], temperature)
    raps_settings = tune_raps(dev_probs, outputs["dev_labels"], alpha)
    probs = scores.probabilities(outputs["test_logits"], temperature)
    labels = outputs["test_labels"]
    rows = np.arange(len(labels))

    results, classes = [], {name: [] for name in scores.SCORES}
    for seed in range(splits):
        first, second = calibration.split(len(labels), calibration_size, seed)
        u = np.random.default_rng([2, seed]).random(len(labels))
        for name in scores.SCORES:
            values = scores.score(name, probs, u, **raps_settings)
            limit = calibration.threshold(values[rows, labels][first], alpha)
            sets = calibration.prediction_sets(values[second], limit)
            results.append(
                {"split": seed, "score": name, "threshold": limit}
                | calibration.metrics(sets, labels[second])
            )
            classes[name].append(calibration.class_coverage(sets, labels[second]))
    settings = {
        "temperature": temperature,
        "raps": raps_settings,
        "accuracy": float((probs.argmax(axis=1) == labels).mean()),
    }
    return settings, results, {name: np.mean(v, axis=0) for name, v in classes.items()}


def summarise(rows):
    """One row per data set, group of models and score.

    Each model is first averaged over its splits. For the single models the interval is the
    95 % t interval over the models. `split_std` is the spread of coverage between splits.
    """
    summary = []
    keys = sorted({(r["dataset"], r["model"] == "ensemble", r["score"]) for r in rows})
    for dataset, is_ensemble, name in keys:
        group = [
            r
            for r in rows
            if (r["dataset"], r["model"] == "ensemble", r["score"]) == (dataset, is_ensemble, name)
        ]
        models = sorted({r["model"] for r in group})
        entry = {
            "dataset": dataset,
            "models": "ensemble" if is_ensemble else "single",
            "score": name,
            "count": len(models),
        }
        for metric in METRICS:
            means = [np.mean([r[metric] for r in group if r["model"] == m]) for m in models]
            entry[metric] = float(np.mean(means))
            half = 0.0
            if len(means) > 1:
                half = t.ppf(0.975, len(means) - 1) * np.std(means, ddof=1) / np.sqrt(len(means))
            entry[f"{metric}_half_width"] = float(half) if len(means) > 1 else ""
        entry["split_std"] = float(
            np.mean(
                [np.std([r["coverage"] for r in group if r["model"] == m], ddof=1) for m in models]
            )
        )
        summary.append(entry)
    return summary


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in row.items()})


def read_csv(path):
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    results = parser.parse_args().results
    rows, class_rows, settings = [], [], {}
    for dataset in data.DATASETS:
        for model in [f"seed{seed}" for seed in SEEDS[dataset]] + ["ensemble"]:
            used, model_rows, classes = evaluate_model(load_outputs(dataset, model, results))
            settings[f"{dataset}-{model}"] = used
            rows += [{"dataset": dataset, "model": model} | row for row in model_rows]
            class_rows += [
                {"dataset": dataset, "model": model, "score": name, "class": k, "coverage": value}
                for name, values in classes.items()
                for k, value in enumerate(values.tolist())
            ]
            print(dataset, model, used, flush=True)
    folder = results / "clean"
    write_csv(folder / "splits.csv", rows)
    write_csv(folder / "classes.csv", class_rows)
    write_csv(folder / "summary.csv", summarise(rows))
    fixed = {
        "alpha": ALPHA,
        "splits": SPLITS,
        "calibration_size": CALIBRATION_SIZE,
        "test_size": 10000 - CALIBRATION_SIZE,
    }
    text = json.dumps(fixed | {"models": settings}, indent=2) + "\n"
    (folder / "settings.json").write_text(text)


if __name__ == "__main__":
    main()
