"""One shift in all five strengths with every repair, for each single model.

    python -m conformal.experiment noise

The 10,000 test images are split into 5,000 for calibration and 5,000 for testing, as for the
clean results. Only the testing half is judged under the shift. A few labelled new images come
from the calibration half, shifted. The unlabelled new images, used by the domain classifier and
by batch normalisation, are the 5,000 development images, shifted. So one repaired model or
classifier serves all splits, and no test image is used to fit anything. Temperature and RAPS
settings are those chosen on clean development images.

One file per model is written to results/shift/<shift>/. A model with a file is skipped.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import t

from conformal import calibration, data, repairs, scores, shifts
from conformal.evaluate import (
    ALPHA,
    CALIBRATION_SIZE,
    METRICS,
    SPLITS,
    read_csv,
    write_csv,
)
from conformal.model import adapt_batchnorm, predict
from conformal.train import RESULTS, SEEDS, load_model

SEVERITIES = range(6)
FEW_LABELS = (10, 20, 50, 100, 200)
GAMMA = 0.005  # the step size used by Gibbs and Candès (2021)
WINDOW = 100  # curves are averaged over the splits, so a short window is smooth enough
RECOVERED = 0.89
SUDDEN_SEVERITY = 3
STREAM_SIZE = 10000 - CALIBRATION_SIZE
STREAMS = {
    "sudden": np.repeat([0, SUDDEN_SEVERITY], STREAM_SIZE // 2),
    "gradual": np.arange(STREAM_SIZE) * len(SEVERITIES) // STREAM_SIZE,
}
CURVE_STEP = 50
MEASURES = (*METRICS, "full_share")
KEYS = ("dataset", "severity", "adapted", "method", "labels", "score")


def condition(net, mean, std, images, dev_features):
    """What one model says about one severity: test logits, features and domain weights."""
    dev_new, test_new = images
    _, new_features = predict(net, dev_new, mean, std)
    logits, features = predict(net, test_new, mean, std)
    return logits, features, repairs.DomainClassifier(dev_features, new_features)


def judge(sets, labels, limits):
    """The metrics of the sets and the share of images whose threshold is infinite."""
    full = np.broadcast_to(np.isinf(limits), len(labels))
    return calibration.metrics(sets, labels) | {"full_share": float(full.mean())}


def compare_methods(clean_probs, new_probs, clean_weights, new_weights, labels, raps, splits):
    """Mean over the splits of every method and score for one condition."""
    found = {}
    for seed in range(splits):
        first, second = calibration.split(len(labels), CALIBRATION_SIZE, seed)
        u = np.random.default_rng([2, seed]).random(len(labels))
        for name in scores.SCORES:
            clean = scores.score(name, clean_probs, u, **raps)
            new = scores.score(name, new_probs, u, **raps)
            known = clean[first, labels[first]]
            limits = {
                ("none", 0): calibration.threshold(known, ALPHA),
                ("weighted", 0): repairs.weighted_thresholds(
                    known, clean_weights[first], new_weights[second], ALPHA
                )[:, None],
            }
            for number in FEW_LABELS:
                few = first[:number]  # the split is random, so these are a random sample
                limits["labels", number] = calibration.threshold(new[few, labels[few]], ALPHA)
            for key, limit in limits.items():
                sets = calibration.prediction_sets(new[second], limit)
                result = judge(sets, labels[second], np.squeeze(limit))
                found.setdefault((*key, name), []).append(result)
    out = []
    for (method, number, name), results in found.items():
        row = {"method": method, "labels": number, "score": name}
        row |= {m: float(np.mean([r[m] for r in results])) for m in MEASURES}
        row["coverage_std"] = float(np.std([r["coverage"] for r in results], ddof=1))
        out.append(row)
    return out


def compare_streams(probs_by_severity, labels, raps, splits):
    """Streams of test images, without repair and with adaptive conformal inference.

    The calibration images are clean. Returns one row per stream, method and score, and the
    coverage in a sliding window, averaged over the splits.
    """
    found = {}
    for seed in range(splits):
        first, second = calibration.split(len(labels), CALIBRATION_SIZE, seed)
        u = np.random.default_rng([2, seed]).random(len(labels))
        for name in scores.SCORES:
            values = {
                s: scores.score(name, probs, u, **raps) for s, probs in probs_by_severity.items()
            }
            known = values[0][first, labels[first]]
            for stream, severities in STREAMS.items():
                new = np.empty((len(second), values[0].shape[1]))
                for s, table in values.items():
                    new[severities == s] = table[second[severities == s]]
                true = new[np.arange(len(second)), labels[second]]
                limits = {
                    "none": np.full(len(second), calibration.threshold(known, ALPHA)),
                    "aci": repairs.adaptive_thresholds(known, true, ALPHA, GAMMA),
                }
                for method, limit in limits.items():
                    sets = calibration.prediction_sets(new, limit[:, None])
                    covered = sets[np.arange(len(second)), labels[second]]
                    change = len(second) // 2
                    result = judge(sets, labels[second], limit) | {
                        "coverage_after_half": float(covered[change:].mean()),
                        "curve": repairs.window_coverage(covered, WINDOW),
                    }
                    found.setdefault((stream, method, name), []).append(result)

    rows, curves = [], []
    for (stream, method, name), results in found.items():
        curve = np.mean([r["curve"] for r in results], axis=0)
        row = {"stream": stream, "method": method, "score": name}
        for measure in ("coverage", "coverage_after_half", "set_size", "full_share"):
            row[measure] = float(np.mean([r[measure] for r in results]))
        row["lowest_window"] = float(curve.min())
        row["recovery"] = ""
        if stream == "sudden":
            time = repairs.recovery_time(curve, WINDOW, STREAM_SIZE // 2, RECOVERED)
            row["recovery"] = "never" if time is None else time
        rows.append(row)
        for start in range(0, len(curve), CURVE_STEP):
            key = {"stream": stream, "method": method, "score": name}
            curves.append(key | {"image": start + WINDOW, "coverage": float(curve[start])})
    return rows, curves


def run_model(dataset, seed, shift, folder, splits, streams_only=False):
    """All conditions of one model, or only its streams."""
    name = f"{dataset}-seed{seed}"
    path = folder / f"{name}.csv"
    if path.exists() and not streams_only:
        print(f"{name} is done already")
        return
    used = json.loads((RESULTS / "clean" / "settings.json").read_text())["models"][name]
    temperature, raps = used["temperature"], used["raps"]
    model, mean, std = load_model(dataset, seed)
    train_images, _, test_images, labels = data.load(dataset)
    dev_images = train_images[data.dev_split(len(train_images))[1]]

    _, clean_dev_features = predict(model, torch.from_numpy(dev_images), mean, std)
    rows, conditions, unadapted = [], [], {}
    for severity in SEVERITIES:
        new = (
            torch.from_numpy(shifts.apply(dev_images, shift, severity, seed=0)),
            torch.from_numpy(shifts.apply(test_images, shift, severity, seed=1)),
        )
        if streams_only:
            logits, _ = predict(model, new[1], mean, std)
            unadapted[severity] = scores.probabilities(logits, temperature)
            continue
        for adapted in (0, 1):
            net, dev_features = model, clean_dev_features
            if adapted:
                net = adapt_batchnorm(model, new[0], mean, std)
                _, dev_features = predict(net, torch.from_numpy(dev_images), mean, std)
            clean_logits, clean_features = predict(net, torch.from_numpy(test_images), mean, std)
            logits, features, classifier = condition(net, mean, std, new, dev_features)
            clean_weights = classifier.density_ratio(clean_features)
            new_weights = classifier.density_ratio(features)
            probs = scores.probabilities(logits, temperature)
            if not adapted:
                unadapted[severity] = probs
            key = {"dataset": dataset, "model": f"seed{seed}", "severity": severity}
            key["adapted"] = adapted
            conditions.append(
                key
                | {
                    "accuracy": float((probs.argmax(axis=1) == labels).mean()),
                    "domain_penalty": classifier.penalty,
                    "domain_log_loss": classifier.log_loss,
                    "effective_size": repairs.effective_size(clean_weights),
                }
            )
            results = compare_methods(
                scores.probabilities(clean_logits, temperature),
                probs,
                clean_weights,
                new_weights,
                labels,
                raps,
                splits,
            )
            rows += [key | row for row in results]
            print(name, conditions[-1], flush=True)

    stream_rows, curves = compare_streams(unadapted, labels, raps, splits)
    start = {"dataset": dataset, "model": f"seed{seed}"}
    write_csv(folder / f"{name}-streams.csv", [start | row for row in stream_rows])
    write_csv(folder / f"{name}-curves.csv", [start | row for row in curves])
    if streams_only:
        print(name, "streams written", flush=True)
        return
    write_csv(folder / f"{name}-conditions.csv", conditions)
    write_csv(path, rows)  # written last: it marks the model as done


def average(rows, keys, measures):
    """Mean over the models of each group, with the half width of the 95 % t interval."""
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    out = []
    for key, group in groups.items():
        entry = dict(zip(keys, key, strict=True)) | {"count": len(group)}
        for measure in measures:
            values = [float(r[measure]) for r in group]
            entry[measure] = float(np.mean(values))
            half = t.ppf(0.975, len(values) - 1) * np.std(values, ddof=1) / np.sqrt(len(values))
            entry[f"{measure}_half_width"] = float(half)
        out.append(entry)
    return out


def recoveries(rows):
    """Recovery time of each group of stream rows: the median and how many models recovered."""
    out = {}
    for row in rows:
        if row["stream"] != "sudden":
            continue
        out.setdefault((row["dataset"], row["method"], row["score"]), []).append(row["recovery"])
    summary = {}
    for key, values in out.items():
        times = [int(v) for v in values if v != "never"]
        summary[key] = (float(np.median(times)) if times else "", len(times))
    return summary


def summarise(folder):
    """Averages over the models, written next to the files of the models."""
    names = [f"{dataset}-seed{seed}" for dataset in data.DATASETS for seed in SEEDS[dataset]]

    def read(suffix):
        return [row for name in names for row in read_csv(folder / f"{name}{suffix}.csv")]

    write_csv(folder / "summary.csv", average(read(""), KEYS, (*MEASURES, "coverage_std")))
    write_csv(
        folder / "conditions.csv",
        average(read("-conditions"), KEYS[:3], ("accuracy", "effective_size", "domain_log_loss")),
    )
    streams = read("-streams")
    table = average(
        streams,
        ("dataset", "stream", "method", "score"),
        ("coverage", "coverage_after_half", "set_size", "full_share", "lowest_window"),
    )
    times = recoveries(streams)
    for row in table:
        key = (row["dataset"], row["method"], row["score"])
        median, count = times[key] if row["stream"] == "sudden" else ("", "")
        row["recovery_median"], row["recovered_models"] = median, count
    write_csv(folder / "streams.csv", table)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("shift", choices=shifts.SHIFTS)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--streams-only", action="store_true", help="redo only the streams")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    folder = Path(RESULTS) / "shift" / args.shift
    for dataset in data.DATASETS:
        for seed in SEEDS[dataset]:
            run_model(dataset, seed, args.shift, folder, SPLITS, args.streams_only)
    summarise(folder)
    fixed = {
        "shift": args.shift,
        "strengths": shifts.STRENGTHS[args.shift],
        "alpha": ALPHA,
        "splits": SPLITS,
        "calibration_size": CALIBRATION_SIZE,
        "few_labels": FEW_LABELS,
        "unlabelled_new_images": data.DEV_SIZE,
        "domain_penalties": repairs.L2_PENALTIES,
        "gamma": GAMMA,
        "window": WINDOW,
        "recovered_at": RECOVERED,
        "sudden_severity": SUDDEN_SEVERITY,
        "shift_seeds": {"unlabelled": 0, "test_images": 1},
    }
    (folder / "settings.json").write_text(json.dumps(fixed, indent=2) + "\n")


if __name__ == "__main__":
    main()
