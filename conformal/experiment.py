"""Every repair under one shift, for each single model and the ensemble of them.

    python -m conformal.experiment noise --dataset fashion

The shift is one of `clean` (severity 0 only), the six image shifts (severities 1 to 5) or
`label` (label shift, severities 0 to 5). Without --dataset both data sets are run.

The 10,000 test images are split into 5,000 for calibration and 5,000 for testing, as for the
clean results. Only the testing half is judged under the shift. A few labelled new images come
from the calibration half, shifted. The unlabelled new images, used by the domain classifier and
by batch normalisation, are the 5,000 development images, shifted. So one repaired model or
classifier serves all splits, and no test image is used to fit anything. Temperature and RAPS
settings are those chosen on clean development images.

Label shift changes no image. The tested and the labelled images are drawn from their halves with
the classes that are hardest on development images most frequent. The domain classifier compares
one half of the development images with a draw of the same shares from the other half.

Streams are run for several step sizes, on test images and on development images. The step size
that is reported is chosen on the development streams (conformal/analysis.py).

One set of files per data set is written to results/shift/<shift>/. A finished one is skipped.
"""

import argparse
import json
from dataclasses import dataclass, fields

import numpy as np
import torch

from conformal import calibration, data, repairs, scores, shifts
from conformal.evaluate import (
    ALPHA,
    CALIBRATION_SIZE,
    METRICS,
    SPLITS,
    load_outputs,
    write_csv,
)
from conformal.model import adapt_batchnorm, predict
from conformal.train import RESULTS, SEEDS, load_model

CASES = ("clean", *shifts.SHIFTS, "label")
SEVERITIES = range(6)
FEW_LABELS = (10, 20, 50, 100, 200)
GAMMAS = (0.001, 0.005, 0.02, 0.05)  # 0.005 is the step size used by Gibbs and Candès (2021)
WINDOW = 100  # curves are averaged over the splits, so a short window is smooth enough
RECOVERED = 0.89
SUDDEN_SEVERITY = 3
DEV_SPLITS = 20  # splits of the development images for the streams that choose the step size
CURVE_STEP = 50
MEASURES = (*METRICS, "full_share")

# Label shift: the most frequent class is this many times as frequent as the rarest one.
LABEL_RATIOS = (1, 2, 5, 10, 20, 50)
LABEL_TEST_SIZE = 1200  # the most the hardest class of a half of 5,000 can supply
LABEL_UNLABELLED_SIZE = 600


def streams_of(size):
    """The severity of each image of the two streams."""
    return {
        "sudden": np.repeat([0, SUDDEN_SEVERITY], [size // 2, size - size // 2]),
        "gradual": np.arange(size) * len(SEVERITIES) // size,
    }


def class_shares(order, ratio):
    """Shares of the classes, falling geometrically from order[0] to order[-1]."""
    shares = np.empty(len(order))
    shares[order] = ratio ** (-np.arange(len(order)) / (len(order) - 1))
    return shares / shares.sum()


def hardest_classes(dataset):
    """Classes from the least to the most accurate for the ensemble on development images."""
    saved = load_outputs(dataset, "ensemble")
    right = saved["dev_logits"].argmax(axis=1) == saved["dev_labels"]
    accuracy = [right[saved["dev_labels"] == k].mean() for k in range(10)]
    return np.argsort(accuracy, kind="stable")


def judge(sets, labels, limits):
    """The metrics of the sets and the share of images whose threshold is infinite."""
    full = np.broadcast_to(np.isinf(limits), len(labels))
    return calibration.metrics(sets, labels) | {"full_share": float(full.mean())}


def compare_methods(
    clean_probs, new_probs, clean_weights, new_weights, labels, raps, splits, draw=None
):
    """Mean over the splits of every method and score for one condition.

    `draw(part, seed)` picks the images of a half that belong to the new condition. It is used
    for label shift. Without it the whole half does.
    """
    found = {}
    for seed in range(splits):
        first, second = calibration.split(len(labels), CALIBRATION_SIZE, seed)
        u = np.random.default_rng([2, seed]).random(len(labels))
        pool, tested = first, second
        if draw is not None:
            pool, tested = draw(first, seed), draw(second, seed)
        for name in scores.SCORES:
            clean = scores.score(name, clean_probs, u, **raps)
            new = scores.score(name, new_probs, u, **raps)
            known = clean[first, labels[first]]
            limits = {
                ("none", 0): calibration.threshold(known, ALPHA),
                ("weighted", 0): repairs.weighted_thresholds(
                    known, clean_weights[first], new_weights[tested], ALPHA
                )[:, None],
            }
            for number in FEW_LABELS:
                few = pool[:number]  # the order is random, so these are a random sample
                limits["labels", number] = calibration.threshold(new[few, labels[few]], ALPHA)
            for key, limit in limits.items():
                sets = calibration.prediction_sets(new[tested], limit)
                result = judge(sets, labels[tested], np.squeeze(limit))
                found.setdefault((*key, name), []).append(result)
    out = []
    for (method, number, name), results in found.items():
        row = {"method": method, "labels": number, "score": name}
        row |= {m: float(np.mean([r[m] for r in results])) for m in MEASURES}
        row["coverage_std"] = float(np.std([r["coverage"] for r in results], ddof=1))
        out.append(row)
    return out


def compare_streams(probs_by_severity, labels, raps, splits, calibration_size, gammas=GAMMAS):
    """Streams of images, without repair and with adaptive conformal inference.

    The calibration images are clean. Returns one row per stream, method, step size and score,
    and the coverage in a sliding window, averaged over the splits.
    """
    found = {}
    for seed in range(splits):
        first, second = calibration.split(len(labels), calibration_size, seed)
        u = np.random.default_rng([2, seed]).random(len(labels))
        streams = streams_of(len(second))
        for name in scores.SCORES:
            values = {
                s: scores.score(name, probs, u, **raps) for s, probs in probs_by_severity.items()
            }
            known = values[0][first, labels[first]]
            for stream, severities in streams.items():
                new = np.empty((len(second), values[0].shape[1]))
                for s, table in values.items():
                    new[severities == s] = table[second[severities == s]]
                true = new[np.arange(len(second)), labels[second]]
                limit = np.full(len(second), calibration.threshold(known, ALPHA))
                limits = {("none", 0.0): limit}
                for gamma in gammas:
                    limits["aci", gamma] = repairs.adaptive_thresholds(known, true, ALPHA, gamma)
                for (method, gamma), limit in limits.items():
                    sets = calibration.prediction_sets(new, limit[:, None])
                    covered = sets[np.arange(len(second)), labels[second]]
                    change = len(second) // 2
                    curve = repairs.window_coverage(covered, WINDOW)
                    result = judge(sets, labels[second], limit) | {
                        "coverage_after_half": float(covered[change:].mean()),
                        "window_error": float(np.abs(curve - (1 - ALPHA)).mean()),
                        "curve": curve,
                    }
                    found.setdefault((stream, method, gamma, name), []).append(result)

    size = len(labels) - calibration_size
    rows, curves = [], []
    for (stream, method, gamma, name), results in found.items():
        curve = np.mean([r["curve"] for r in results], axis=0)
        key = {"stream": stream, "method": method, "gamma": gamma, "score": name}
        row = dict(key)
        for measure in (
            "coverage",
            "coverage_after_half",
            "set_size",
            "full_share",
            "window_error",
        ):
            row[measure] = float(np.mean([r[measure] for r in results]))
        row["lowest_window"] = float(curve.min())
        row["recovery"] = ""
        if stream == "sudden":
            time = repairs.recovery_time(curve, WINDOW, size // 2, RECOVERED)
            row["recovery"] = "never" if time is None else time
        rows.append(row)
        for start in range(0, len(curve), CURVE_STEP):
            curves.append(key | {"image": start + WINDOW, "coverage": float(curve[start])})
    return rows, curves


@dataclass
class Outputs:
    """What one model says in one condition: (logits, features) for four sets of images."""

    old: tuple  # development images, unshifted: the old side of the domain classifier
    new: tuple  # unlabelled new images
    calibration: tuple  # the 10,000 test images, unshifted
    test: tuple  # the 10,000 test images in the new condition


def severities_of(shift):
    if shift == "clean":
        return (0,)
    return SEVERITIES if shift == "label" else SEVERITIES[1:]


def run_member(dataset, seed, shift, images, order, severities=None):
    """The outputs of one model for every severity, and its development logits."""
    model, mean, std = load_model(dataset, seed)
    dev_images, dev_labels, test_images = images
    dev = torch.from_numpy(dev_images)
    test = torch.from_numpy(test_images)

    def run(net, x):
        return predict(net, x, mean, std)

    clean_dev, clean_test = run(model, dev), run(model, test)
    out, dev_logits = {}, {0: clean_dev[0]}
    for severity in severities or severities_of(shift):
        if shift == "label":
            even, odd = np.arange(0, len(dev), 2), np.arange(1, len(dev), 2)
            shares = class_shares(order, LABEL_RATIOS[severity])
            drawn = shifts.label_shift_indices(
                dev_labels[odd], shares, LABEL_UNLABELLED_SIZE, seed=severity
            )
            old, unlabelled, new_test = dev[even], dev[odd[drawn]], test
        else:
            old = dev
            unlabelled = torch.from_numpy(shifts.apply(dev_images, shift, severity, seed=0))
            new_test = torch.from_numpy(shifts.apply(test_images, shift, severity, seed=1))
        for adapted in (0, 1):
            net, calibrated, old_outputs = model, clean_test, None
            if adapted:
                net = adapt_batchnorm(model, unlabelled, mean, std, batch_size=600)
                calibrated, old_outputs = run(net, test), run(net, old)
            elif shift == "label":
                old_outputs = run(net, old)
            else:
                old_outputs = clean_dev
            new = run(net, unlabelled)
            tested = calibrated if shift == "label" else run(net, new_test)
            out[severity, adapted] = Outputs(old_outputs, new, calibrated, tested)
            if not adapted and shift != "label":
                dev_logits[severity] = new[0]  # all development images, in their order
        print(dataset, f"seed{seed}", shift, "severity", severity, flush=True)
    return out, clean_test[0], dev_logits


def logits_of(all_logits):
    """Logits of the ensemble: the logarithm of the mean probabilities of its members."""
    mean = np.mean([scores.probabilities(x) for x in all_logits], axis=0)
    return np.log(np.maximum(mean, 1e-12))


def combine_outputs(members):
    """The ensemble in one condition: mean probabilities and all features side by side."""
    joined = {}
    for f in fields(Outputs):
        pairs = [getattr(m, f.name) for m in members]
        features = np.concatenate([p[1] for p in pairs], axis=1)
        joined[f.name] = (logits_of([p[0] for p in pairs]), features)
    return Outputs(**joined)


def combine(members):
    """The ensemble of the outputs of `run_member`."""
    outputs = {key: combine_outputs([m[0][key] for m in members]) for key in members[0][0]}
    clean_test = logits_of([m[1] for m in members])
    dev_logits = {s: logits_of([m[2][s] for m in members]) for s in members[0][2]}
    return outputs, clean_test, dev_logits


def model_settings(dataset, name):
    """Temperature and RAPS settings chosen on clean development images."""
    used = json.loads((RESULTS / "clean" / "settings.json").read_text())["models"]
    return used[f"{dataset}-{name}"]


def evaluate_model(
    dataset, name, shift, member, labels, dev_labels, order, splits, settings, with_streams=True
):
    """Rows of the methods, the conditions, the streams and the curves for one model."""
    outputs, clean_test_logits, dev_logits = member
    temperature, raps = settings["temperature"], settings["raps"]

    def probabilities(logits):
        return scores.probabilities(logits, temperature)

    start = {"dataset": dataset, "model": name}
    rows, conditions, unadapted = [], [], {0: probabilities(clean_test_logits)}
    for (severity, adapted), o in outputs.items():
        classifier = repairs.DomainClassifier(o.old[1], o.new[1])
        clean_weights = classifier.density_ratio(o.calibration[1])
        new_weights = classifier.density_ratio(o.test[1])
        probs = probabilities(o.test[0])
        draw = None
        accuracy = float((probs.argmax(axis=1) == labels).mean())
        if shift == "label":
            shares = class_shares(order, LABEL_RATIOS[severity])

            def draw(part, seed, shares=shares):
                chosen = shifts.label_shift_indices(labels[part], shares, LABEL_TEST_SIZE, seed)
                return part[chosen]

            right = probs.argmax(axis=1) == labels
            accuracy = float(sum(shares[k] * right[labels == k].mean() for k in range(10)))
        elif not adapted:
            unadapted[severity] = probs
        key = start | {"severity": severity, "adapted": adapted}
        conditions.append(
            key
            | {
                "accuracy": accuracy,
                "domain_penalty": classifier.penalty,
                "domain_log_loss": classifier.log_loss,
                "effective_size": repairs.effective_size(clean_weights),
            }
        )
        results = compare_methods(
            probabilities(o.calibration[0]),
            probs,
            clean_weights,
            new_weights,
            labels,
            raps,
            splits,
            draw,
        )
        rows += [key | row for row in results]

    stream_rows, curves = [], []
    if with_streams and shift not in ("clean", "label"):
        test_rows, curves = compare_streams(unadapted, labels, raps, splits, CALIBRATION_SIZE)
        dev_probs = {s: probabilities(x) for s, x in dev_logits.items()}
        dev_rows, _ = compare_streams(
            dev_probs, dev_labels, raps, min(DEV_SPLITS, splits), len(dev_labels) // 2
        )
        stream_rows = [start | {"images": "test"} | r for r in test_rows]
        stream_rows += [start | {"images": "dev"} | r for r in dev_rows]
        curves = [start | row for row in curves]
    print(dataset, name, shift, "judged", flush=True)
    return rows, conditions, stream_rows, curves


def run(dataset, shift, splits=SPLITS):
    """All models of one data set under one shift."""
    folder = RESULTS / "shift" / shift
    path = folder / f"{dataset}.csv"
    if path.exists():
        print(f"{dataset} {shift} is done already")
        return
    train_images, train_labels, test_images, labels = data.load(dataset)
    dev = data.dev_split(len(train_images))[1]
    dev_labels = train_labels[dev]
    images = (train_images[dev], dev_labels, test_images)
    order = hardest_classes(dataset)

    members, found = [], []
    for seed in SEEDS[dataset]:
        members.append(run_member(dataset, seed, shift, images, order))
        name = f"seed{seed}"
        common = (labels, dev_labels, order, splits)
        found.append(
            evaluate_model(
                dataset, name, shift, members[-1], *common, model_settings(dataset, name)
            )
        )
    settings = model_settings(dataset, "ensemble")
    found.append(evaluate_model(dataset, "ensemble", shift, combine(members), *common, settings))
    rows, conditions, streams, curves = (sum(part, []) for part in zip(*found, strict=True))
    if streams:
        write_csv(folder / f"{dataset}-streams.csv", streams)
        # only the mean over the single models is drawn, so only that is stored
        groups = {}
        for r in curves:
            if r["model"] != "ensemble":
                key = (r["stream"], r["method"], r["gamma"], r["score"], r["image"])
                groups.setdefault(key, []).append(r["coverage"])
        columns = ("stream", "method", "gamma", "score", "image")
        write_csv(
            folder / f"{dataset}-curves.csv",
            [
                dict(zip(columns, key, strict=True)) | {"coverage": float(np.mean(values))}
                for key, values in groups.items()
            ],
        )
    write_csv(folder / f"{dataset}-conditions.csv", conditions)
    write_csv(path, rows)  # written last: it marks the data set as done


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("shift", choices=CASES)
    parser.add_argument("--dataset", choices=data.DATASETS, help="default: both")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    for dataset in (args.dataset,) if args.dataset else data.DATASETS:
        run(dataset, args.shift)


if __name__ == "__main__":
    main()
