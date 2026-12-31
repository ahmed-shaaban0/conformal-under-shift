"""Read the predictors of the coverage for every model and condition.

    python -m conformal.alarm seed0 --dataset cifar10
    python -m conformal.alarm transformer

The odd development images, in the condition, are the unlabelled new images. The even ones,
unchanged, are the labelled reference. `target` is the coverage of the reference images in the
condition, which the fitted predictors learn from. `truth` is the coverage on test images as
stored in the result files of the first part and of milestone 5. The inputs are read from all
new images and from the first 100 and 500 of a fixed random order.

Written to results/part2/alarm/<dataset>-<model>.csv. A finished file is skipped.
"""

import argparse

import numpy as np
import torch

from conformal import data, evaluate, experiment, predictors, real, scores, shifts, strong
from conformal.model import predict
from conformal.train import RESULTS, SEEDS, load_model

FOLDER = RESULTS / "part2" / "alarm"
NUMBERS = (100, 500, "all")
CONDITIONS = [("clean", 0)] + [(s, v) for s in shifts.SHIFTS for v in range(1, 6)]
MODELS = [
    *(("fashion", f"seed{s}") for s in SEEDS["fashion"]),
    *(("cifar10", f"seed{s}") for s in SEEDS["cifar10"]),
    ("cifar10", strong.NAME),
]


def halves(number):
    """Indices of the reference images and of the new images."""
    return np.arange(0, number, 2), np.arange(1, number, 2)


def runner(dataset, name, cache):
    """A function from a set of images and its name to (logits, features)."""
    if name == strong.NAME:
        head = strong.load_head()
        return lambda images, key: head(strong.features_of(key, images, cache))
    model, mean, std = load_model(dataset, int(name.removeprefix("seed")))
    return lambda images, key: predict(model, torch.from_numpy(images), mean, std)


def stored_file(dataset, name, case):
    if name == strong.NAME:
        return strong.FOLDER / f"{case}.csv"
    return RESULTS / "shift" / case / f"{dataset}.csv"


def stored_coverage(rows, name, severity):
    """Coverage of LAC without repair and without adaptation in a stored file."""
    wanted = {"model": name, "adapted": "0", "method": "none", "score": "lac"}
    key = "severity" if "severity" in rows[0] else "split"
    found = [
        float(r["coverage"])
        for r in rows
        if all(r[k] == v for k, v in wanted.items()) and int(r[key]) in np.atleast_1d(severity)
    ]
    if len(found) != np.size(severity):
        raise ValueError(f"missing rows of {name} at {severity}")
    return float(np.mean(found))


def read_condition(reference, probs, features, labels, order):
    """One row for each number of new images. The labels serve only as a check."""
    accuracy = float((probs.argmax(axis=1) == labels).mean())
    confidence = float(probs.max(axis=1).mean())
    rows = []
    for number in NUMBERS:
        part = order if number == "all" else order[:number]
        rows.append(
            {"n": number, "images": len(part)}
            | reference.read(probs[part], features[part])
            | {"accuracy": accuracy, "confidence": confidence}
        )
    return rows


def model_rows(dataset, name, conditions=CONDITIONS, extra=True, cache=strong.CACHE):
    """The rows of one model. `extra` adds label shift and, on CIFAR-10, the new sets."""
    train_images, train_labels, _, _ = data.load(dataset)
    dev = data.dev_split(len(train_images))[1]
    images, labels = train_images[dev], train_labels[dev]
    old, new = halves(len(dev))
    run = runner(dataset, name, cache)
    used = strong.settings() if name == strong.NAME else experiment.model_settings(dataset, name)

    def outputs(x, key):
        logits, features = run(x, key)
        return scores.probabilities(logits, used["temperature"]), features

    clean_probs, clean_features = outputs(images, "dev")
    reference = predictors.Reference(clean_probs[old], clean_features[old], labels[old])
    rows = []

    def add(case, severity, outputs, chosen, known, target, truth):
        probs, features = outputs
        order = np.random.default_rng(12).permutation(len(chosen))
        start = {"dataset": dataset, "model": name, "case": case, "severity": severity}
        end = {"reference_coverage": reference.coverage, "target": target, "truth": truth}
        found = read_condition(reference, probs[chosen], features[chosen], known[chosen], order)
        rows.extend(start | row | end for row in found)

    stored = {}
    for case, severity in conditions:
        if severity == 0:
            found = clean_probs, clean_features
        else:
            shifted = shifts.apply(images, case, severity, seed=0)
            found = outputs(shifted, f"{case}-{severity}-dev")
        if case not in stored:
            stored[case] = evaluate.read_csv(stored_file(dataset, name, case))
        target = reference.covered(found[0][old], labels[old])
        truth = stored_coverage(stored[case], name, severity)
        add(case, severity, found, new, labels, target, truth)
        print(dataset, name, case, severity, flush=True)
    if not extra:
        return rows

    table = evaluate.read_csv(stored_file(dataset, name, "label"))
    hardest = experiment.hardest_classes(dataset)
    for severity in range(1, 6):
        shares = experiment.class_shares(hardest, experiment.LABEL_RATIOS[severity])
        drawn = shifts.label_shift_indices(
            labels[new], shares, experiment.LABEL_UNLABELLED_SIZE, seed=severity
        )
        truth = stored_coverage(table, name, severity)
        clean = clean_probs, clean_features
        add("label", severity, clean, new[drawn], labels, "", truth)

    if dataset == "cifar10":
        for case in real.CASES:
            new_images, new_labels, _ = real.load_case(case)
            found = outputs(new_images, case)
            table = evaluate.read_csv(real.FOLDER / f"{case}.csv")
            for draw in range(real.DRAWS):
                unlabelled = real.unlabelled_draw(len(new_labels), draw)[0]
                splits = range(real.REPEATS * draw, real.REPEATS * (draw + 1))
                truth = stored_coverage(table, name, splits)
                add(case, draw, found, unlabelled, new_labels, "", truth)
    return rows


def path_of(dataset, name):
    return FOLDER / f"{dataset}-{name}.csv"


def run(dataset, name):
    path = path_of(dataset, name)
    if path.exists():
        print(f"{dataset} {name} is done already")
        return
    evaluate.write_csv(path, model_rows(dataset, name))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", nargs="+", help="seed0, seed1, ... or transformer")
    parser.add_argument("--dataset", choices=data.DATASETS, default="cifar10")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    for name in args.models:
        if (args.dataset, name) not in MODELS:
            parser.error(f"no model {name} on {args.dataset}")
        run(args.dataset, name)


if __name__ == "__main__":
    main()
