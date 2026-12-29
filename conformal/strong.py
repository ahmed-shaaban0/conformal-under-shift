"""The pretrained transformer on CIFAR-10: a linear layer on fixed features, and every repair.

    python -m conformal.strong sizes       # accuracy on development images by image size
    python -m conformal.strong prepare     # features, linear layer, clean outputs
    python -m conformal.strong noise       # one case of conformal.experiment

The linear layer is trained on the 45,000 training images, its penalty chosen on the development
images. Splits, shifted images, scores and repairs are those of the first part. The transformer
has no batch normalisation. Its features are standardised before the linear layer, and "adapted"
means here that this step takes the mean and standard deviation of the unlabelled new images. That
is batch normalisation of the last layer only.

Features are kept in data/vit/features/ and results are written to results/part2/transformer/.
"""

import argparse
import json

import numpy as np
import torch
from torch.nn import functional as F

from conformal import data, evaluate, experiment, shifts, vit
from conformal.train import RESULTS

FOLDER = RESULTS / "part2" / "transformer"
CACHE = data.DATA_DIR / "vit" / "features"
NAME = "transformer"
SIZE = 192  # pixels, see `compare_sizes`
SIZES = (96, 128, 160, 192)
PENALTIES = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)


class Head:
    """Standardisation of the features and a linear layer."""

    def __init__(self, mean, std, weights, intercept):
        self.mean, self.std = mean, std
        self.weights, self.intercept = weights, intercept

    def __call__(self, features):
        """Logits and standardised features."""
        x = (features - self.mean) / self.std
        return x @ self.weights + self.intercept, x

    def adapted(self, features):
        """A new head that standardises with the statistics of these unlabelled images."""
        return Head(*statistics(features), self.weights, self.intercept)


def statistics(features):
    return features.mean(axis=0), features.std(axis=0) + 1e-6


def fit_head(features, labels, penalty, classes=10):
    """Multinomial logistic regression with an L2 penalty on the weights."""
    mean, std = statistics(features)
    x, y = torch.from_numpy((features - mean) / std), torch.from_numpy(labels)
    weights = torch.zeros(x.shape[1], classes, requires_grad=True)
    intercept = torch.zeros(classes, requires_grad=True)
    optimiser = torch.optim.LBFGS([weights, intercept], max_iter=300, line_search_fn="strong_wolfe")

    def loss():
        optimiser.zero_grad()
        value = F.cross_entropy(x @ weights + intercept, y) + penalty * weights.square().sum() / 2
        value.backward()
        return value

    optimiser.step(loss)
    return Head(mean, std, weights.detach().numpy(), intercept.detach().numpy())


def load_head():
    with np.load(FOLDER / "head.npz") as saved:
        return Head(*(saved[k] for k in ("mean", "std", "weights", "intercept")))


def features_of(name, images, cache=CACHE):
    """Features of a set of images. With a `cache` folder they are kept under this name."""
    path = None if cache is None else cache / f"{name}.npy"
    if path is not None and path.exists():
        return np.load(path)
    found = vit.features(vit.load(SIZE), images, SIZE)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part.npy")
        np.save(partial, found)
        partial.rename(path)
    return found


def compare_sizes(train=5000, held=2000):
    """Development accuracy of a linear layer on a part of the images, for each image size.

    The largest size that fits the computing time is used. The accuracy still rises there.
    """
    images, labels, _, _ = data.load("cifar10")
    kept, dev = data.dev_split(len(images))
    kept, dev = np.random.default_rng(0).permutation(kept)[:train], dev[:held]
    rows = []
    for size in SIZES:
        model = vit.load(size)
        x, dev_x = (vit.features(model, images[part], size) for part in (kept, dev))
        for penalty in PENALTIES:
            logits = fit_head(x, labels[kept], penalty)(dev_x)[0]
            accuracy = float((logits.argmax(1) == labels[dev]).mean())
            rows.append({"size": size, "penalty": penalty, "dev_accuracy": accuracy})
        print(
            "size",
            size,
            "accuracy",
            max(r["dev_accuracy"] for r in rows[-len(PENALTIES) :]),
            flush=True,
        )
    evaluate.write_csv(FOLDER / "sizes.csv", rows)


def prepare():
    """Train the linear layer, then save it, its clean outputs and the settings of the scores."""
    train_images, train_labels, test_images, test_labels = data.load("cifar10")
    kept, dev = data.dev_split(len(train_images))
    parts = np.array_split(kept, 9)  # in parts, so that a stopped run can go on
    x = np.concatenate([features_of(f"train-{i}", train_images[p]) for i, p in enumerate(parts)])
    dev_x = features_of("dev", train_images[dev])
    test_x = features_of("test", test_images)

    heads, losses = [], []
    for penalty in PENALTIES:
        heads.append(fit_head(x, train_labels[kept], penalty))
        logits = torch.from_numpy(heads[-1](dev_x)[0])
        losses.append(float(F.cross_entropy(logits, torch.from_numpy(train_labels[dev]))))
        print("penalty", penalty, "development loss", losses[-1], flush=True)
    best = int(np.argmin(losses))
    head = heads[best]
    outputs = {
        "dev_logits": head(dev_x)[0],
        "dev_labels": train_labels[dev],
        "test_logits": head(test_x)[0],
        "test_labels": test_labels,
    }
    used, rows, _ = evaluate.evaluate_model(outputs)
    used |= {
        "image_size": SIZE,
        "weights": vit.NAME,
        "penalty": PENALTIES[best],
        "development_loss": dict(zip(map(str, PENALTIES), losses, strict=True)),
        "dev_accuracy": float((outputs["dev_logits"].argmax(1) == outputs["dev_labels"]).mean()),
    }
    evaluate.write_csv(FOLDER / "clean-splits.csv", rows)
    np.savez(FOLDER / "head.npz", **vars(head))
    np.savez_compressed(FOLDER / "outputs.npz", **outputs)
    (FOLDER / "settings.json").write_text(json.dumps(used, indent=2) + "\n")
    print(used)


def run_member(shift, order, severities=None, cache=CACHE):
    """The outputs of the transformer in the form of `experiment.run_member`."""
    train_images, train_labels, test_images, _ = data.load("cifar10")
    dev_images, dev_labels = (a[data.dev_split(len(train_images))[1]] for a in
                              (train_images, train_labels))  # fmt: skip
    head = load_head()
    clean_dev = features_of("dev", dev_images, cache)
    clean_test = features_of("test", test_images, cache)
    out, dev_logits = {}, {0: head(clean_dev)[0]}
    for severity in severities or experiment.severities_of(shift):
        if shift == "label":
            even, odd = np.arange(0, len(clean_dev), 2), np.arange(1, len(clean_dev), 2)
            shares = experiment.class_shares(order, experiment.LABEL_RATIOS[severity])
            drawn = shifts.label_shift_indices(
                dev_labels[odd], shares, experiment.LABEL_UNLABELLED_SIZE, seed=severity
            )
            old, new, test = clean_dev[even], clean_dev[odd[drawn]], clean_test
        elif severity == 0:
            old, new, test = clean_dev, clean_dev, clean_test
        else:
            old, name = clean_dev, f"{shift}-{severity}"
            shifted = shifts.apply(dev_images, shift, severity, seed=0)
            new = features_of(f"{name}-dev", shifted, cache)
            shifted = shifts.apply(test_images, shift, severity, seed=1)
            test = features_of(f"{name}-test", shifted, cache)
        for adapted, net in enumerate((head, head.adapted(new))):
            out[severity, adapted] = experiment.Outputs(
                net(old), net(new), net(clean_test), net(test)
            )
        if shift != "label":
            dev_logits[severity] = head(new)[0]
        print(NAME, shift, "severity", severity, flush=True)
    return out, head(clean_test)[0], dev_logits


def settings():
    return json.loads((FOLDER / "settings.json").read_text())


def run(shift, splits=evaluate.SPLITS):
    """All repairs of the transformer under one shift. A finished case is skipped."""
    path = FOLDER / f"{shift}.csv"
    if path.exists():
        print(f"{shift} is done already")
        return
    _, train_labels, _, labels = data.load("cifar10")
    dev_labels = train_labels[data.dev_split(len(train_labels))[1]]
    order = experiment.hardest_classes("cifar10")
    member = run_member(shift, order)
    rows, conditions, streams, _ = experiment.evaluate_model(
        "cifar10", NAME, shift, member, labels, dev_labels, order, splits, settings()
    )
    if streams:
        evaluate.write_csv(FOLDER / f"{shift}-streams.csv", streams)
    evaluate.write_csv(FOLDER / f"{shift}-conditions.csv", conditions)
    evaluate.write_csv(path, rows)  # written last: it marks the case as done


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cases", nargs="+", choices=("sizes", "prepare", *experiment.CASES))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    for case in args.cases:
        if case == "sizes":
            compare_sizes()
        elif case == "prepare":
            prepare()
        else:
            run(case)


if __name__ == "__main__":
    main()
