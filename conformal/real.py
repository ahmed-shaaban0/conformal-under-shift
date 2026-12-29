"""Every repair of the first part on CIFAR-10.1 and CIFAR-10.2, images collected again.

    python -m conformal.real cifar10.1

`control` treats 2,000 random test images of CIFAR-10 as if they were a new set. Nothing has
shifted there, so it shows what the small size of a new set does to each repair.

The 2,000 images of a set are divided 100 times into 1,000 for testing and 1,000 others. Of the
others 800 are used without their labels, by the domain classifier and for adapted statistics, and
200 are the labelled new images. The three parts never overlap. Every ten divisions share the 800
unlabelled images, so that one adapted model serves ten divisions. The thresholds without new labels
come from 5,000 clean test images of CIFAR-10, drawn again for each division.

Models are the residual networks, their ensemble and the transformer. A stream shows 1,000 clean
images and then the 1,000 tested ones, for adaptive conformal inference.

Written to results/part2/real/: one row per division, method and score, the streams, and for each
image how often its set held the true label and how large it was on average.
"""

import argparse

import numpy as np
import torch

from conformal import calibration, data, evaluate, experiment, repairs, scores, strong
from conformal.model import adapt_batchnorm, predict
from conformal.train import RESULTS, SEEDS, load_model

FOLDER = RESULTS / "part2" / "real"
CASES = ("control", *data.NEW_SETS)
MODELS = (*(f"seed{s}" for s in SEEDS["cifar10"]), "ensemble", strong.NAME)
UNLABELLED, POOL, TESTED = 800, max(experiment.FEW_LABELS), 1000
DRAWS, REPEATS = 10, 10  # draws of the unlabelled images, divisions of the others for each
GAMMAS = (0.005, 0.05)  # the value of the authors and the one chosen in the first part
METHODS = (("none", 0), ("weighted", 0), *(("labels", n) for n in experiment.FEW_LABELS))
MEASURES = ("coverage", "set_size", "worst_class_coverage", "full_share")


def load_case(name):
    """Images and labels of the new set, and the clean test images that may calibrate."""
    if name in data.NEW_SETS:
        return *data.load_new_set(name), np.arange(10000)
    _, _, images, labels = data.load("cifar10")
    order = np.random.default_rng(10).permutation(len(images))
    new = np.sort(order[:2000])
    return images[new], labels[new], np.sort(order[2000:])


def nearest_distance(images, others, batch=500):
    """Root mean square pixel difference (0 to 1) of each image to the most similar other one."""
    x = torch.from_numpy(images.reshape(len(images), -1)).float() / 255
    y = torch.from_numpy(others.reshape(len(others), -1)).float() / 255
    y_square = y.square().sum(dim=1)
    found = []
    for part in x.split(batch):
        square = part.square().sum(dim=1, keepdim=True) + y_square - 2 * part @ y.T
        found.append(square.min(dim=1).values.clamp(min=0))
    return (torch.cat(found) / x.shape[1]).sqrt().numpy()


def unlabelled_draw(number, draw):
    """The unlabelled images of one draw, and all other images."""
    order = np.random.default_rng([5, draw]).permutation(number)
    return order[:UNLABELLED], order[UNLABELLED:]


def divide(rest, seed):
    """The labelled pool and the tested images of one division."""
    order = np.random.default_rng([6, seed]).permutation(rest)
    return order[:POOL], order[POOL : POOL + TESTED]


def member_outputs(name, dev, clean, new, unlabelled, cached):
    """Outputs of one model before and after it is adapted to the unlabelled images."""
    if name == strong.NAME:
        head = strong.load_head()
        nets = (head, head.adapted(cached["new"][unlabelled]))
        parts = ("dev", "new", "clean", "new")
        found = [[net(cached[part]) for part in parts] for net in nets]
    else:
        model, mean, std = load_model("cifar10", int(name.removeprefix("seed")))
        images = [torch.from_numpy(x) for x in (dev, new, clean)]
        adapted = adapt_batchnorm(
            model, images[1][torch.from_numpy(unlabelled)], mean, std, batch_size=UNLABELLED
        )
        found = []
        for net in (model, adapted):
            old, tested, calibrated = (predict(net, x, mean, std) for x in images)
            found.append((old, tested, calibrated, tested))
    out = []
    for old, seen, calibrated, tested in found:
        seen = tuple(x[unlabelled] for x in seen)
        out.append(experiment.Outputs(old, seen, calibrated, tested))
    return out


def judge_division(clean, new, weights, labels, clean_labels, clean_part, pool, tested):
    """The sets of every method for the tested images. `clean` and `new` are scores."""
    known = clean[clean_part, clean_labels[clean_part]]
    clean_weights, new_weights = weights
    limits = [
        calibration.threshold(known, evaluate.ALPHA),
        repairs.weighted_thresholds(
            known, clean_weights[clean_part], new_weights[tested], evaluate.ALPHA
        )[:, None],
    ]
    limits += [
        calibration.threshold(new[pool[:n], labels[pool[:n]]], evaluate.ALPHA)
        for n in experiment.FEW_LABELS
    ]
    return [(calibration.prediction_sets(new[tested], limit), limit) for limit in limits]


def judge_stream(clean, new, labels, clean_labels, clean_part, clean_tested, tested):
    """Coverage and set size of a stream, before and after the change to the new images."""
    known = clean[clean_part, clean_labels[clean_part]]
    first = clean_tested[:TESTED]
    values = np.concatenate([clean[first], new[tested]])
    truth = np.concatenate([clean_labels[first], labels[tested]])
    true = values[np.arange(len(truth)), truth]
    rows = []
    for gamma in (0.0, *GAMMAS):
        limit = repairs.adaptive_thresholds(known, true, evaluate.ALPHA, gamma)
        sets = values <= limit[:, None]
        covered = true <= limit
        rows.append(
            {
                "method": "aci" if gamma else "none",
                "gamma": gamma,
                "coverage_before": float(covered[:TESTED].mean()),
                "coverage_after": float(covered[TESTED:].mean()),
                "set_size_after": float(sets[TESTED:].sum(axis=1).mean()),
                "full_share_after": float(np.isinf(limit[TESTED:]).mean()),
            }
        )
    return rows


def settings_of(name):
    return strong.settings() if name == strong.NAME else experiment.model_settings("cifar10", name)


def run_draw(case, draw, models=MODELS, repeats=REPEATS, cache=strong.CACHE):
    """All divisions of one draw of unlabelled images.

    Returns the rows, the stream rows, the accuracies and, for the average over the divisions of
    each image, arrays of shape (models, adapted, methods, scores, images) and a count per image.
    """
    new, labels, allowed = load_case(case)
    train_images, _, clean, clean_labels = data.load("cifar10")
    dev = train_images[data.dev_split(len(train_images))[1]]
    unlabelled, rest = unlabelled_draw(len(new), draw)
    cached = {}
    if strong.NAME in models:
        sets = (("dev", "dev", dev), ("clean", "test", clean), ("new", case, new))
        cached = {part: strong.features_of(file, x, cache) for part, file, x in sets}
    seeds = [f"seed{s}" for s in SEEDS["cifar10"]] if "ensemble" in models else []
    single = dict.fromkeys([*seeds, *(name for name in models if name != "ensemble")])
    outputs = {name: member_outputs(name, dev, clean, new, unlabelled, cached) for name in single}
    if "ensemble" in models:
        members = [outputs[name] for name in seeds]
        outputs["ensemble"] = [
            experiment.combine_outputs([m[adapted] for m in members]) for adapted in (0, 1)
        ]
    shape = (len(models), 2, len(METHODS), len(scores.SCORES), len(new))
    covered, size, tests = np.zeros(shape), np.zeros(shape), np.zeros(len(new))
    divisions = {}
    for seed in range(REPEATS * draw, REPEATS * draw + repeats):
        order = np.random.default_rng([8, seed]).permutation(allowed)
        clean_parts = np.split(order, [evaluate.CALIBRATION_SIZE])
        divisions[seed] = (*clean_parts, *divide(rest, seed))
        tests[divisions[seed][3]] += 1
    rows, streams, conditions = [], [], []
    for m, name in enumerate(models):
        used = settings_of(name)
        for adapted, o in enumerate(outputs[name]):
            classifier = repairs.DomainClassifier(o.old[1], o.new[1])
            weights = (
                classifier.density_ratio(o.calibration[1]),
                classifier.density_ratio(o.test[1]),
            )
            clean_probs = scores.probabilities(o.calibration[0], used["temperature"])
            new_probs = scores.probabilities(o.test[0], used["temperature"])
            key = {"set": case, "model": name, "adapted": adapted}
            conditions.append(
                key
                | {
                    "draw": draw,
                    "accuracy": float((new_probs[rest].argmax(1) == labels[rest]).mean()),
                    "domain_penalty": classifier.penalty,
                    "domain_log_loss": classifier.log_loss,
                    "effective_size": repairs.effective_size(weights[0]),
                }
            )
            for seed, (clean_part, clean_tested, pool, tested) in divisions.items():
                u_clean = np.random.default_rng([2, seed]).random(len(clean))
                u_new = np.random.default_rng([7, seed]).random(len(new))
                for s, score in enumerate(scores.SCORES):
                    a = scores.score(score, clean_probs, u_clean, **used["raps"])
                    b = scores.score(score, new_probs, u_new, **used["raps"])
                    found = judge_division(
                        a, b, weights, labels, clean_labels, clean_part, pool, tested
                    )
                    for i, (sets, limit) in enumerate(found):
                        result = experiment.judge(sets, labels[tested], np.squeeze(limit))
                        method, number = METHODS[i]
                        rows.append(
                            key
                            | {"split": seed, "method": method, "labels": number, "score": score}
                            | {k: result[k] for k in MEASURES}
                        )
                        covered[m, adapted, i, s, tested] += sets[
                            np.arange(len(tested)), labels[tested]
                        ]
                        size[m, adapted, i, s, tested] += sets.sum(axis=1)
                    if not adapted:
                        found = judge_stream(
                            a, b, labels, clean_labels, clean_part, clean_tested, tested
                        )
                        start = {"set": case, "model": name, "split": seed, "score": score}
                        streams += [start | row for row in found]
    return rows, streams, conditions, covered, size, tests


def run(case):
    path = FOLDER / f"{case}.csv"
    if path.exists():
        print(f"{case} is done already")
        return
    found = []
    for draw in range(DRAWS):
        found.append(run_draw(case, draw))
        print(case, "draw", draw, flush=True)
    rows, streams, conditions, covered, size, tests = zip(*found, strict=True)
    tests = sum(tests)
    FOLDER.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        FOLDER / f"{case}-images.npz",
        covered=(sum(covered) / tests).astype(np.float32),
        size=(sum(size) / tests).astype(np.float32),
        tests=tests.astype(np.int64),
        labels=load_case(case)[1],
    )
    evaluate.write_csv(FOLDER / f"{case}-streams.csv", sum(streams, []))
    evaluate.write_csv(FOLDER / f"{case}-conditions.csv", sum(conditions, []))
    evaluate.write_csv(path, sum(rows, []))  # written last: it marks the case as done


def write_distances():
    """The pixel distance from each new set to its nearest image in CIFAR-10."""
    train_images, _, test_images, _ = data.load("cifar10")
    kept, dev = data.dev_split(len(train_images))
    groups = {"train": train_images[kept], "dev": train_images[dev], "test": test_images}
    rows = []
    for name in data.NEW_SETS:
        images = data.load_new_set(name)[0]
        for group, others in groups.items():
            distance = nearest_distance(images, others)
            row = {"set": name, "compared_with": group, "smallest": float(distance.min())}
            rows.append(row | {"median": float(np.median(distance))})
    evaluate.write_csv(FOLDER / "distances.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cases", nargs="+", choices=(*CASES, "distances"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    for case in args.cases:
        write_distances() if case == "distances" else run(case)


if __name__ == "__main__":
    main()
