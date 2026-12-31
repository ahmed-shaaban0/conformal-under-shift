"""Compute stored result rows again and compare them.

    python -m conformal.repeat_rows --seed 1 --number 2

Draws `number` rows at random from each group of results: the image and label shifts of the first
part, the transformer, the newly collected images, and the inputs of the predictors. Each row is
computed again from the images and the saved weights, without cached features, together with the
other rows of the same model and condition. The command fails if a coverage differs by more than
0.005 or a set size by more than 0.02, or an input of a predictor by more than 0.005. The ensembles
of the first part are not drawn, because they need every model.
"""

import argparse

import numpy as np

from conformal import alarm, data, evaluate, experiment, predictors, real, shifts, strong
from conformal.train import RESULTS

KEYS = ("severity", "adapted", "method", "labels", "score")
REAL_KEYS = ("adapted", "split", "method", "labels", "score")
LIMITS = {"coverage": 0.005, "set_size": 0.02}
ALARM_KEYS = ("case", "severity", "n")
ALARM_LIMITS = dict.fromkeys((*predictors.INPUTS, "reference_coverage", "target", "truth"), 0.005)


def differences(stored, again, keys, limits=LIMITS):
    """The largest difference of each measure over the rows computed again."""
    table = {tuple(str(r[k]) for k in keys): r for r in stored}
    if len(table) != len(stored):
        raise ValueError("the keys do not name each row once")
    pairs = [(table[tuple(str(r[k]) for k in keys)], r) for r in again]
    return {
        m: max(
            (abs(float(a[m]) - float(b[m])) for a, b in pairs if (a[m], b[m]) != ("", "")),
            default=0.0,
        )
        for m in limits
    }


def repeat_shift(folder, shift, row):
    """All rows of one model and severity of `conformal.experiment` or `conformal.strong`."""
    dataset, name, severity = row["dataset"], row["model"], int(row["severity"])
    train_images, train_labels, test_images, labels = data.load(dataset)
    dev = data.dev_split(len(train_images))[1]
    order = experiment.hardest_classes(dataset)
    if name == strong.NAME:
        path, used = folder / f"{shift}.csv", strong.settings()
        member = strong.run_member(shift, order, (severity,), cache=None)
    else:
        path, used = folder / shift / f"{dataset}.csv", experiment.model_settings(dataset, name)
        images = (train_images[dev], train_labels[dev], test_images)
        seed = int(name.removeprefix("seed"))
        member = experiment.run_member(dataset, seed, shift, images, order, (severity,))
    again = experiment.evaluate_model(
        dataset, name, shift, member, labels, train_labels[dev], order, evaluate.SPLITS, used,
        with_streams=False,
    )[0]  # fmt: skip
    stored = [r for r in evaluate.read_csv(path) if r["model"] == name]
    return differences(stored, again, KEYS)


def repeat_real(row):
    """All rows of one model and one draw of unlabelled images of `conformal.real`."""
    name, case = row["model"], row["set"]
    images = real.Case(case, (name,), cache=None)
    again = real.run_draw(images, int(row["split"]) // real.REPEATS)[0]
    stored = [r for r in evaluate.read_csv(real.FOLDER / f"{case}.csv") if r["model"] == name]
    return differences(stored, again, REAL_KEYS)


def repeat_alarm(row):
    """The inputs of the predictors for one model and condition of `conformal.alarm`."""
    dataset, name, case = row["dataset"], row["model"], row["case"]
    wanted = [(case, int(row["severity"]))]
    extra = case not in ("clean", *shifts.SHIFTS)
    again = alarm.model_rows(dataset, name, [] if extra else wanted, extra, cache=None)
    again = [r for r in again if (r["case"], r["severity"]) == wanted[0]]
    stored = evaluate.read_csv(alarm.path_of(dataset, name))
    return differences(stored, again, ALARM_KEYS, ALARM_LIMITS)


def alarm_inputs():
    files = [alarm.path_of(*model) for model in alarm.MODELS]
    return [(r["case"], r) for path in files for r in evaluate.read_csv(path)]


def first_part():
    rows = []
    for shift in experiment.CASES:
        for dataset in data.DATASETS:
            stored = evaluate.read_csv(RESULTS / "shift" / shift / f"{dataset}.csv")
            rows += [(shift, r) for r in stored if r["model"] != "ensemble"]
    return rows


def transformer():
    files = {shift: strong.FOLDER / f"{shift}.csv" for shift in experiment.CASES}
    return [(shift, r) for shift, path in files.items() for r in evaluate.read_csv(path)]


def new_images():
    return [(c, r) for c in real.CASES for r in evaluate.read_csv(real.FOLDER / f"{c}.csv")]


# the rows of each group of results and the function that computes one of them again
GROUPS = {
    "first part": (first_part, lambda case, row: repeat_shift(RESULTS / "shift", case, row)),
    "transformer": (transformer, lambda case, row: repeat_shift(strong.FOLDER, case, row)),
    "new images": (new_images, lambda case, row: repeat_real(row)),
    "alarm": (alarm_inputs, lambda case, row: repeat_alarm(row)),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--number", type=int, default=1, help="rows of each group")
    parser.add_argument("--group", choices=GROUPS)
    args = parser.parse_args()
    failed = False
    for name, (read, repeat) in GROUPS.items():
        if args.group not in (None, name):
            continue
        rows = read()
        for i in np.random.default_rng(args.seed).choice(len(rows), args.number, replace=False):
            case, row = rows[i]
            found = repeat(case, row)
            limits = ALARM_LIMITS if name == "alarm" else LIMITS
            wrong = any(found[m] > limit for m, limit in limits.items())
            failed |= wrong
            place = row.get("severity", row.get("split"))
            print(name, case, row["model"], place, found, "WRONG" if wrong else "ok", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
