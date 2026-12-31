"""Fit the predictors of the coverage, judge H7 and draw the figures.

    python -m conformal.alarm_report

Reads results/part2/alarm/<dataset>-<model>.csv, written by conformal/alarm.py, and needs no
network. A kind of shift is predicted by lines fitted to the other five kinds and clean images.
Label shift and the new image sets are predicted by lines fitted to all six kinds. The fit of a
model uses only its own rows. The rules are in docs/plan2.md.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binom, t

from conformal import alarm, data, predictors, shifts, strong
from conformal.evaluate import read_csv, write_csv
from conformal.figures import FIGURES

DIRECT = ("set_mass", "confident", "atc", "doc")
FITTED = ("distance", "size", "regression")
METHODS = (*DIRECT, *FITTED, "selected")
BASELINES = ("promise", "mean")
LABELLED = (20, 50, 100)  # labelled new images as a yardstick
NAMES = {
    "set_mass": "probability of the sets",
    "confident": "confident label",
    "atc": "thresholded confidence",
    "doc": "difference of confidences",
    "distance": "feature distance",
    "size": "change of set size",
    "regression": "regression on all",
    "selected": "selected (judged)",
    "promise": "always 90 %",
    "mean": "mean of fitting shifts",
    "labels_20": "20 labelled images",
    "labels_50": "50 labelled images",
    "labels_100": "100 labelled images",
}
PENALTIES = (0.001, 0.01, 0.1, 1.0, 10.0)
ALARM, BROKEN, FINE = 0.87, 0.85, 0.89
NUMBERS = tuple(str(n) for n in alarm.NUMBERS)
CASES = ("shifts", *shifts.SHIFTS, "label", "cifar10.1", "cifar10.2", "control")
GROUPS = {
    "resnet": lambda dataset, model: model != strong.NAME,
    "fashion": lambda dataset, model: dataset == "fashion",
    "cifar10": lambda dataset, model: dataset == "cifar10" and model != strong.NAME,
    "transformer": lambda dataset, model: model == strong.NAME,
}


def load(folder=alarm.FOLDER):
    """The rows of all models, with numbers as floats."""
    rows = []
    for dataset, name in alarm.MODELS:
        for r in read_csv(folder / f"{dataset}-{name}.csv"):
            for key, value in r.items():
                if key not in ("dataset", "model", "case", "n"):
                    r[key] = float(value) if value else None
            rows.append(r)
    return rows


def table_of(name, rows):
    """The variables of one fitted predictor."""
    column = {k: np.array([r[k] for r in rows]) for k in predictors.INPUTS}
    distance = np.log1p(column["distance"])
    if name == "distance":
        return distance[:, None]
    if name == "size":
        return np.stack([column["size_change"], column["empty_change"]], axis=1)
    reference = np.array([r["reference_coverage"] for r in rows])
    guesses = [column[k] - reference for k in DIRECT]
    changes = [distance, column["size_change"], column["empty_change"]]
    return np.stack(guesses + changes, axis=1)


def ridge(x, y, penalty):
    """A function that predicts from the variables, fitted with an L2 penalty."""
    mean, spread = x.mean(axis=0), x.std(axis=0) + 1e-9
    z = (x - mean) / spread
    weights = np.linalg.solve(z.T @ z + penalty * np.eye(z.shape[1]), z.T @ (y - y.mean()))
    return lambda new: (new - mean) / spread @ weights + y.mean()


def left_out_error(rows, predict):
    """Mean error when each kind in turn is left out of the fit. `predict(train, test)`."""
    errors = []
    for kind in sorted({r["case"] for r in rows} - {"clean"}):
        train = [r for r in rows if r["case"] != kind]
        test = [r for r in rows if r["case"] == kind]
        target = np.array([r["target"] for r in test])
        errors.append(np.abs(predict(train, test) - target).mean())
    return float(np.mean(errors))


def predict(name, train, test):
    """Predicted coverage of the test rows. Only the inputs of the test rows are read."""
    if name in DIRECT:
        found = np.array([r[name] for r in test])
    elif name == "promise":
        found = np.full(len(test), 0.9)
    elif name == "mean":
        found = np.full(len(test), np.mean([r["target"] for r in train]))
    else:
        penalty = 1e-9
        if name == "regression":
            errors = []
            for value in PENALTIES:

                def fixed(a, b, value=value):
                    y = np.array([r["target"] for r in a])
                    return ridge(table_of("regression", a), y, value)(table_of("regression", b))

                errors.append(left_out_error(train, fixed))
            penalty = PENALTIES[int(np.argmin(errors))]
        target = np.array([r["target"] for r in train])
        found = ridge(table_of(name, train), target, penalty)(table_of(name, test))
    return np.clip(found, 0, 1)


def choose(train):
    """The predictor with the smallest error when one of the fitting kinds is left out."""
    errors = {
        name: left_out_error(train, lambda a, b, name=name: predict(name, a, b))
        for name in (*DIRECT, *FITTED)
    }
    return min(errors, key=errors.get)


def predictions(rows):
    """One row for each row of the inputs, with the guess of every predictor."""
    groups = {}
    for r in rows:
        groups.setdefault((r["dataset"], r["model"], r["n"]), []).append(r)
    out = []
    for (dataset, model, number), own in groups.items():
        fitting = [r for r in own if r["case"] in ("clean", *shifts.SHIFTS)]
        parts = [
            ([r for r in fitting if r["case"] != kind], [r for r in own if r["case"] == kind])
            for kind in shifts.SHIFTS
        ]
        parts.append((fitting, [r for r in own if r["case"] not in shifts.SHIFTS]))
        for train, test in parts:
            chosen = choose(train)
            found = {name: predict(name, train, test) for name in (*DIRECT, *FITTED, *BASELINES)}
            found["selected"] = found[chosen]
            for i, r in enumerate(test):
                start = {"dataset": dataset, "model": model, "n": number}
                start |= {k: r[k] for k in ("case", "severity", "truth")}
                guesses = {name: float(found[name][i]) for name in (*METHODS, *BASELINES)}
                out.append(start | guesses | {"chosen": chosen})
        print(dataset, model, number, "fitted", flush=True)
    return out


def labelled_error(truth, number):
    """Expected error of the covered share of `number` labelled images."""
    counts = np.arange(number + 1)
    chance = binom.pmf(counts, number, np.asarray(truth)[:, None])
    return (chance * np.abs(counts / number - np.asarray(truth)[:, None])).sum(axis=1)


def in_case(row, case):
    if case == "shifts":
        return row["case"] in shifts.SHIFTS
    return row["case"] == case


def summarise(rows):
    """Error, bias and alarms for each group of models, case and predictor.

    For the image shifts together the half width is that of a 95 % t interval over the kinds.
    """
    out = []
    for group, belongs in GROUPS.items():
        for number in NUMBERS:
            own = [r for r in rows if r["n"] == number and belongs(r["dataset"], r["model"])]
            for case in CASES:
                found = [r for r in own if in_case(r, case)]
                if not found:
                    continue
                truth = np.array([r["truth"] for r in found])
                labelled = [f"labels_{n}" for n in LABELLED]
                for name in (*METHODS, *BASELINES, *labelled):
                    entry = {"models": group, "n": number, "case": case, "predictor": name}
                    if name in labelled:
                        error = labelled_error(truth, int(name.removeprefix("labels_")))
                        guess = None
                    else:
                        guess = np.array([r[name] for r in found])
                        error = np.abs(guess - truth)
                    entry["mae"] = float(error.mean())
                    entry["half_width"] = entry["lowest_model"] = entry["highest_model"] = ""
                    entry["bias"] = entry["missed"] = entry["false_alarm"] = ""
                    if case == "shifts":
                        kinds = np.array(
                            [error[[r["case"] == k for r in found]].mean() for k in shifts.SHIFTS]
                        )
                        half = t.ppf(0.975, len(kinds) - 1) * kinds.std(ddof=1)
                        entry["half_width"] = float(half / np.sqrt(len(kinds)))
                        models = {(r["dataset"], r["model"]) for r in found}
                        each = [
                            error[[(r["dataset"], r["model"]) == m for r in found]].mean()
                            for m in models
                        ]
                        entry["lowest_model"] = float(min(each))
                        entry["highest_model"] = float(max(each))
                    if guess is not None:
                        entry["bias"] = float((guess - truth).mean())
                        broken, fine = truth < BROKEN, truth >= FINE
                        if broken.any():
                            entry["missed"] = float((guess[broken] >= ALARM).mean())
                        if fine.any():
                            entry["false_alarm"] = float((guess[fine] < ALARM).mean())
                    out.append(entry)
    return out


def lookup(summary):
    keys = ("models", "n", "case", "predictor")
    return {tuple(r[k] for k in keys): r for r in summary}


def points(value):
    return f"{100 * value:.1f}"


def share(value):
    return "" if value == "" else f"{100 * value:.0f} %"


def main_table_text(table, number="all"):
    """Error and alarms of every predictor over the image shifts, as Markdown."""
    heads = [
        "Predictor",
        "residual networks: error",
        "bias",
        "missed",
        "false alarms",
        "transformer: error",
        "bias",
        "missed",
        "false alarms",
    ]
    lines = ["| " + " | ".join(heads) + " |", "|---" * len(heads) + "|"]
    for name in (*METHODS, *BASELINES, *(f"labels_{n}" for n in LABELLED)):
        cells = [NAMES[name]]
        for group in ("resnet", "transformer"):
            r = table[group, number, "shifts", name]
            bias = "" if r["bias"] == "" else f"{100 * r['bias']:+.1f}"
            cells += [
                f"{points(r['mae'])} ± {points(r['half_width'])}",
                bias,
                share(r["missed"]),
                share(r["false_alarm"]),
            ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


COLUMNS = (*shifts.SHIFTS, "label", "cifar10.1", "cifar10.2", "control")
COLUMN_TITLES = (*shifts.SHIFTS, "label shift", "CIFAR-10.1", "CIFAR-10.2", "control")


def case_table_text(table, group, number="all"):
    """Error of every predictor for each kind of shift, as Markdown."""
    lines = [
        "| Predictor | " + " | ".join(COLUMN_TITLES) + " |",
        "|---" * (len(COLUMNS) + 1) + "|",
    ]
    for name in (*METHODS, *BASELINES):
        cells = [points(table[group, number, c, name]["mae"]) for c in COLUMNS]
        lines.append("| " + " | ".join([NAMES[name], *cells]) + " |")
    return "\n".join(lines)


def number_table_text(table):
    """Error over the image shifts by the number of unlabelled images, as Markdown."""
    heads = [f"{g}: 100 | 500 | all" for g in ("residual networks", "transformer")]
    lines = ["| Predictor | " + " | ".join(heads) + " |", "|---" * 7 + "|"]
    for name in METHODS:
        cells = [
            points(table[group, number, "shifts", name]["mae"])
            for group in ("resnet", "transformer")
            for number in NUMBERS
        ]
        lines.append("| " + " | ".join([NAMES[name], *cells]) + " |")
    return "\n".join(lines)


SOURCES = {"shifts": "image shifts", "label": "label shift", "new": "new image sets"}
MARKS = {"shifts": ("o", "#2a78d6"), "label": ("s", "#c2571a"), "new": ("^", "#1baf7a")}


def source_of(case):
    """The colour of a case in the figure, or None if it is not drawn."""
    if case in shifts.SHIFTS:
        return "shifts"
    if case in data.NEW_SETS:
        return "new"
    return "label" if case == "label" else None


def scatter_figure(rows, path):
    """Predicted against true coverage, one panel per predictor."""
    figure, axes = plt.subplots(2, 4, figsize=(11, 6), sharex=True, sharey=True)
    own = [r for r in rows if r["n"] == "all" and r["model"] != strong.NAME]
    for axis, name in zip(axes.flat, METHODS, strict=True):
        for source, (mark, colour) in MARKS.items():
            found = [r for r in own if source_of(r["case"]) == source]
            axis.scatter(
                [r["truth"] for r in found],
                [r[name] for r in found],
                s=12,
                marker=mark,
                color=colour,
                alpha=0.6,
                linewidths=0,
                label=SOURCES[source],
            )
        axis.plot([0, 1], [0, 1], color="0.6", lw=0.8)
        axis.axhline(ALARM, color="0.6", lw=0.8, ls=":")
        axis.set_title(NAMES[name], fontsize=10)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_xlim(0, 1.02)
        axis.set_ylim(0, 1.02)
        axis.set_aspect("equal")
    for axis in axes[1]:
        axis.set_xlabel("true coverage")
    for axis in axes[:, 0]:
        axis.set_ylabel("predicted coverage")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncols=3, frameon=False, fontsize=9)
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def error_figure(table, path):
    """Error of every predictor for each kind of shift, as a table of shades."""
    names = (*METHODS, *BASELINES)
    figure, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    titles = {"resnet": "residual networks", "transformer": "transformer"}
    for axis, (group, title) in zip(axes, titles.items(), strict=True):
        values = 100 * np.array(
            [[table[group, "all", c, name]["mae"] for c in COLUMNS] for name in names]
        )
        axis.imshow(values, cmap="Blues", vmin=0, vmax=40, aspect="auto")
        for (i, j), value in np.ndenumerate(values):
            colour = "white" if value > 24 else "black"
            axis.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=8, color=colour)
        axis.set_yticks(range(len(names)), [NAMES[n] for n in names], fontsize=8)
        axis.set_title(f"mean error in points of coverage, {title}", fontsize=10)
        axis.axvline(len(shifts.SHIFTS) - 0.5, color="black", lw=1)
        axis.tick_params(length=0)
        axis.spines[:].set_visible(False)
    axes[1].set_xticks(range(len(COLUMNS)), COLUMN_TITLES, fontsize=8, rotation=30, ha="right")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def load_predictions(folder=alarm.FOLDER):
    """The stored predictions, with numbers as floats."""
    texts = ("dataset", "model", "n", "case", "chosen")
    return [
        {k: v if k in texts else float(v) for k, v in r.items()}
        for r in read_csv(folder / "predictions.csv")
    ]


def facts(rows):
    """Counts and means behind the sentences about the image shifts, for each group of models.

    `rows` are those of `load`.
    """
    out = {}
    for group in ("resnet", "transformer", "fashion"):
        found = [
            r
            for r in rows
            if r["n"] == "all" and r["case"] in shifts.SHIFTS and GROUPS[group](*key_of(r))
        ]
        truth, target, accuracy, confidence = (
            np.array([r[k] for r in found]) for k in ("truth", "target", "accuracy", "confidence")
        )
        worst = [r for r in found if r["case"] == "contrast" and r["severity"] == 5]
        out[group] = {
            "conditions": len(found),
            "broken": int((truth < BROKEN).sum()),
            "fine": int((truth >= FINE).sum()),
            "overconfidence": float((confidence - accuracy).mean()),
            "target_gap": float(np.abs(target - truth).mean()),
            "contrast_accuracy": float(np.mean([r["accuracy"] for r in worst])),
            "contrast_confidence": float(np.mean([r["confidence"] for r in worst])),
        }
    return out


def key_of(row):
    return row["dataset"], row["model"]


def main():
    rows = load()
    found = predictions(rows)
    write_csv(alarm.FOLDER / "predictions.csv", found)
    summary = summarise(found)
    write_csv(alarm.FOLDER / "summary.csv", summary)
    table = lookup(summary)
    scatter_figure(found, FIGURES / "alarm_scatter.png")
    error_figure(table, FIGURES / "alarm_errors.png")
    print(main_table_text(table), case_table_text(table, "resnet"), sep="\n\n")
    print(case_table_text(table, "transformer"), number_table_text(table), sep="\n\n")


if __name__ == "__main__":
    main()
