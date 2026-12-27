"""Statistics, figures, tables and the hypotheses, from the files in results/shift.

    python -m conformal.analysis

Averages are over the single models, with the half width of a 95 % t interval over them. The
ensemble is kept apart. A repair "restores coverage" in a condition (one data set, shift and
severity) if the average coverage there is at least 89 %. A condition is "broken" if coverage
without any repair is below that. The hypotheses are judged on the six image shifts. Label shift
is reported as its own case.
"""

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

from conformal import data, repairs, scores, shifts
from conformal.evaluate import ALPHA, CALIBRATION_SIZE, METRICS, SPLITS, read_csv, write_csv
from conformal.experiment import (
    CASES,
    FEW_LABELS,
    GAMMAS,
    LABEL_RATIOS,
    LABEL_TEST_SIZE,
    LABEL_UNLABELLED_SIZE,
    RECOVERED,
    SUDDEN_SEVERITY,
    WINDOW,
)
from conformal.figures import COLOURS, FIGURES, TITLES
from conformal.train import RESULTS

FOLDER = RESULTS / "shift"
MEASURES = (*METRICS, "full_share", "coverage_std")
STREAM_MEASURES = (
    "coverage",
    "coverage_after_half",
    "set_size",
    "full_share",
    "window_error",
    "lowest_window",
)
KEYS = ("shift", "dataset", "models", "severity", "adapted", "method", "labels", "score")
STREAM_KEYS = ("shift", "dataset", "models", "images", "stream", "method", "gamma", "score")
USEFUL_SIZE = 1.5  # sets up to this many times as large as with 200 new labels are still useful

# method, labelled new images, colour, name
REPAIRS = (
    ("none", 0, "#555555", "no repair"),
    ("weighted", 0, "#2a78d6", "weighted"),
    ("labels", 10, "#e3a018", "10 new labels"),
    ("labels", 50, "#c2571a", "50 new labels"),
    ("labels", 200, "#8a2f62", "200 new labels"),
)


def average(rows, keys, measures):
    """Mean of each group, with the half width of the 95 % t interval over its rows."""
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    out = []
    for key, group in groups.items():
        entry = dict(zip(keys, key, strict=True)) | {"count": len(group)}
        for measure in measures:
            values = [float(r[measure]) for r in group]
            entry[measure] = float(np.mean(values))
            half = ""
            if len(values) > 1:
                spread = np.std(values, ddof=1) / np.sqrt(len(values))
                half = float(t.ppf(0.975, len(values) - 1) * spread)
            entry[f"{measure}_half_width"] = half
        out.append(entry)
    return out


def read(suffix):
    """The rows of every shift and data set, marked as single model or ensemble."""
    rows = []
    for shift in CASES:
        for dataset in data.DATASETS:
            path = FOLDER / shift / f"{dataset}{suffix}.csv"
            if not path.exists():
                if suffix == "-streams" and shift in ("clean", "label"):
                    continue
                raise FileNotFoundError(path)
            for row in read_csv(path):
                models = "ensemble" if row["model"] == "ensemble" else "single"
                rows.append({"shift": shift, "models": models} | row)
    return rows


def choose_gamma(rows):
    """The step size with the smallest window error on the development streams."""
    errors = {}
    for r in rows:
        if r["images"] == "dev" and r["method"] == "aci" and r["models"] == "single":
            errors.setdefault(float(r["gamma"]), []).append(float(r["window_error"]))
    means = {gamma: float(np.mean(v)) for gamma, v in errors.items()}
    return min(means, key=means.get), means


def lookup(summary):
    """(shift, data set, severity, adapted, method, labels, score) to the single-model row."""
    table = {}
    for r in summary:
        if r["models"] == "single":
            key = (r["shift"], r["dataset"], int(r["severity"]), int(r["adapted"]))
            table[(*key, r["method"], int(r["labels"]), r["score"])] = r
    return table


def conditions_of(dataset, severities=range(1, 6)):
    return [(shift, dataset, severity) for shift in shifts.SHIFTS for severity in severities]


def restores(row):
    return row["coverage"] >= RECOVERED


def hypothesis_1(rows, table):
    """Without repair: how far coverage falls, for each score."""
    out = []
    for dataset in data.DATASETS:
        per_model = {}
        for r in rows:
            if (r["dataset"], r["method"], r["adapted"]) != (dataset, "none", "0"):
                continue
            if r["models"] == "single" and r["shift"] in shifts.SHIFTS:
                per_model.setdefault((r["score"], r["model"]), []).append(float(r["coverage"]))
        models = sorted({m for _, m in per_model})
        means = {s: np.array([np.mean(per_model[s, m]) for m in models]) for s in scores.SCORES}
        values = {f"coverage_{s}": means[s] for s in scores.SCORES}
        values |= {f"lac_minus_{s}": means["lac"] - means[s] for s in ("aps", "raps")}
        for name, v in values.items():
            half = t.ppf(0.975, len(v) - 1) * np.std(v, ddof=1) / np.sqrt(len(v))
            out.append(entry("H1", dataset, name, float(v.mean()), float(half)))
        for s in scores.SCORES:
            found = [table[(*c, 0, "none", 0, s)]["coverage"] for c in conditions_of(dataset)]
            out.append(entry("H1", dataset, f"below_85_{s}", sum(v < 0.85 for v in found)))
            out.append(entry("H1", dataset, f"broken_{s}", sum(v < RECOVERED for v in found)))
    return out


def hypothesis_2(table, score="lac"):
    """Weighted conformal prediction in the broken conditions, mild and strong."""
    out = []
    for dataset in data.DATASETS:
        for group, severities in (("mild", (1, 2)), ("middle", (3,)), ("strong", (4, 5))):
            broken = [
                c
                for c in conditions_of(dataset, severities)
                if not restores(table[(*c, 0, "none", 0, score)])
            ]
            restored = [c for c in broken if restores(table[(*c, 0, "weighted", 0, score)])]
            useful = [
                c
                for c in restored
                if table[(*c, 0, "weighted", 0, score)]["set_size"]
                <= USEFUL_SIZE * table[(*c, 0, "labels", 200, score)]["set_size"]
            ]
            for name, found in (("broken", broken), ("restored", restored), ("useful", useful)):
                out.append(entry("H2", dataset, f"{group}_{name}", len(found)))
    return out


def beaten(table, condition, adapted, score="lac"):
    """Whether a repair without labels restores coverage with smaller sets than 50 labels."""
    size = table[(*condition, adapted, "labels", 50, score)]["set_size"]
    free = [(0, "weighted"), (1, "none"), (1, "weighted")]
    rows = [table[(*condition, a, method, 0, score)] for a, method in free]
    return any(restores(r) and r["set_size"] < size for r in rows)


def hypothesis_3(table, score="lac"):
    out = []
    for dataset in data.DATASETS:
        everything = conditions_of(dataset)
        broken = [c for c in everything if not restores(table[(*c, 0, "none", 0, score)])]
        for adapted, suffix in ((0, ""), (1, "_adapted")):
            found = [c for c in everything if restores(table[(*c, adapted, "labels", 50, score)])]
            lost = [c for c in broken if beaten(table, c, adapted, score)]
            out.append(entry("H3", dataset, f"labels_restore{suffix}", len(found)))
            out.append(entry("H3", dataset, f"labels_beaten{suffix}", len(lost)))
        out.append(entry("H3", dataset, "conditions", len(everything)))
        out.append(entry("H3", dataset, "broken", len(broken)))
    return out


def hypothesis_4(table, score="lac"):
    """Set size with and without adapted batch normalisation, method by method."""
    out = []
    methods = (("none", 0), ("weighted", 0), ("labels", 50), ("labels", 200))
    for dataset in data.DATASETS:
        for method, number in methods:
            name = f"{method}{number or ''}"
            pairs = [
                [table[(*c, a, method, number, score)] for a in (0, 1)]
                for c in conditions_of(dataset)
            ]
            smaller = sum(b["set_size"] < a["set_size"] for a, b in pairs)
            ratio = float(np.mean([b["set_size"] / a["set_size"] for a, b in pairs]))
            out.append(entry("H4", dataset, f"{name}_smaller", smaller))
            out.append(entry("H4", dataset, f"{name}_size_ratio", ratio))
            for adapted, suffix in ((0, "plain"), (1, "adapted")):
                count = sum(restores(pair[adapted]) for pair in pairs)
                out.append(entry("H4", dataset, f"{name}_restores_{suffix}", count))
    return out


def entry(hypothesis, dataset, quantity, value, half_width=""):
    return {
        "hypothesis": hypothesis,
        "dataset": dataset,
        "quantity": quantity,
        "value": value,
        "half_width": half_width,
    }


def main_figure(table, dataset, path, size=(10, 5.4), dpi=150, legend_size=8):
    """Coverage against set size for every repair, one panel per shift, severity 3, LAC."""
    figure, axes = plt.subplots(2, 4, figsize=size, sharex=True, sharey=True)
    names = [*shifts.SHIFTS, "label"]
    for axis, shift in zip(axes.flat, names, strict=False):
        for method, number, colour, label in REPAIRS:
            for adapted, marker, face, suffix in ((0, "o", colour, ""), (1, "s", "none", ", BN")):
                r = table[shift, dataset, 3, adapted, method, number, "lac"]
                axis.errorbar(
                    r["set_size"],
                    r["coverage"],
                    xerr=r["set_size_half_width"],
                    yerr=r["coverage_half_width"],
                    fmt=marker,
                    ms=6 if adapted else 5,
                    color=colour,
                    mfc=face,
                    elinewidth=0.8,
                    label=label + (" + adapted BN" if suffix else ""),
                )
        axis.axhline(1 - ALPHA, color="0.6", lw=0.8, ls=":")
        axis.set_title("label shift" if shift == "label" else shift, fontsize=10)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_xlim(0, 10.4)
        axis.set_ylim(0, 1.04)
    last = axes.flat[-1]
    last.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    last.legend(handles, labels, loc="center", frameon=False, fontsize=legend_size)
    for axis in axes[:, 0]:
        axis.set_ylabel("coverage")
    for axis in (*axes[1, :3], axes[0, 3]):
        axis.set_xlabel("mean set size")
        axis.tick_params(labelbottom=True)
    figure.suptitle(f"{TITLES[dataset]}, severity 3, LAC", fontsize=11)
    figure.tight_layout()
    figure.savefig(path, dpi=dpi)
    plt.close(figure)


def severity_figure(table, path):
    """Coverage without repair against severity, for every score."""
    names = [*shifts.SHIFTS, "label"]
    figure, axes = plt.subplots(2, 7, figsize=(13, 4.6), sharex=True, sharey=True)
    for row, dataset in zip(axes, data.DATASETS, strict=True):
        for axis, shift in zip(row, names, strict=True):
            for score in scores.SCORES:
                values = []
                for severity in range(6):
                    source = "clean" if severity == 0 and shift != "label" else shift
                    values.append(table[source, dataset, severity, 0, "none", 0, score]["coverage"])
                axis.plot(
                    range(6), values, marker="o", ms=3, color=COLOURS[score], label=score.upper()
                )
            axis.axhline(1 - ALPHA, color="0.6", lw=0.8, ls=":")
            title = "label shift" if shift == "label" else shift
            axis.set_title(f"{TITLES[dataset]}, {title}", fontsize=8)
            axis.spines[["top", "right"]].set_visible(False)
            axis.set_ylim(0, 1.02)
        row[0].set_ylabel("coverage, no repair")
    for axis in axes[-1]:
        axis.set_xlabel("severity")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower left")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def stream_figure(gamma, path):
    """Coverage in a sliding window when a shift arrives suddenly."""
    figure, axes = plt.subplots(2, 6, figsize=(13, 4.8), sharex=True, sharey=True)
    for row, dataset in zip(axes, data.DATASETS, strict=True):
        for axis, shift in zip(row, shifts.SHIFTS, strict=True):
            curves = read_csv(FOLDER / shift / f"{dataset}-curves.csv")
            for score in scores.SCORES:
                for method, step, line in (("none", 0.0, "--"), ("aci", gamma, "-")):
                    points = [
                        (int(r["image"]), float(r["coverage"]))
                        for r in curves
                        if (r["stream"], r["method"], r["score"]) == ("sudden", method, score)
                        and float(r["gamma"]) == step
                    ]
                    name = score.upper() + (", adaptive" if method == "aci" else ", no repair")
                    axis.plot(*zip(*points, strict=True), line, color=COLOURS[score], label=name)
            axis.axhline(1 - ALPHA, color="0.6", lw=0.8, ls=":")
            axis.set_title(f"{TITLES[dataset]}, {shift}", fontsize=8)
            axis.spines[["top", "right"]].set_visible(False)
            axis.set_ylim(0, 1.02)
        row[0].set_ylabel(f"coverage, last {WINDOW} images")
    for axis in axes[-1]:
        axis.set_xlabel("images seen")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncols=6, frameon=False, fontsize=8)
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def results_table(table, score="lac"):
    """Every repair over the 30 image-shift conditions of each data set, as Markdown."""
    lines = [
        "| Repair | BN adapted | Fashion-MNIST coverage | lowest | restored | set size "
        "| CIFAR-10 coverage | lowest | restored | set size |",
        "|---" * 10 + "|",
    ]
    methods = [("none", 0, "no repair"), ("weighted", 0, "weighted conformal")]
    methods += [("labels", n, f"{n} new labels") for n in FEW_LABELS]
    for adapted in (0, 1):
        for method, number, label in methods:
            cells = [label, "yes" if adapted else "no"]
            for dataset in data.DATASETS:
                found = [
                    table[(*c, adapted, method, number, score)] for c in conditions_of(dataset)
                ]
                coverage = [r["coverage"] for r in found]
                cells += [
                    f"{100 * np.mean(coverage):.1f} %",
                    f"{100 * min(coverage):.1f} %",
                    f"{sum(restores(r) for r in found)}/{len(found)}",
                    f"{np.mean([r['set_size'] for r in found]):.2f}",
                ]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def stream_table(streams, gamma, score="lac"):
    """Streams over all six shifts, for no repair and two step sizes."""
    lines = [
        "| Data | Method | Sudden: coverage after the change | lowest window "
        "| recovery, median images | recovered | set size | all ten labels | Gradual: coverage |",
        "|---" * 9 + "|",
    ]
    settings = [("none", 0.0, "no repair")]
    settings += [("aci", g, f"adaptive, step {g}") for g in sorted({0.005, gamma})]
    for dataset in data.DATASETS:
        for method, step, label in settings:
            found = [
                r
                for r in streams
                if (r["dataset"], r["images"], r["models"]) == (dataset, "test", "single")
                and (r["method"], r["score"], float(r["gamma"])) == (method, score, step)
            ]
            sudden = [r for r in found if r["stream"] == "sudden"]
            gradual = [r for r in found if r["stream"] == "gradual"]
            times = [int(r["recovery"]) for r in sudden if r["recovery"] != "never"]
            after = np.mean([float(r["coverage_after_half"]) for r in sudden])
            lowest = np.mean([float(r["lowest_window"]) for r in sudden])
            cells = [
                TITLES[dataset],
                label,
                f"{100 * after:.1f} %",
                f"{100 * lowest:.1f} %",
                f"{np.median(times):.0f}" if times else "-",
                f"{len(times)}/{len(sudden)}",
                f"{np.mean([float(r['set_size']) for r in sudden]):.2f}",
                f"{100 * np.mean([float(r['full_share']) for r in sudden]):.1f} %",
                f"{100 * np.mean([float(r['coverage']) for r in gradual]):.1f} %",
            ]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def label_table(table, score="lac"):
    """Label shift at the three strongest ratios."""
    cases = [(3, "10"), (4, "20"), (5, "50")]
    lines = [
        "| Data | Repair | " + " | ".join(f"ratio {r}: coverage / size" for _, r in cases) + " |",
        "|---" * 5 + "|",
    ]
    methods = (("none", 0, 0), ("weighted", 0, 0), ("none", 0, 1), ("labels", 50, 0))
    names = ("no repair", "weighted conformal", "adapted BN", "50 new labels")
    for dataset in data.DATASETS:
        for (method, number, adapted), name in zip(methods, names, strict=True):
            cells = [TITLES[dataset], name]
            for severity, _ in cases:
                r = table["label", dataset, severity, adapted, method, number, score]
                cells.append(f"{100 * r['coverage']:.1f} % / {r['set_size']:.2f}")
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    rows = read("")
    summary = average(rows, KEYS, MEASURES)
    write_csv(FOLDER / "summary.csv", summary)
    conditions = read("-conditions")
    write_csv(
        FOLDER / "conditions.csv",
        average(
            conditions,
            ("shift", "dataset", "models", "severity", "adapted"),
            ("accuracy", "effective_size", "domain_log_loss"),
        ),
    )
    streams = read("-streams")
    gamma, errors = choose_gamma(streams)
    write_csv(FOLDER / "streams.csv", average(streams, STREAM_KEYS, STREAM_MEASURES))

    table = lookup(summary)
    found = hypothesis_1(rows, table) + hypothesis_2(table) + hypothesis_3(table)
    write_csv(FOLDER / "hypotheses.csv", found + hypothesis_4(table))

    fixed = {
        "alpha": ALPHA,
        "splits": SPLITS,
        "calibration_size": CALIBRATION_SIZE,
        "strengths": shifts.STRENGTHS,
        "label_ratios": LABEL_RATIOS,
        "label_test_size": LABEL_TEST_SIZE,
        "label_unlabelled_size": LABEL_UNLABELLED_SIZE,
        "few_labels": FEW_LABELS,
        "unlabelled_new_images": data.DEV_SIZE,
        "domain_penalties": repairs.L2_PENALTIES,
        "gammas": GAMMAS,
        "gamma_chosen_on_development_streams": gamma,
        "development_window_error": errors,
        "window": WINDOW,
        "recovered_at": RECOVERED,
        "sudden_severity": SUDDEN_SEVERITY,
        "shift_seeds": {"unlabelled": 0, "test_images": 1},
    }
    (FOLDER / "settings.json").write_text(json.dumps(fixed, indent=2) + "\n")

    FIGURES.mkdir(exist_ok=True)
    for dataset in data.DATASETS:
        main_figure(table, dataset, FIGURES / f"main_{dataset}.png")
    severity_figure(table, FIGURES / "severity.png")
    stream_figure(gamma, FIGURES / "streams.png")
    print(results_table(table), stream_table(streams, gamma), label_table(table), sep="\n\n")
    print("\nchosen step size", gamma, errors)
    for r in found + hypothesis_4(table):
        print(r["hypothesis"], r["dataset"], r["quantity"], r["value"], r["half_width"])


if __name__ == "__main__":
    main()
