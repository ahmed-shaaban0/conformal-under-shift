"""Statistics, hypotheses H5 and H6, figures and tables, from the files in results/part2.

    python -m conformal.part2

On the newly collected images the intervals are over the images: the coverage of an image is first
averaged over the divisions and over the three residual networks, and the 95 % interval is 1.96
standard errors of the mean of these values. Thresholds from clean images add the chance of the
10,000 images they come from. Under the image shifts the intervals are 95 % t intervals over the
six kinds of shift.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

from conformal import analysis, experiment, real, scores, shifts, strong
from conformal.evaluate import ALPHA, METRICS, read_csv, write_csv
from conformal.figures import FIGURES
from conformal.train import RESULTS

FOLDER = RESULTS / "part2"
GROUPS = {"resnet": slice(0, 3), "ensemble": slice(3, 4), "transformer": slice(4, 5)}
TITLES = {"resnet": "residual networks", "ensemble": "their ensemble", "transformer": "transformer"}
SET_TITLES = {"control": "CIFAR-10 (control)", "cifar10.1": "CIFAR-10.1", "cifar10.2": "CIFAR-10.2"}
COLOURS = {"resnet": "#2a78d6", "transformer": "#c2571a"}
SMALLER = 0.95  # adapted statistics help if they make the sets at least 5 % smaller,
GAIN = 0.01  # or raise the coverage without other repair by one point more than in the control


def load_images(case, folder=real.FOLDER):
    """Coverage and set size of each image: (models, adapted, methods, scores, images)."""
    with np.load(folder / f"{case}-images.npz") as saved:
        return saved["covered"], saved["size"]


def mean_and_error(values):
    """Mean over the images and its standard error."""
    return float(values.mean()), float(values.std(ddof=1) / np.sqrt(len(values)))


def real_summary():
    """One row per set, group of models, adaptation, method and score."""
    rows = []
    for case in real.CASES:
        covered, size = load_images(case)
        stored = read_csv(real.FOLDER / f"{case}.csv")
        spread = {}
        for r in stored:
            key = (r["model"], int(r["adapted"]), r["method"], int(r["labels"]), r["score"])
            spread.setdefault(key, []).append(float(r["coverage"]))
        for group, part in GROUPS.items():
            for adapted in (0, 1):
                for i, (method, number) in enumerate(real.METHODS):
                    for s, score in enumerate(scores.SCORES):
                        of_models = covered[part, adapted, i, s].mean(axis=1)
                        mean, error = mean_and_error(covered[part, adapted, i, s].mean(axis=0))
                        if method != "labels":
                            error = np.hypot(error, np.sqrt(ALPHA * (1 - ALPHA) / 10000))
                        width, width_error = mean_and_error(size[part, adapted, i, s].mean(axis=0))
                        keys = [(m, adapted, method, number, score) for m in real.MODELS[part]]
                        rows.append(
                            {
                                "set": case,
                                "models": group,
                                "adapted": adapted,
                                "method": method,
                                "labels": number,
                                "score": score,
                                "coverage": mean,
                                "coverage_half_width": float(1.96 * error),
                                "lowest_model": float(of_models.min()),
                                "highest_model": float(of_models.max()),
                                "set_size": width,
                                "set_size_half_width": 1.96 * width_error,
                                "coverage_std": float(
                                    np.mean([np.std(spread[k], ddof=1) for k in keys])
                                ),
                            }
                        )
    return rows


def real_lookup(rows):
    keys = ("set", "models", "adapted", "method", "labels", "score")
    return {tuple(r[k] for k in keys): r for r in rows}


def accuracies():
    """Mean accuracy of each group on each set, before and after adapting."""
    found = {}
    for case in real.CASES:
        rows = read_csv(real.FOLDER / f"{case}-conditions.csv")
        for group, part in GROUPS.items():
            for adapted in (0, 1):
                found[case, group, adapted] = float(
                    np.mean(
                        [
                            float(r["accuracy"])
                            for r in rows
                            if r["model"] in real.MODELS[part] and r["adapted"] == str(adapted)
                        ]
                    )
                )
    return found


def adaptation_gain(case, group, score="lac"):
    """Change of the coverage without other repair when the statistics are adapted."""
    covered = load_images(case)[0][GROUPS[group], :, 0, scores.SCORES.index(score)].mean(axis=0)
    return mean_and_error(covered[1] - covered[0])


def hypothesis_5(table):
    """Coverage without repair, with 50 labels, and the gain from adapted statistics."""
    out = []
    for group in GROUPS:
        control, control_error = adaptation_gain("control", group)
        for case in real.CASES:
            plain = table[case, group, 0, "none", 0, "lac"]
            few = [table[case, group, a, "labels", 50, "lac"] for a in (0, 1)]
            gain, error = adaptation_gain(case, group)
            values = {
                "coverage": (plain["coverage"], plain["coverage_half_width"]),
                "coverage_50_labels": (few[0]["coverage"], few[0]["coverage_half_width"]),
                "adapted_gain": (gain, 1.96 * error),
                "size_ratio_50_labels": (few[1]["set_size"] / few[0]["set_size"], ""),
            }
            if case != "control":
                half = 1.96 * float(np.hypot(error, control_error))
                values["adapted_gain_over_control"] = (gain - control, half)
            out += [entry("H5", case, group, k, *v) for k, v in values.items()]
    return out


def adaptation_helps(found, case, group="resnet"):
    """The rule of the plan, applied to the rows of `hypothesis_5`."""
    values = {r["quantity"]: r["value"] for r in found if (r["case"], r["models"]) == (case, group)}
    return values["adapted_gain_over_control"] >= GAIN or values["size_ratio_50_labels"] <= SMALLER


def entry(hypothesis, case, models, quantity, value, half_width=""):
    return {
        "hypothesis": hypothesis,
        "case": case,
        "models": models,
        "quantity": quantity,
        "value": value,
        "half_width": half_width,
    }


def shift_lookup():
    """(models, shift, severity, adapted, method, labels, score) to coverage and set size.

    The rows of the residual networks are those of the first part.
    """
    table = {}
    for r in read_csv(RESULTS / "shift" / "summary.csv"):
        if (r["dataset"], r["models"]) == ("cifar10", "single"):
            table[("resnet", *shift_key(r))] = {m: float(r[m]) for m in METRICS}
    for shift in experiment.CASES:
        for r in read_csv(strong.FOLDER / f"{shift}.csv"):
            r["shift"] = shift
            table[("transformer", *shift_key(r))] = {m: float(r[m]) for m in METRICS}
    return table


def shift_key(row):
    numbers = int(row["severity"]), int(row["adapted"])
    return row["shift"], *numbers, row["method"], int(row["labels"]), row["score"]


CONDITIONS = [(shift, severity) for shift in shifts.SHIFTS for severity in range(1, 6)]


def over_kinds(table, group, adapted, method, labels, measure, score="lac"):
    """Mean over the 30 conditions, with the 95 % t interval over the six kinds of shift."""
    kinds = [
        np.mean([table[group, s, v, adapted, method, labels, score][measure] for v in range(1, 6)])
        for s in shifts.SHIFTS
    ]
    half = t.ppf(0.975, len(kinds) - 1) * np.std(kinds, ddof=1) / np.sqrt(len(kinds))
    return float(np.mean(kinds)), float(half)


def hypothesis_6(table, real_table):
    """Set sizes with 50 labels in every condition, and the coverage without repair."""
    out = []
    pairs = {
        f"{s}-{v}": [table[g, s, v, 0, "labels", 50, "lac"]["set_size"] for g in COLOURS]
        for s, v in [("clean", 0), *CONDITIONS]
    }
    for case in real.CASES[1:]:
        pairs[case] = [real_table[case, g, 0, "labels", 50, "lac"]["set_size"] for g in COLOURS]
    smaller = [b < a for a, b in pairs.values()]
    out.append(entry("H6", "all", "both", "conditions", len(pairs)))
    out.append(entry("H6", "all", "both", "transformer_smaller", sum(smaller)))
    for name, (a, b) in pairs.items():
        out.append(entry("H6", name, "both", "size_ratio_50_labels", b / a))
    for group in COLOURS:
        for score in scores.SCORES:
            value = over_kinds(table, group, 0, "none", 0, "coverage", score)
            out.append(entry("H6", "image shifts", group, f"coverage_{score}", *value))
    return out


def real_table_text(table, score="lac"):
    """Every repair on the new sets, as Markdown."""
    heads = [f"{SET_TITLES[c]}: coverage | set size" for c in real.CASES]
    lines = ["| Models | Adapted | Repair | " + " | ".join(heads) + " |", "|---" * 9 + "|"]
    for group in ("resnet", "transformer"):
        for adapted in (0, 1):
            yes = "yes" if adapted else "no"
            for method, number, name in REPAIRS:
                cells = [TITLES[group], yes, name]
                for case in real.CASES:
                    r = table[case, group, adapted, method, number, score]
                    half = 100 * r["coverage_half_width"]
                    cells += [f"{100 * r['coverage']:.1f} ± {half:.1f} %", f"{r['set_size']:.2f}"]
                lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


REPAIRS = (
    ("none", 0, "no repair"),
    ("weighted", 0, "weighted conformal"),
    ("labels", 10, "10 new labels"),
    ("labels", 50, "50 new labels"),
    ("labels", 200, "200 new labels"),
)


def accuracy_table_text(accuracy):
    """Accuracy of each group of models before its statistics are adapted, as Markdown."""
    lines = ["| Models | " + " | ".join(SET_TITLES.values()) + " |", "|---" * 4 + "|"]
    for group, title in TITLES.items():
        cells = [f"{100 * accuracy[case, group, 0]:.1f} %" for case in real.CASES]
        lines.append("| " + " | ".join([title, *cells]) + " |")
    return "\n".join(lines)


def shift_table_text(table, score="lac"):
    """Every repair over the 30 image shifts for both kinds of network, as Markdown."""
    heads = [f"{TITLES[g]}: coverage | lowest | restored | set size" for g in COLOURS]
    lines = ["| Repair | Adapted | " + " | ".join(heads) + " |", "|---" * 10 + "|"]
    for adapted in (0, 1):
        for method, number, name in REPAIRS:
            cells = [name, "yes" if adapted else "no"]
            for group in COLOURS:
                found = [table[(group, *c, adapted, method, number, score)] for c in CONDITIONS]
                coverage = [r["coverage"] for r in found]
                cells += [
                    f"{100 * np.mean(coverage):.1f} %",
                    f"{100 * min(coverage):.1f} %",
                    f"{sum(c >= experiment.RECOVERED for c in coverage)}/{len(found)}",
                    f"{np.mean([r['set_size'] for r in found]):.2f}",
                ]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def stream_table_text(score="lac"):
    """Adaptive inference on streams that change from CIFAR-10 to the new images."""
    heads = [f"{SET_TITLES[c]}: after the change | set size" for c in real.CASES]
    lines = ["| Models | Method | " + " | ".join(heads) + " |", "|---" * 8 + "|"]
    names = {0.0: "no repair"} | {g: f"adaptive, step {g}" for g in real.GAMMAS}
    rows = {case: read_csv(real.FOLDER / f"{case}-streams.csv") for case in real.CASES}
    for group in ("resnet", "transformer"):
        for gamma, name in names.items():
            cells = [TITLES[group], name]
            for case in real.CASES:
                found = [
                    r
                    for r in rows[case]
                    if r["model"] in real.MODELS[GROUPS[group]]
                    and (r["score"], float(r["gamma"])) == (score, gamma)
                ]
                after, size = (
                    np.mean([float(r[k]) for r in found])
                    for k in ("coverage_after", "set_size_after")
                )
                cells += [f"{100 * after:.1f} %", f"{size:.2f}"]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def real_figure(table, path):
    """Coverage against set size on the control and the new sets, for both kinds of network."""
    figure, axes = plt.subplots(2, 3, figsize=(10, 6), sharex=True, sharey=True)
    for row, group in zip(axes, ("resnet", "transformer"), strict=True):
        for axis, case in zip(row, real.CASES, strict=True):
            for method, number, colour, label in analysis.REPAIRS:
                for adapted in (0, 1):
                    r = table[case, group, adapted, method, number, "lac"]
                    axis.errorbar(
                        r["set_size"],
                        r["coverage"],
                        xerr=r["set_size_half_width"],
                        yerr=r["coverage_half_width"],
                        fmt="s" if adapted else "o",
                        ms=5 if adapted else 6,
                        color=colour,
                        mfc="none" if adapted else colour,
                        elinewidth=0.8,
                        label=label + (", adapted" if adapted else ""),
                    )
            axis.axhline(1 - ALPHA, color="0.6", lw=0.8, ls=":")
            axis.set_title(f"{SET_TITLES[case]}, {TITLES[group]}", fontsize=9)
            axis.spines[["top", "right"]].set_visible(False)
            axis.set_xlabel("mean set size")
            axis.tick_params(labelbottom=True)
        row[0].set_ylabel("coverage")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncols=5, frameon=False, fontsize=8)
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def transformer_figure(table, path):
    """Coverage without repair, and set size with 50 labels, against severity."""
    figure, axes = plt.subplots(2, 6, figsize=(13, 4.8), sharex=True, sharey="row")
    rows = (("none", 0, "coverage"), ("labels", 50, "set_size"))
    for row, (method, number, measure) in zip(axes, rows, strict=True):
        for axis, shift in zip(row, shifts.SHIFTS, strict=True):
            for group, colour in COLOURS.items():
                for adapted, line in ((0, "-"), (1, "--")):
                    points = [("clean" if v == 0 else shift, v) for v in range(6)]
                    values = [table[(group, *p, adapted, method, number, "lac")] for p in points]
                    label = TITLES[group] + (", adapted" if adapted else "")
                    values = [v[measure] for v in values]
                    axis.plot(range(6), values, line, marker="o", ms=3, color=colour, label=label)
            axis.spines[["top", "right"]].set_visible(False)
            axis.set_ylim(0, 1.02 if measure == "coverage" else 9)
            if measure == "coverage":
                axis.axhline(1 - ALPHA, color="0.6", lw=0.8, ls=":")
                axis.set_title(shift, fontsize=10)
            else:
                axis.set_xlabel("severity")
    axes[0, 0].set_ylabel("coverage, no repair")
    axes[1, 0].set_ylabel("set size, 50 new labels")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncols=4, frameon=False, fontsize=9)
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    summary = real_summary()
    write_csv(real.FOLDER / "summary.csv", summary)
    table, shifted = real_lookup(summary), shift_lookup()
    found = hypothesis_5(table) + hypothesis_6(shifted, table)
    write_csv(FOLDER / "hypotheses.csv", found)
    real_figure(table, FIGURES / "real.png")
    transformer_figure(shifted, FIGURES / "transformer.png")
    texts = accuracy_table_text(accuracies()), real_table_text(table), shift_table_text(shifted)
    print(*texts, stream_table_text(), sep="\n\n")
    for r in found:
        print(*r.values())
    for case in real.CASES[1:]:
        print("adapted statistics help on", case, adaptation_helps(found, case))


if __name__ == "__main__":
    main()
