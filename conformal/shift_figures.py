"""Figures and tables of one shift, drawn from the files in results/shift/<shift>.

python -m conformal.shift_figures noise
"""

import argparse

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from conformal import data, scores, shifts
from conformal.evaluate import read_csv
from conformal.figures import COLOURS, FIGURES, TITLES
from conformal.train import RESULTS, SEEDS

# method, labelled new images, colour, name
REPAIRS = (
    ("none", 0, "#555555", "no repair"),
    ("weighted", 0, "#2a78d6", "weighted"),
    ("labels", 100, "#c2571a", "100 new labels"),
)
STYLES = ((0, "-", "o", ""), (1, "--", "s", ", adapted BN"))


def find(rows, **wanted):
    """The single row with these values."""
    (row,) = [r for r in rows if all(r[k] == str(v) for k, v in wanted.items())]
    return row


def repair_figure(folder, path):
    """Coverage and set size against severity, for every score and three repairs."""
    rows = read_csv(folder / "summary.csv")
    figure, axes = plt.subplots(4, 3, figsize=(9, 10), sharex=True, sharey="row")
    panels = [(d, m) for d in data.DATASETS for m in ("coverage", "set_size")]
    for row, (dataset, measure) in zip(axes, panels, strict=True):
        for axis, score in zip(row, scores.SCORES, strict=True):
            for method, number, colour, label in REPAIRS:
                for adapted, line, marker, suffix in STYLES:
                    values = [
                        float(
                            find(
                                rows,
                                dataset=dataset,
                                severity=s,
                                adapted=adapted,
                                method=method,
                                labels=number,
                                score=score,
                            )[measure]
                        )
                        for s in range(6)
                    ]
                    axis.plot(
                        range(6), values, line, marker=marker, ms=3, color=colour,
                        label=label + suffix,
                    )  # fmt: skip
            if measure == "coverage":
                axis.axhline(0.9, color="0.6", lw=0.8, ls=":")
                axis.set_ylim(0, 1.02)
            axis.set_title(f"{TITLES[dataset]}, {score.upper()}", fontsize=9)
            axis.spines[["top", "right"]].set_visible(False)
        row[0].set_ylabel("coverage" if measure == "coverage" else "mean set size")
    for axis in axes[-1]:
        axis.set_xlabel("severity (0 = clean)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncols=3, frameon=False, fontsize=8)
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def stream_figure(folder, path):
    """Coverage in a sliding window over the two streams, averaged over the models."""
    curves = {
        d: [r for s in SEEDS[d] for r in read_csv(folder / f"{d}-seed{s}-curves.csv")]
        for d in data.DATASETS
    }
    streams = {"sudden": "noise arrives suddenly", "gradual": "noise grows in steps"}
    figure, axes = plt.subplots(2, 2, figsize=(9, 5.5), sharex=True, sharey=True)
    for row, dataset in zip(axes, data.DATASETS, strict=True):
        for axis, (stream, title) in zip(row, streams.items(), strict=True):
            for score in scores.SCORES:
                for method, line in (("none", "--"), ("aci", "-")):
                    values = {}
                    for r in curves[dataset]:
                        if (r["stream"], r["method"], r["score"]) == (stream, method, score):
                            values.setdefault(int(r["image"]), []).append(float(r["coverage"]))
                    label = score.upper() + (", adaptive" if method == "aci" else ", no repair")
                    axis.plot(
                        list(values),
                        [np.mean(v) for v in values.values()],
                        line,
                        color=COLOURS[score],
                        lw=1.3,
                        label=label,
                    )
            axis.axhline(0.9, color="0.6", lw=0.8, ls=":")
            axis.set_title(f"{TITLES[dataset]}, {title}", fontsize=9)
            axis.spines[["top", "right"]].set_visible(False)
        row[0].set_ylabel("coverage, last 100 images")
    for axis in axes[-1]:
        axis.set_xlabel("images seen")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncols=3, frameon=False, fontsize=8)
    figure.tight_layout(rect=(0, 0, 1, 0.91))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def table(folder, severity, score):
    """Coverage and set size of every repair at one severity, as a Markdown table."""
    rows = read_csv(folder / "summary.csv")
    methods = [("none", 0, "no repair"), ("weighted", 0, "weighted conformal")]
    methods += [("labels", n, f"{n} new labels") for n in (10, 20, 50, 100, 200)]
    lines = [
        "| Repair | BN adapted | Fashion-MNIST coverage | set size "
        "| CIFAR-10 coverage | set size |",
        "|---|---|---|---|---|---|",
    ]
    for adapted in (0, 1):
        for method, number, label in methods:
            cells = [label, "yes" if adapted else "no"]
            for dataset in data.DATASETS:
                r = find(
                    rows,
                    dataset=dataset,
                    severity=severity,
                    adapted=adapted,
                    method=method,
                    labels=number,
                    score=score,
                )
                cells += [f"{100 * float(r['coverage']):.1f} %", f"{float(r['set_size']):.2f}"]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("shift", choices=shifts.SHIFTS)
    shift = parser.parse_args().shift
    folder = RESULTS / "shift" / shift
    FIGURES.mkdir(exist_ok=True)
    repair_figure(folder, FIGURES / f"{shift}_repairs.png")
    stream_figure(folder, FIGURES / f"{shift}_stream.png")
    print(table(folder, 3, "lac"))


if __name__ == "__main__":
    main()
