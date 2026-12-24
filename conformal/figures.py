"""Figures and tables of the clean-data results, drawn from the files in results/clean."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from conformal import calibration
from conformal.data import DATASETS
from conformal.evaluate import read_csv
from conformal.scores import SCORES
from conformal.train import RESULTS

FIGURES = Path("figures")
TITLES = {"fashion": "Fashion-MNIST", "cifar10": "CIFAR-10"}
COLOURS = {"lac": "#2a78d6", "aps": "#1baa7a", "raps": "#c2571a"}


def coverage_figure(results, path):
    """Coverage over the calibration and test splits, with the distribution theory expects."""
    rows = read_csv(results / "clean" / "splits.csv")
    size = 5000
    distribution = calibration.coverage_distribution(size, size, 0.1)
    edges = np.arange(0.8795, 0.9215, 0.003)
    counts = np.arange(round(edges[0] * size), round(edges[-1] * size) + 1)
    figure, axes = plt.subplots(2, 3, figsize=(9, 5), sharex=True, sharey=True)
    for row, dataset in zip(axes, DATASETS, strict=True):
        for axis, name in zip(row, SCORES, strict=True):
            values = [
                float(r["coverage"])
                for r in rows
                if r["dataset"] == dataset and r["score"] == name and r["model"] != "ensemble"
            ]
            axis.hist(values, edges, density=True, color=COLOURS[name], label="splits")
            axis.plot(counts / size, distribution.pmf(counts) * size, "k", lw=1.2, label="theory")
            axis.axvline(0.9, color="0.4", lw=0.8, ls="--")
            axis.set_title(f"{TITLES[dataset]}, {name.upper()}", fontsize=10)
            axis.spines[["top", "right"]].set_visible(False)
        row[0].set_ylabel("density")
    for axis in axes[-1]:
        axis.set_xlabel("coverage on the test half")
    axes[0, 0].legend(frameon=False, fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def class_figure(results, path):
    """Coverage of every class, averaged over splits and single models."""
    from conformal.data import CIFAR_CLASSES

    names = {
        "fashion": (
            "T-shirt", "trouser", "pullover", "dress", "coat",
            "sandal", "shirt", "sneaker", "bag", "boot",
        ),
        "cifar10": CIFAR_CLASSES,
    }  # fmt: skip
    rows = read_csv(results / "clean" / "classes.csv")
    figure, axes = plt.subplots(2, 1, figsize=(9, 6), sharey=True)
    for axis, dataset in zip(axes, DATASETS, strict=True):
        for offset, name in zip((-0.2, 0.0, 0.2), SCORES, strict=True):
            means = [
                np.mean(
                    [
                        float(r["coverage"])
                        for r in rows
                        if (r["dataset"], r["score"], r["class"]) == (dataset, name, str(k))
                        and r["model"] != "ensemble"
                    ]
                )
                for k in range(10)
            ]
            axis.plot(np.arange(10) + offset, means, "o", color=COLOURS[name], label=name.upper())
        axis.axhline(0.9, color="0.4", lw=0.8, ls="--")
        axis.set_xticks(range(10), names[dataset], fontsize=8)
        axis.set_title(TITLES[dataset], fontsize=10)
        axis.set_ylabel("coverage of the class")
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8, ncols=3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def table(results):
    """The summary as a Markdown table."""
    lines = [
        "| Data | Model | Score | Coverage | Set size | Worst class | Single label | Empty |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in read_csv(results / "clean" / "summary.csv"):
        model = "ensemble" if r["models"] == "ensemble" else f"mean of {r['count']}"
        lines.append(
            f"| {TITLES[r['dataset']]} | {model} | {r['score'].upper()} "
            f"| {100 * float(r['coverage']):.1f} % | {float(r['set_size']):.3f} "
            f"| {100 * float(r['worst_class_coverage']):.1f} % "
            f"| {100 * float(r['single_share']):.1f} % | {100 * float(r['empty_share']):.1f} % |"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    results = parser.parse_args().results
    FIGURES.mkdir(exist_ok=True)
    coverage_figure(results, FIGURES / "clean_coverage.png")
    class_figure(results, FIGURES / "clean_classes.png")
    print(table(results))


if __name__ == "__main__":
    main()
