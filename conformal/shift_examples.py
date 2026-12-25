"""Draw one test image of each data set under every shift and strength."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from conformal import data, shifts
from conformal.figures import FIGURES, TITLES

EXAMPLES = {"fashion": 0, "cifar10": 4000}


def main():
    FIGURES.mkdir(exist_ok=True)
    rows, columns = len(shifts.SHIFTS), 6
    figure = plt.figure(figsize=(11, 6.2), layout="constrained")
    for part, dataset in zip(figure.subfigures(1, 2), data.DATASETS, strict=True):
        image = data.load(dataset)[2][[EXAMPLES[dataset]]]
        axes = part.subplots(rows, columns)
        for row, name in zip(axes, shifts.SHIFTS, strict=True):
            for severity, axis in enumerate(row):
                pixels = shifts.apply(image, name, severity)[0].transpose(1, 2, 0)
                axis.imshow(pixels.squeeze(), cmap="gray", vmin=0, vmax=255)
                axis.set_xticks([])
                axis.set_yticks([])
            row[0].set_ylabel(name, fontsize=9)
        for severity, axis in enumerate(axes[0]):
            axis.set_title("clean" if severity == 0 else str(severity), fontsize=9)
        part.suptitle(TITLES[dataset], fontsize=10)
    figure.savefig(FIGURES / "shifts.png", dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    main()
