"""Tables, figures and the PDF of the report, from the files in results/.

    python -m conformal.report

Needs the typst package: pip install -e ".[report]". Intervals are 95 % t intervals over the
single models. The text of the report is paper/report.typ.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

from conformal import analysis, data, scores, shifts
from conformal.evaluate import read_csv
from conformal.figures import COLOURS, TITLES
from conformal.train import RESULTS

PAPER = Path("paper")
STEP = 0.05  # step size chosen on development streams (results/shift/settings.json)


def interval(values, scale=100, digits=1):
    """Mean and half width of the 95 % t interval, as text."""
    values = np.asarray(values, dtype=float)
    half = t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return f"{scale * values.mean():.{digits}f} ± {scale * half:.{digits}f}"


def per_model(rows, measure):
    """The mean of a measure for each model."""
    models = sorted({r["model"] for r in rows})
    return [np.mean([float(r[measure]) for r in rows if r["model"] == m]) for m in models]


def clean_table():
    rows = [["Data", "Score", "Coverage", "Set size", "Worst class"]]
    found = read_csv(RESULTS / "clean" / "summary.csv")
    for dataset in data.DATASETS:
        for score in scores.SCORES:
            (r,) = [
                r
                for r in found
                if (r["dataset"], r["models"], r["score"]) == (dataset, "single", score)
            ]
            cells = [TITLES[dataset], score.upper()]
            for measure, scale, digits in (
                ("coverage", 100, 1),
                ("set_size", 1, 2),
                ("worst_class_coverage", 100, 1),
            ):
                value = scale * float(r[measure])
                half = scale * float(r[f"{measure}_half_width"])
                cells.append(f"{value:.{digits}f} ± {half:.{digits}f}")
            rows.append(cells)
    return rows


def shift_table(rows, table):
    """LAC over the 30 image-shift conditions of each data set."""
    out = [["Repair", "BN"] + ["coverage", "set size", "restored"] * len(data.DATASETS)]
    methods = [("none", 0, "none"), ("weighted", 0, "weighted")]
    methods += [("labels", n, f"{n} labels") for n in (10, 50, 200)]
    for adapted, name in ((0, "no"), (1, "yes")):
        for method, number, label in methods:
            cells = [label, name]
            for dataset in data.DATASETS:
                key = (dataset, "single", str(adapted), method, str(number), "lac")
                found = [
                    r
                    for r in rows
                    if (
                        r["dataset"],
                        r["models"],
                        r["adapted"],
                        r["method"],
                        r["labels"],
                        r["score"],
                    )
                    == key
                    and r["shift"] in shifts.SHIFTS
                ]
                conditions = analysis.conditions_of(dataset)
                restored = sum(
                    analysis.restores(table[(*c, adapted, method, number, "lac")])
                    for c in conditions
                )
                cells += [
                    interval(per_model(found, "coverage")),
                    interval(per_model(found, "set_size"), 1, 2),
                    f"{restored}/{len(conditions)}",
                ]
            out.append(cells)
    return out


def label_table(table):
    """Label shift at the strongest ratio."""
    out = [["Data", "Repair", "Coverage", "Set size"]]
    methods = (
        ("none", 0, 0, "none"),
        ("weighted", 0, 0, "weighted"),
        ("none", 0, 1, "adapted BN"),
        ("labels", 50, 0, "50 labels"),
    )
    for dataset in data.DATASETS:
        for method, number, adapted, name in methods:
            r = table["label", dataset, 5, adapted, method, number, "lac"]
            out.append(
                [
                    TITLES[dataset],
                    name,
                    f"{100 * r['coverage']:.1f} ± {100 * r['coverage_half_width']:.1f}",
                    f"{r['set_size']:.2f} ± {r['set_size_half_width']:.2f}",
                ]
            )
    return out


def stream_table(streams):
    """Sudden streams with LAC, over the six shifts."""
    out = [["Data", "Method", "Coverage after", "Set size", "All labels"]]
    methods = (("none", 0.0, "none"), ("aci", 0.005, "0.005"), ("aci", STEP, str(STEP)))
    for dataset in data.DATASETS:
        for method, step, name in methods:
            found = [
                r
                for r in streams
                if (r["dataset"], r["images"], r["models"], r["stream"], r["score"])
                == (dataset, "test", "single", "sudden", "lac")
                and (r["method"], float(r["gamma"])) == (method, step)
            ]
            out.append(
                [
                    TITLES[dataset],
                    name,
                    interval(per_model(found, "coverage_after_half")),
                    interval(per_model(found, "set_size"), 1, 2),
                    f"{100 * np.mean(per_model(found, 'full_share')):.1f}",
                ]
            )
    return out


def severity_figure(table, path):
    """Coverage without repair against severity, averaged over the six image shifts."""
    figure, axes = plt.subplots(1, 2, figsize=(3.4, 1.9), sharey=True)
    for axis, dataset in zip(axes, data.DATASETS, strict=True):
        for score in scores.SCORES:
            values = [table["clean", dataset, 0, 0, "none", 0, score]["coverage"]]
            for severity in range(1, 6):
                conditions = analysis.conditions_of(dataset, (severity,))
                found = [table[(*c, 0, "none", 0, score)]["coverage"] for c in conditions]
                values.append(np.mean(found))
            axis.plot(range(6), values, marker="o", ms=2.5, color=COLOURS[score],
                      label=score.upper())  # fmt: skip
        axis.axhline(1 - analysis.ALPHA, color="0.6", lw=0.8, ls=":")
        axis.set_title(TITLES[dataset], fontsize=8)
        axis.set_xlabel("severity", fontsize=7)
        axis.tick_params(labelsize=7)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_ylim(0, 1.02)
    axes[0].set_ylabel("coverage, no repair", fontsize=7)
    axes[0].legend(frameon=False, fontsize=6.5, loc="lower left")
    figure.tight_layout()
    figure.savefig(path, dpi=300)
    plt.close(figure)


def load():
    """Rows of every shift, the lookup table of their averages and the stream rows."""
    rows = analysis.read("")
    table = analysis.lookup(analysis.average(rows, analysis.KEYS, analysis.MEASURES))
    return rows, table, analysis.read("-streams")


def tables():
    rows, table, streams = load()
    return {
        "clean": clean_table(),
        "shift": shift_table(rows, table),
        "label": label_table(table),
        "stream": stream_table(streams),
    }


def main():
    import typst

    figures = PAPER / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    _, table, _ = load()
    for dataset in data.DATASETS:
        path = figures / f"main_{dataset}.png"
        analysis.main_figure(table, dataset, path, size=(7.2, 4.8), dpi=300, legend_size=6.5)
    severity_figure(table, figures / "severity.png")
    (PAPER / "tables.json").write_text(json.dumps(tables(), indent=1) + "\n")
    typst.compile(str(PAPER / "report.typ"), output=str(PAPER / "report.pdf"), root=".")
    print("wrote", PAPER / "report.pdf")


if __name__ == "__main__":
    main()
