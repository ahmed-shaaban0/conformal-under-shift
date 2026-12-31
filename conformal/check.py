"""Check every number in the README, the result pages and the report against the result files.

    python -m conformal.check

Each number must be part of a phrase or table line that is built here from results/ and from the
settings in the code. The check fails on a phrase that is missing from its text, on a number that
no phrase accounts for, and on report tables that differ from the result files.
"""

import json
import re
import tomllib
from pathlib import Path

import numpy as np

from conformal import (
    alarm,
    alarm_report,
    analysis,
    data,
    evaluate,
    experiment,
    figures,
    part2,
    real,
    report,
    shifts,
    strong,
    vit,
)
from conformal.train import RESULTS, SEEDS

TEXTS = ("README.md", "docs/results.md", "docs/results2.md", "paper/report.typ")


def read_text(path):
    """A text without code, link targets, citations and names that contain digits."""
    text = Path(path).read_text()
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"`[^`\n]*`", " ", text)
    text = re.sub(r"\]\([^)]*\)", "]", text)
    if path.endswith(".typ"):
        text = re.sub(r"^#(import|show).*$", " ", text, flags=re.MULTILINE)
        text = re.sub(r'#wide-figure\([^)]*\)|image\([^)]*\)|#link\("[^"]*"\)', " ", text)
        text = re.sub(r"@\w[\w-]*|<[\w-]+>", " ", text)
    return normalise(text)


def normalise(text):
    text = re.sub(r"CIFAR-10(\.[12])?|ImageNet-21k|Ti/16|\bH(10|[1-9])\b", "NAME", text)
    return " ".join(text.split())


def unexplained(text, phrases):
    """The phrases that the text lacks, and what surrounds each number that none of them covers."""
    missing, covered = [], np.zeros(len(text), dtype=bool)
    for phrase in map(normalise, phrases):
        places = [m.span() for m in re.finditer(rf"(?<!\d){re.escape(phrase)}(?!\d)", text)]
        if not places:
            missing.append(phrase)
        for start, end in places:
            covered[start:end] = True
    left = [
        text[max(0, m.start() - 60) : m.end() + 30]
        for m in re.finditer(r"\d+", text)
        if not covered[m.start() : m.end()].all()
    ]
    return missing, left


def numbers():
    """Every value the phrases use, computed from the result files."""
    rows, table, streams = report.load()
    clean = {
        (r["dataset"], r["score"]): r
        for r in evaluate.read_csv(RESULTS / "clean" / "summary.csv")
        if r["models"] == "single"
    }
    used = json.loads((RESULTS / "clean" / "settings.json").read_text())["models"]
    conditions = evaluate.read_csv(RESULTS / "shift" / "conditions.csv")
    fixed = json.loads((RESULTS / "shift" / "settings.json").read_text())
    assert fixed["gamma_chosen_on_development_streams"] == report.STEP
    counts = analysis.hypothesis_1(rows, table)
    for score in ("lac", "aps", "raps"):
        for function in (analysis.hypothesis_2, analysis.hypothesis_3, analysis.hypothesis_4):
            counts += [{"score": score} | e for e in function(table, score)]
    hypotheses = {
        (e.get("score", "lac"), e["dataset"], e["quantity"]): (e["value"], e["half_width"])
        for e in counts
    }
    return rows, table, streams, clean, used, conditions, hypotheses


def phrases():
    """For each text, the phrases that may contain numbers."""
    rows, table, streams, clean, used, conditions, hypotheses = numbers()
    datasets = data.DATASETS

    def pct(value):
        return f"{100 * value:.1f} %"

    def h(quantity, dataset, score="lac"):
        value = hypotheses[score, dataset, quantity][0]
        return f"{value:.2f}" if quantity.endswith("ratio") else f"{value:.0f}"

    def ci(quantity, dataset, sign=1):
        value, half = hypotheses["lac", dataset, quantity]
        return f"{100 * sign * value:.1f} ± {100 * half:.1f}"

    def over(dataset, adapted, method, labels, measure, score="lac"):
        found = analysis.conditions_of(dataset)
        return [table[(*c, adapted, method, labels, score)][measure] for c in found]

    def mean(*key):
        return float(np.mean(over(*key)))

    def restored(dataset, adapted, method, labels):
        return sum(v >= experiment.RECOVERED for v in over(dataset, adapted, method, labels,
                                                           "coverage"))  # fmt: skip

    def both(function, form="{} and {}"):
        return form.format(*(function(d) for d in datasets))

    def accuracy(dataset):
        return np.mean([used[f"{dataset}-seed{s}"]["accuracy"] for s in SEEDS[dataset]])

    def shifted(shift, dataset, severity, column):
        (row,) = [
            r
            for r in conditions
            if (r["shift"], r["dataset"], r["models"], r["severity"], r["adapted"])
            == (shift, dataset, "single", str(severity), "0")
        ]
        return float(row[column])

    def ensemble(dataset, measure):
        found = [
            r
            for r in rows
            if (r["dataset"], r["models"], r["method"], r["adapted"], r["score"])
            == (dataset, "ensemble", "weighted", "0", "lac")
            and r["shift"] in shifts.SHIFTS
        ]
        if measure == "restored":
            return sum(float(r["coverage"]) >= experiment.RECOVERED for r in found)
        return f"{np.mean([float(r[measure]) for r in found]):.2f}"

    def stream(dataset, step, column):
        found = [
            r
            for r in streams
            if (r["dataset"], r["images"], r["models"], r["stream"], r["score"])
            == (dataset, "test", "single", "sudden", "lac")
            and float(r["gamma"]) == step
        ]
        if column == "recovery":
            return f"{np.median([int(r[column]) for r in found if r[column] != 'never']):.0f}"
        return float(np.mean([float(r[column]) for r in found]))

    spread = [f"{100 * mean('fashion', 0, 'labels', n, 'coverage_std'):.1f}" for n in (10, 50, 200)]
    rough = [
        f"{100 * np.mean([mean(d, 0, 'labels', n, 'coverage_std') for d in datasets]):.0f}"
        for n in (10, 50, 200)
    ]
    project = tomllib.loads(Path("pyproject.toml").read_text())["project"]
    minutes = {
        d: np.mean(
            [
                json.loads((RESULTS / "training" / f"{d}-seed{s}.json").read_text())["minutes"]
                for s in SEEDS[d]
            ]
        )
        for d in datasets
    }
    level = f"{100 * (1 - evaluate.ALPHA):.0f} %"
    labelled = experiment.FEW_LABELS
    size = evaluate.CALIBRATION_SIZE
    threshold = f"{100 * experiment.RECOVERED:.0f} %"
    markdown = [f"{level} promise", f"for example, {level} of the time"]
    readme = markdown + [
        f"{level} Promise",
        "covers {:.0f} % on Fashion-MNIST and {:.0f} % on CIFAR-10".format(
            *(100 * mean(d, 0, "none", 0, "coverage") for d in datasets)
        ),
        "With 50 of them",
        both(lambda d: f"{mean(d, 1, 'labels', 50, 'set_size'):.2f}") + " labels on average",
        "severity 3 of 5",
        "95 % intervals over the models",
        f"all {len(analysis.conditions_of('fashion'))} conditions (6 shifts, 5 severities)",
        f"({len(SEEDS['fashion'])} on Fashion-MNIST, {len(SEEDS['cifar10'])} on CIFAR-10) "
        f"and {evaluate.SPLITS} splits",
        f"at least {threshold} coverage",
        "standard deviation of about {} points with 10 labels, {} with 50 and {} with 200".format(
            *rough
        ),
        both(lambda d: f"{100 * mean(d, 1, 'none', 0, 'coverage'):.0f} %") + " mean coverage",
        f"covers {100 * min(over('fashion', 1, 'none', 0, 'coverage')):.0f} % on Fashion-MNIST",
        both(lambda d: ensemble(d, "restored")) + " of 30 conditions restored without adaptation, "
        f"instead of {restored('fashion', 0, 'weighted', 0)} and "
        f"{restored('cifar10', 0, 'weighted', 0)}",
        f"Python {project['requires-python'].removeprefix('>=')} or newer",
        f"{data.DEV_SIZE:,} of them are held out",
        f"the {data.DEV_SIZE:,} development images",
        f"from {min(labelled)} to {max(labelled)} labelled new images",
        f"corrected {level} quantile",
        "are 5,000 images of exactly the new condition "
        f"({experiment.LABEL_UNLABELLED_SIZE} under label shift)",
        f"adaptive inference, {max(experiment.GAMMAS)}, is the largest",
        f"choice of the {2 * size:,} test images",
    ]
    readme += analysis.results_table(table).splitlines()[2:]

    results = [
        f"below {level}",
        f"below {threshold}",
        "Mean coverage LAC "
        + both(lambda d: f"{100 * mean(d, 0, 'none', 0, 'coverage'):.0f}", "{} / {} %")
        + ", APS "
        + both(lambda d: f"{100 * mean(d, 0, 'none', 0, 'coverage', 'aps'):.0f}", "{} / {} %")
        + ", RAPS "
        + both(lambda d: f"{100 * mean(d, 0, 'none', 0, 'coverage', 'raps'):.0f}", "{} / {} %"),
        "LAC is {:.0f} / {:.0f} points below APS (95 % interval ±{:.0f} / ±{:.0f})".format(
            *(-100 * hypotheses["lac", d, "lac_minus_aps"][0] for d in datasets),
            *(100 * hypotheses["lac", d, "lac_minus_aps"][1] for d in datasets),
        ),
        "and {:.0f} / {:.0f} points below RAPS".format(
            *(-100 * hypotheses["lac", d, "lac_minus_raps"][0] for d in datasets)
        ),
        "severities 1 and 2: "
        + both(lambda d: f"{h('mild_restored', d)} of {h('mild_broken', d)}", "{} / {}"),
        "At severities 4 and 5: "
        + both(lambda d: f"{h('strong_restored', d)} of {h('strong_broken', d)}", "{} / {}"),
        "about 50 labels",
        "50 labels restore all "
        + both(lambda d: h("labels_restore", d), "{} / {}")
        + " conditions",
        "But in " + both(lambda d: f"{h('labels_beaten', d)} of {h('broken', d)}", "{} / {}"),
        "added to the 50 labels, this happens in only "
        + both(lambda d: h("labels_beaten_adapted", d), "{} / {}"),
        "With 50 labels the sets are smaller in "
        + both(lambda d: h("labels50_smaller", d), "{} / {}")
        + " of 30 conditions, about "
        + both(lambda d: h("labels50_size_ratio", d), "{} / {}"),
        "in only " + both(lambda d: h("weighted_smaller", d), "{} / {}"),
        f"up to {max(experiment.LABEL_RATIOS)} times as frequent",
        "ratio 10: coverage / size | ratio 20: coverage / size | ratio 50: coverage / size",
        "5,000 images arrive",
        "(severity 3)",
        "from 0 to 5",
        f"step size {experiment.GAMMAS[1]} is the one of its authors. {report.STEP} was chosen",
        f"closest to {level} in a window of {experiment.WINDOW} images",
        f"({experiment.WINDOW} images is the smallest possible value)",
        f"use step {report.STEP}",
        f"The promise is {level}",
        f"{2 * size:,} test images are divided {evaluate.SPLITS} times into {size:,} for "
        f"calibration and {size:,} for testing",
        f"({len(SEEDS['fashion'])} seeds on Fashion-MNIST, {len(SEEDS['cifar10'])} on CIFAR-10)",
        f"{pct(accuracy('fashion'))} on Fashion-MNIST and {pct(accuracy('cifar10'))} on CIFAR-10",
        f"less than {level} of the time",
    ]
    for text in (analysis.stream_table(streams, report.STEP), analysis.label_table(table)):
        results += text.splitlines()[2:]
    results += figures.table(RESULTS).splitlines()[2:]

    training = (
        f"# about {10 * round(minutes['fashion'] / 10)} minutes",
        f"# about {10 * round(minutes['cifar10'] / 10)} minutes",
    )
    for line in training:  # these stand in a code block, so they are checked on the whole file
        assert line in Path("README.md").read_text(), line

    paper = [
        f"{level} promise",
        f"for example, {level} of the time",
        f"a {level} promise",
        f"below {level}",
        f"close to {level}",
        "covers {} on Fashion-MNIST and {} on CIFAR-10".format(
            *(pct(mean(d, 0, "none", 0, "coverage")) for d in datasets)
        ),
        "over 30 shifted conditions",
        "With 50 of them",
        both(lambda d: f"{mean(d, 1, 'labels', 50, 'set_size'):.2f}") + " labels on average",
        "about 50 labelled new images",
        "$ceil((n + 1)(1 - alpha))$-th",
        f"$alpha = {evaluate.ALPHA}$",
        f"chosen on {data.DEV_SIZE:,} development images",
        "{}, {}, {}, {} or {} labelled images".format(*labelled),
        f"with {len(SEEDS['fashion'])} seeds on Fashion-MNIST and {len(SEEDS['cifar10'])} on",
        f"{pct(accuracy('fashion'))} and {pct(accuracy('cifar10'))}",
        f"{2 * size:,} test images are divided {evaluate.SPLITS} times into {size:,} for "
        f"calibration and {size:,} for testing",
        "gives 30 conditions",
        f"up to {max(experiment.LABEL_RATIOS)} times as frequent",
        f"below {threshold}",
        f"at {threshold} or more",
        "95 % $t$ intervals",
        "over the 30 image-shift conditions",
        "at severity 3",
        f"returns {mean('fashion', 0, 'none', 0, 'set_size'):.2f} labels",
        "Noise at severity 3 takes the accuracy down to {} on Fashion-MNIST and {}".format(
            *(pct(shifted("noise", d, 3, "accuracy")) for d in datasets)
        ),
        "all 30 conditions",
        "as few as 10 labels",
        "is {} points with 10 labels, {} with 50 and {} with 200".format(*spread),
        "with 10 labels can",
        f"restores {restored('fashion', 0, 'weighted', 0)} conditions on Fashion-MNIST and "
        f"{restored('cifar10', 0, 'weighted', 0)} on",
        "in " + both(lambda d: pct(mean(d, 0, "weighted", 0, "full_share"))) + " of the cases",
        f"the {2 * size:,} calibration images",
        "only "
        + both(lambda d: f"{shifted('noise', d, 3, 'effective_size'):.1f}")
        + " equally weighted",
        "to " + both(lambda d: pct(mean(d, 1, "none", 0, "coverage"))) + ", but",
        f"covers only {pct(min(over('fashion', 1, 'none', 0, 'coverage')))}",
        "restores " + both(lambda d: ensemble(d, "restored")) + " conditions",
        "sets of " + both(lambda d: ensemble(d, "set_size")) + " labels",
        "with a ratio of 50",
        "with a ratio of " + f"{max(experiment.LABEL_RATIOS)}",
        "In 5,000 images the shift of severity 3",
        f"step size {experiment.GAMMAS[1]} of its authors a window of {experiment.WINDOW} images "
        f"is back at {threshold} after a median of "
        + both(
            lambda d: stream(d, experiment.GAMMAS[1], "recovery"),
            "{} images on Fashion-MNIST and {}",
        ),
        f"step size {report.STEP}, chosen",
        f"needs {stream('fashion', report.STEP, 'recovery')} images",
        both(lambda d: pct(stream(d, report.STEP, "full_share"))) + " of the sets",
        "over the 30 conditions",
        "LAC "
        + both(lambda d: ci("coverage_lac", d) + " %")
        + ", APS "
        + both(lambda d: ci("coverage_aps", d) + " %")
        + ", RAPS "
        + both(lambda d: ci("coverage_raps", d) + " %"),
        "LAC is " + both(lambda d: ci("lac_minus_aps", d, -1)) + " points below APS",
        "and " + both(lambda d: ci("lac_minus_raps", d, -1)) + " points below RAPS",
        "severities 1 and 2",
        f"restores {h('mild_restored', 'fashion')} of {h('mild_broken', 'fashion')} on "
        f"Fashion-MNIST and {h('mild_restored', 'cifar10')} of {h('mild_broken', 'cifar10')} on",
        "At severities 4 and 5 it restores "
        + both(lambda d: f"{h('strong_restored', d)} of {h('strong_broken', d)}"),
        "at most 1.5 times as large as with 200 labels",
        "the numbers are "
        + both(lambda d: f"{h('mild_useful', d)} of {h('mild_broken', d)}")
        + " for mild shift, and "
        + both(lambda d: f"{h('strong_useful', d)} of {h('strong_broken', d)}"),
        "50 labels restore all 30 conditions",
        f"in {h('labels_beaten', 'fashion')} of {h('broken', 'fashion')} broken conditions on "
        f"Fashion-MNIST and {h('labels_beaten', 'cifar10')} of {h('broken', 'cifar10')} on",
        "to the 50 labels",
        "in only " + both(lambda d: h("labels_beaten_adapted", d)) + " conditions",
        "With 50 labels adapted BN makes the sets smaller in "
        + both(lambda d: h("labels50_smaller", d))
        + " of 30 conditions, on average "
        + both(lambda d: h("labels50_size_ratio", d))
        + " times as large",
        "in only " + both(lambda d: h("weighted_smaller", d)) + " conditions",
        "restores "
        + h("none_restores_adapted", "fashion")
        + " conditions on each data set, instead of "
        + both(lambda d: h("none_restores_plain", d)),
        "that 50 labels restore every condition",
        "in "
        + " and ".join(
            f"{h('labels_beaten', d, 'aps')} of {h('broken', d, 'aps')}" for d in datasets
        )
        + " broken conditions for APS, and in "
        + " and ".join(
            f"{h('labels_beaten', d, 'raps')} of {h('broken', d, 'raps')}" for d in datasets
        )
        + " for RAPS",
        f"are {size:,} images of exactly one new condition "
        f"({experiment.LABEL_UNLABELLED_SIZE} under label shift)",
        f"with {len(SEEDS['cifar10'])} models",
    ]
    # statements in words that rest on numbers
    assert all(h("none_smaller", d) == "0" for d in datasets)
    assert h("none_restores_adapted", "fashion") == h("none_restores_adapted", "cifar10")
    assert stream("fashion", report.STEP, "recovery") == stream("cifar10", report.STEP, "recovery")
    for dataset in datasets:
        assert restored(dataset, 0, "labels", min(labelled)) == 30
        for score in ("aps", "raps"):
            assert h("labels_restore", dataset, score) == "30"
    return {
        "README.md": readme,
        "docs/results.md": results,
        "docs/results2.md": part2_phrases() + alarm_phrases(),
        "paper/report.typ": paper,
    }


def part2_phrases():
    """The phrases of docs/results2.md, from results/part2."""
    table, shifted = part2.real_lookup(part2.real_summary()), part2.shift_lookup()
    found = part2.hypothesis_5(table) + part2.hypothesis_6(shifted, table)
    values = {(r["case"], r["models"], r["quantity"]): (r["value"], r["half_width"]) for r in found}
    new, groups = data.NEW_SETS, ("resnet", "transformer")
    recovered = experiment.RECOVERED

    def pct(value):
        return f"{100 * value:.1f} %"

    def ci(case, models, quantity):
        value, half = values[case, models, quantity]
        return f"{100 * value:.1f} ± {100 * half:.1f}"

    def both(function, form="{} and {}"):
        return form.format(*(function(c) for c in new))

    def cell(case, group, adapted, method, labels, measure):
        return table[case, group, adapted, method, labels, "lac"][measure]

    def shift_mean(group, adapted, method, labels, measure="set_size"):
        return f"{part2.over_kinds(shifted, group, adapted, method, labels, measure)[0]:.2f}"

    def restored(group, method):
        keys = [(group, *c, 0, method, 0, "lac") for c in part2.CONDITIONS]
        return sum(shifted[k]["coverage"] >= recovered for k in keys)

    # statements in words that rest on numbers
    larger = {
        c for c, m, q in values if q == "size_ratio_50_labels" and m == "both"
        and values[c, m, q][0] >= 1
    }  # fmt: skip
    assert larger == {"noise-4", "noise-5", "rotation-1"}
    for case in new:
        assert not part2.adaptation_helps(found, case)
        for group in groups:
            assert abs(values[case, group, "adapted_gain"][0]) < 0.01
            assert cell(case, group, 0, "weighted", 0, "coverage") < recovered
            assert cell(case, group, 0, "labels", 50, "coverage") >= recovered
    residual = [evaluate.load_outputs("cifar10", f"seed{s}") for s in SEEDS["cifar10"]]
    accuracy = np.mean([(o["test_logits"].argmax(1) == o["test_labels"]).mean() for o in residual])
    distances = evaluate.read_csv(real.FOLDER / "distances.csv")
    sizes = {}
    for r in evaluate.read_csv(strong.FOLDER / "sizes.csv"):
        sizes[int(r["size"])] = max(sizes.get(int(r["size"]), 0), float(r["dev_accuracy"]))
    used = strong.settings()
    assert used["image_size"] == strong.SIZE and used["weights"] == vit.NAME
    half = {round(100 * cell(c, g, 0, "none", 0, "coverage_half_width")) for c in new
            for g in groups}  # fmt: skip
    assert half == {2}

    phrases = [
        "milestones 5 and 6 are done",
        "at the 90 % promise",
        "falls below 88 % but stays above 80 %, 50 labels repair it",
        "the residual networks cover "
        + both(lambda c: ci(c, "resnet", "coverage") + f" % of {part2.SET_TITLES[c]}"),
        "50 labels bring both back, to "
        + both(lambda c: pct(values[c, "resnet", "coverage_50_labels"][0])),
        "adds " + both(lambda c: ci(c, "resnet", "adapted_gain_over_control")) + " points more",
        "stays below 85 %",
        f"With 50 labels its sets are smaller in {values['all', 'both', 'transformer_smaller'][0]} "
        f"of {values['all', 'both', 'conditions'][0]} conditions",
        "noise at severities 4 and 5 and rotation at severity 1",
        f"it covers {ci('image shifts', 'transformer', 'coverage_lac')} %, and the residual "
        f"networks {ci('image shifts', 'resnet', 'coverage_lac')} %",
        "are 2,000 images each",
        "control is 2,000 test images",
        "2,000 images are divided "
        f"{real.DRAWS * real.REPEATS} times into {real.TESTED:,} tested images, "
        f"{real.UNLABELLED} without labels and {real.POOL} with labels",
        f"statistics of the {real.UNLABELLED} images",
        "95 % intervals over the images",
        f"they hold {cell(new[0], 'resnet', 0, 'none', 0, 'set_size'):.2f} labels, as in the "
        f"control with {cell('control', 'resnet', 0, 'none', 0, 'set_size'):.2f}",
        "with the transformer ("
        + both(lambda c: pct(cell(c, "transformer", 0, "weighted", 0, "coverage")))
        + ") than with the residual networks ("
        + both(lambda c: pct(cell(c, "resnet", 0, "weighted", 0, "coverage"))),
        f"does not reach {100 * recovered:.0f} %",
        "50 labels cost larger sets: "
        + both(lambda c: f"{cell(c, 'resnet', 0, 'labels', 50, 'set_size'):.2f}")
        + " labels for the residual networks, "
        + both(lambda c: f"{cell(c, 'transformer', 0, 'labels', 50, 'set_size'):.2f}")
        + " for the transformer",
        f"difference is {min(float(r['smallest']) for r in distances):.3f} on a scale from 0 to 1",
        f"a stream {real.TESTED:,} images of CIFAR-10 are followed by {real.TESTED:,} new ones",
        f"step {real.GAMMAS[0]} is the one of the authors of adaptive conformal inference, and "
        f"{real.GAMMAS[1]} was chosen",
        f"at {strong.SIZE} pixels with a linear layer",
        f"accuracy is {pct(used['accuracy'])}, against {pct(accuracy)} for",
        f"over the {len(part2.CONDITIONS)} image-shift conditions",
        "with 50 labels against severity",
        f"the transformer restores {restored('transformer', 'none')} of 30 conditions",
        f"With 50 labels its sets hold {shift_mean('transformer', 0, 'labels', 50)} labels instead "
        f"of {shift_mean('resnet', 0, 'labels', 50)}",
        f"catch up: {shift_mean('resnet', 1, 'labels', 50)} labels against "
        f"{shift_mean('transformer', 1, 'labels', 50)}",
        f"restores {restored('transformer', 'weighted')} of 30 conditions with the transformer and "
        f"{restored('resnet', 'weighted')} with the residual networks, with sets of "
        f"{shift_mean('transformer', 0, 'weighted', 0)} and "
        f"{shift_mean('resnet', 0, 'weighted', 0)} labels",
        "has only 2,000 images, so the coverage is known to about ±2 points",
        f"({pct(sizes[160])} at 160 pixels and {pct(sizes[strong.SIZE])} at {strong.SIZE} pixels",
        f"{strong.SIZE} pixels were chosen",
    ]
    for text in (
        part2.accuracy_table_text(part2.accuracies()),
        part2.real_table_text(table),
        part2.shift_table_text(shifted),
        part2.stream_table_text(),
    ):
        phrases += text.splitlines()[2:]
    return phrases


def alarm_phrases():
    """The phrases of docs/results2.md about the alarm, from results/part2/alarm."""
    found = alarm_report.load_predictions()
    table = alarm_report.lookup(alarm_report.summarise(found))
    facts = alarm_report.facts(alarm_report.load())
    resnet, vit_, fashion = (facts[g] for g in ("resnet", "transformer", "fashion"))

    def cell(name, case="shifts", group="resnet", measure="mae", number="all"):
        return table[group, number, case, name][measure]

    def pts(*args, **kwargs):
        return alarm_report.points(cell(*args, **kwargs))

    def signed(*args, **kwargs):
        return f"{100 * abs(cell(*args, **kwargs)):.1f}"

    def interval(group):
        return (
            f"{pts('selected', group=group)} ± {pts('selected', group=group, measure='half_width')}"
        )

    sets = ("cifar10.1", "cifar10.2")
    # statements in words that rest on numbers
    judged = {c: cell("selected", c) for c in shifts.SHIFTS}
    assert sorted(judged, key=judged.get)[:2] == ["darkness", "occlusion"]
    assert sorted(judged, key=judged.get)[-2:] == ["rotation", "contrast"]
    assert cell("selected", measure="missed") == 0 and vit_["fine"] == 0
    assert cell("selected", "control", measure="false_alarm") == 0
    assert all(cell("selected", c, measure="bias") > 0 for c in sets)
    assert cell("selected", "label", measure="bias") < 0
    assert abs(resnet["target_gap"] - vit_["target_gap"]) < 0.001
    missed = [cell("selected", c, measure="missed") for c in sets]
    assert missed[0] == missed[1]

    assert min(alarm_report.METHODS, key=cell) == "regression" and cell("regression") > 0.05
    reference = len(alarm.halves(data.DEV_SIZE)[0])
    phrases = [
        "mean error below 5 points",
        f"off by {interval('resnet')} points (on the transformer by {interval('transformer')})",
        f"the judged one is off by {pts('selected', 'label')} points",
        f"on {reference:,} new images",
        f"another {reference:,} clean images",
        "95 % intervals over the six kinds",
        f"below a predicted {100 * alarm_report.ALARM:.0f} %",
        f"below {100 * alarm_report.BROKEN:.0f} % coverage",
        f"at {100 * alarm_report.FINE:.0f} % or more with one",
        f"(five on Fashion-MNIST, three on CIFAR-10) have {resnet['conditions']} shifted "
        f"conditions, of which {resnet['broken']} are below 85 % and {resnet['fine']} at 89 % or",
        f"The transformer has {vit_['conditions']}, of which {vit_['broken']} are below 85 % and "
        "none at 89 % or more",
        "lines fitted to all six kinds",
        f"No predictor is below 5 points there; the closest is the regression on all, at "
        f"{pts('regression')}",
        f"also stays above the target: {pts('selected', group='fashion')} points on "
        f"Fashion-MNIST and {pts('selected', group='cifar10')} on CIFAR-10",
        f"{100 * resnet['overconfidence']:.1f} points above their accuracy, and that of the "
        f"transformer {100 * vit_['overconfidence']:.1f} points",
        f"at severity 5 the Fashion-MNIST networks are right "
        f"{100 * fashion['contrast_accuracy']:.1f} % of the time and report "
        f"{100 * fashion['contrast_confidence']:.1f} %",
        f"by {signed('atc', measure='bias')} points on average",
        f"contrast ({pts('selected', 'contrast')} points) and rotation "
        f"({pts('selected', 'rotation')}), and best for darkness ({pts('selected', 'darkness')}) "
        f"and occlusion ({pts('selected', 'occlusion')})",
        "A line learnt on five kinds",
        f"in {100 * cell('selected', measure='false_alarm'):.0f} % of the conditions",
        f"With 20 labelled new images the error is {pts('labels_20')} points, about the same, "
        f"and with 50 it is {pts('labels_50')}",
        f"guesses {signed('selected', 'label', measure='bias')} points too low",
        f"Assuming 90 % is off by only {pts('promise', 'label')} points",
        f"thresholded confidence by {pts('atc', 'label')}",
        f"too high by {pts('selected', sets[0])} points on CIFAR-10.1 and "
        f"{pts('selected', sets[1])} on CIFAR-10.2",
        f"in {100 * (1 - missed[0]):.0f} % of the cases",
        f"With 100 unlabelled images instead of {reference:,} the judged predictor is off by "
        f"{pts('selected', number='100')} instead of {pts('selected')} points on the residual "
        f"networks, and by {pts('selected', group='transformer', number='100')} instead of "
        f"{pts('selected', group='transformer')} on the transformer",
        f"all {data.DEV_SIZE:,} development images",
        f"coverage of {reference:,} reference images",
        f"differ by {100 * resnet['target_gap']:.1f} points on average",
    ]
    for text in (alarm_report.main_table_text(table), alarm_report.number_table_text(table)):
        head, _, *body = text.splitlines()
        phrases += [head, *body]
    return phrases


def check():
    """A list of problems, empty when every number agrees with the result files."""
    problems = []
    for path, found in phrases().items():
        missing, left = unexplained(read_text(path), found)
        problems += [f"{path}: not in the text: {p}" for p in missing]
        problems += [f"{path}: unchecked number: {p}" for p in left]
    saved = json.loads((report.PAPER / "tables.json").read_text())
    if saved != report.tables():
        problems.append("paper/tables.json differs from the result files")
    return problems


def main():
    problems = check()
    print(*problems, sep="\n")
    if problems:
        raise SystemExit(1)
    print("every number agrees with the result files")


if __name__ == "__main__":
    main()
