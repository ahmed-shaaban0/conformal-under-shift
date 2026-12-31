# Does the 90 % Promise Survive?

Conformal prediction under distribution shift, and what it costs to repair.

Conformal prediction turns any classifier into one that answers with a set of labels and promises that the true label is inside, for example, 90 % of the time. The promise needs new data to look like the calibration data. This project measures what is left of it when images become blurred, noisy or dark, and compares repairs by what they cost in extra labels and larger sets.

**Main result.** Under six kinds of image shift in five strengths, the 90 % promise mostly breaks: without repair the smallest-set score (LAC) covers 53 % on Fashion-MNIST and 58 % on CIFAR-10 on average. A few labelled images from the new condition bring it back in every case. With 50 of them, and batch normalisation adapted to unlabelled new images, the sets hold 2.05 and 2.25 labels on average. The repairs without labels work in some conditions and fail in others, and we did not find or test a way to tell which without labels.

![Coverage against set size for every repair, Fashion-MNIST](figures/main_fashion.png)

![Coverage against set size for every repair, CIFAR-10](figures/main_cifar10.png)

Each panel is one shift at severity 3 of 5. The dotted line is the promise, so a good repair lies on or above it and far to the left. Bars are 95 % intervals over the models.

The full story is in the four-page report, [paper/report.pdf](paper/report.pdf). The hypotheses, label shift, streams and clean images are in [docs/results.md](docs/results.md), the question, methods and milestones in [docs/plan.md](docs/plan.md).

A second part is under way ([plan](docs/plan2.md)): an alarm without labels, labels asked for one at a time, images collected again by other people, and a stronger network. Its first results, on CIFAR-10.1, CIFAR-10.2, a vision transformer and predictors of the coverage without labels, are on their [own page](docs/results2.md).

## Results under shift

The LAC score over all 30 conditions (6 shifts, 5 severities) of each data set, averaged over the single models (5 on Fashion-MNIST, 3 on CIFAR-10) and 100 splits. "Coverage" is the mean over the conditions, "lowest" the worst condition, and "restored" counts the conditions with at least 89 % coverage.

| Repair | BN adapted | Fashion-MNIST coverage | lowest | restored | set size | CIFAR-10 coverage | lowest | restored | set size |
|---|---|---|---|---|---|---|---|---|---|
| no repair | no | 52.9 % | 9.9 % | 2/30 | 0.80 | 57.6 % | 12.6 % | 3/30 | 0.97 |
| weighted conformal | no | 85.3 % | 26.3 % | 17/30 | 4.83 | 87.8 % | 62.5 % | 15/30 | 5.08 |
| 10 new labels | no | 90.9 % | 89.9 % | 30/30 | 4.09 | 91.4 % | 90.3 % | 30/30 | 4.19 |
| 20 new labels | no | 90.8 % | 90.0 % | 30/30 | 3.94 | 90.8 % | 89.6 % | 30/30 | 3.91 |
| 50 new labels | no | 90.2 % | 89.7 % | 30/30 | 3.82 | 90.3 % | 89.8 % | 30/30 | 3.75 |
| 100 new labels | no | 90.1 % | 89.5 % | 30/30 | 3.78 | 90.1 % | 89.6 % | 30/30 | 3.69 |
| 200 new labels | no | 90.0 % | 89.7 % | 30/30 | 3.76 | 89.9 % | 89.5 % | 30/30 | 3.65 |
| no repair | yes | 84.3 % | 12.1 % | 20/30 | 2.34 | 90.3 % | 60.0 % | 20/30 | 3.01 |
| weighted conformal | yes | 89.1 % | 61.2 % | 21/30 | 4.56 | 90.9 % | 75.3 % | 23/30 | 5.00 |
| 10 new labels | yes | 90.9 % | 90.1 % | 30/30 | 2.43 | 91.3 % | 89.9 % | 30/30 | 2.66 |
| 20 new labels | yes | 90.8 % | 90.0 % | 30/30 | 2.20 | 91.0 % | 89.6 % | 30/30 | 2.42 |
| 50 new labels | yes | 90.0 % | 89.5 % | 30/30 | 2.05 | 90.3 % | 89.4 % | 30/30 | 2.25 |
| 100 new labels | yes | 89.9 % | 89.3 % | 30/30 | 2.01 | 90.0 % | 89.6 % | 30/30 | 2.19 |
| 200 new labels | yes | 89.9 % | 89.6 % | 30/30 | 1.99 | 89.9 % | 89.6 % | 30/30 | 2.17 |

- Ten labels already restore the average coverage. A single draw of labels still varies: the coverage has a standard deviation of about 8 points with 10 labels, 4 with 50 and 2 with 200.
- Adapted batch normalisation does a lot without any label (84 % and 90 % mean coverage), but its worst condition covers 12 % on Fashion-MNIST.
- Weighted conformal prediction often returns very large sets and still misses in many conditions.
- An ensemble of the models helps weighted conformal prediction (25 and 23 of 30 conditions restored without adaptation, instead of 17 and 15) with larger sets.

All numbers, also for APS, RAPS, the ensemble and each severity, are in [results/shift/summary.csv](results/shift/summary.csv). More tables and figures are in [docs/results.md](docs/results.md).

## How it works

A small residual network is trained on the training images. 5,000 of them are held out as development images, where the temperature of the softmax and the two RAPS settings are chosen. A score says how badly each label fits an image. The threshold is a corrected 90 % quantile of the scores of the true labels on the calibration images. The set of a new image holds every label with a score up to the threshold.

Three repairs change the threshold. Weighted conformal prediction weights each calibration image by how much it resembles the new ones, judged by a logistic regression on the network features. Recalibration takes the threshold from 10 to 200 labelled new images. Adaptive conformal inference moves the error level up and down after each label of a stream. A fourth changes the model: batch normalisation takes its statistics from unlabelled new images. These are the 5,000 development images with the shift applied, so no test image is used to fit anything. The labelled new images come from the calibration half. For label shift the tested and labelled images are drawn from their halves with the new class shares.

## How to run it

Python 3.12 or newer. The trained weights and network outputs are in `results/`, so nothing needs to be trained again.

```
pip install -e ".[dev]"
python -m conformal.evaluate          # results/clean/
python -m conformal.figures           # figures/clean_*.png and the clean table
python -m conformal.data              # downloads both data sets into data/
for shift in clean noise blur contrast darkness rotation occlusion label; do
    python -m conformal.experiment $shift     # results/shift/<shift>/, skipped if present
done
python -m conformal.analysis          # statistics, figures and tables of the shift results
python -m conformal.shift_examples    # figures/shifts.png
pip install -e ".[report]"
python -m conformal.report            # paper/report.pdf, its tables and figures
python -m conformal.check             # every number in the texts against results/
pytest
```

The result files are in the repository, so delete `results/shift/` to compute them again. That is quickest on four cores when the runs (one shift and one `--dataset` each) go four at a time with `--threads 1` and `OMP_NUM_THREADS=1`. One after the other it takes several hours.

To train again from the start:

```
python -m conformal.train fashion   # about 20 minutes per seed on one CPU core
python -m conformal.train cifar10   # about 70 minutes per seed on one CPU core
```

## Limits

- The shifts are artificial and are applied after the images were made.
- The unlabelled new images are 5,000 images of exactly the new condition (600 under label shift). With fewer or mixed images, weighted conformal prediction and adapted batch normalisation may do worse.
- In the adapted statistics the last, smaller batch counts as much as each full one.
- Hypotheses H2 to H4 were judged with LAC only, and streams were run without adapted batch normalisation.
- The chosen step size of adaptive inference, 0.05, is the largest one tried.
- The weights of weighted conformal prediction come from one kind of domain classifier, a logistic regression on network features, and are hardly clipped.
- The intervals over models do not include the choice of the 10,000 test images. With three models on CIFAR-10 they are wide.
- The networks are small and do not reach the best known accuracy.

## Report

[paper/report.pdf](paper/report.pdf), written in [Typst](paper/report.typ).

## License

[MIT](LICENSE)
