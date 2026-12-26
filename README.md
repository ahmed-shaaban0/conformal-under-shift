# Does the 90 % Promise Survive?

Conformal prediction under distribution shift, and what it costs to repair.

Conformal prediction turns any classifier into one that answers with a set of labels and promises that the true label is inside, for example, 90 % of the time. The promise needs new data to look like the calibration data. This project measures what is left of it when images become blurred, noisy or dark, and compares repairs by what they cost in extra labels and larger sets.

**Main result.** Under six kinds of image shift in five strengths, the 90 % promise mostly breaks: without repair the smallest-set score (LAC) covers 53 % on Fashion-MNIST and 58 % on CIFAR-10 on average. A few labelled images from the new condition bring it back in every case. With 50 of them, and batch normalisation adapted to unlabelled new images, the sets hold 2.05 and 2.25 labels on average. The repairs without labels work in some conditions and fail in others, and without labels one cannot tell which.

![Coverage against set size for every repair, Fashion-MNIST](figures/main_fashion.png)

![Coverage against set size for every repair, CIFAR-10](figures/main_cifar10.png)

Each panel is one shift at severity 3 of 5. The dotted line is the promise, so a good repair lies on or above it and far to the left. Bars are 95 % intervals over the models.

**Status:** milestones 1 to 3 of 4 are done. The report comes next. The question, hypotheses, methods and milestones are in [docs/plan.md](docs/plan.md).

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

All numbers, also for APS, RAPS, the ensemble and each severity, are in [results/shift/summary.csv](results/shift/summary.csv).

![Coverage without repair against severity](figures/severity.png)

## The hypotheses

They were written before any experiment ([docs/plan.md](docs/plan.md)). "Broken" means that coverage without repair is below 89 %. H2 to H4 are judged with LAC. Counts are Fashion-MNIST / CIFAR-10, and they are in [results/shift/hypotheses.csv](results/shift/hypotheses.csv).

| Hypothesis | Verdict | Evidence |
|---|---|---|
| H1: coverage falls well below 90 %, more for LAC than for APS and RAPS | holds | Mean coverage LAC 53 / 58 %, APS 70 / 75 %, RAPS 58 / 61 %. LAC is 17 / 18 points below APS (95 % interval ±1 / ±3) and 5 / 4 points below RAPS. |
| H2: weighted conformal repairs mild shift but not strong shift | wrong | Broken conditions restored at severities 1 and 2: 6 of 10 / 3 of 9. At severities 4 and 5: 6 of 12 / 7 of 12. It fails often on mild shift too. |
| H3: about 50 labels restore coverage and beat every repair without labels | first half holds | 50 labels restore all 30 / 30 conditions. But in 16 of 28 / 13 of 27 broken conditions a repair without labels also restored coverage, with smaller sets. With adapted batch normalisation added to the 50 labels, this happens in only 2 / 3. |
| H4: adapting batch normalisation first makes every method cheaper | holds with new labels, not for every method | With 50 labels the sets are smaller in 30 / 29 of 30 conditions, about 0.66 / 0.70 times as large. With weighted conformal in only 18 / 20, with the same size on average. Without repair the sets grow, because the unadapted sets are small and wrong. |

The large gap between APS and LAC belongs to larger sets under shift. RAPS was tuned for small sets and behaves much like LAC (see the clean results).

## Label shift

Here the images are unchanged and some classes become more frequent: those that are hardest on development images, up to 50 times as frequent as the rarest. LAC, single models.

| Data | Repair | ratio 10: coverage / size | ratio 20: coverage / size | ratio 50: coverage / size |
|---|---|---|---|---|
| Fashion-MNIST | no repair | 84.2 % / 0.93 | 82.7 % / 0.92 | 80.9 % / 0.91 |
| Fashion-MNIST | weighted conformal | 88.0 % / 1.00 | 87.9 % / 1.02 | 87.4 % / 1.05 |
| Fashion-MNIST | adapted BN | 82.8 % / 0.94 | 80.5 % / 0.95 | 77.2 % / 0.99 |
| Fashion-MNIST | 50 new labels | 90.4 % / 1.09 | 90.4 % / 1.11 | 90.1 % / 1.14 |
| CIFAR-10 | no repair | 86.4 % / 1.03 | 85.6 % / 1.03 | 84.4 % / 1.03 |
| CIFAR-10 | weighted conformal | 88.2 % / 1.08 | 87.8 % / 1.09 | 86.9 % / 1.10 |
| CIFAR-10 | adapted BN | 84.7 % / 1.15 | 83.2 % / 1.25 | 80.5 % / 1.42 |
| CIFAR-10 | 50 new labels | 89.9 % / 1.19 | 89.3 % / 1.19 | 90.8 % / 1.32 |

The loss is mild compared with the image shifts. Adapting batch normalisation to a skewed set of images makes it worse.

## Streams

5,000 images arrive one by one and each label is known after the prediction. Either the shift (severity 3) arrives suddenly half way, or it grows in steps from 0 to 5. Adaptive conformal inference moves the error level after every label. The table is for LAC over the six shifts and all single models. The step size 0.005 is the one of its authors. 0.05 was chosen on streams of development images as the one with coverage closest to 90 % in a window of 100 images.

| Data | Method | Sudden: coverage after the change | lowest window | recovery, median images | recovered | set size | all ten labels | Gradual: coverage |
|---|---|---|---|---|---|---|---|---|
| Fashion-MNIST | no repair | 51.5 % | 50.5 % | - | 0/30 | 0.86 | 0.0 % | 59.1 % |
| Fashion-MNIST | adaptive, step 0.005 | 89.4 % | 76.6 % | 204 | 30/30 | 2.39 | 7.6 % | 89.6 % |
| Fashion-MNIST | adaptive, step 0.05 | 89.9 % | 88.2 % | 102 | 30/30 | 3.04 | 20.3 % | 90.0 % |
| CIFAR-10 | no repair | 60.3 % | 59.2 % | - | 0/18 | 1.01 | 0.0 % | 63.0 % |
| CIFAR-10 | adaptive, step 0.005 | 89.4 % | 77.4 % | 222 | 18/18 | 2.22 | 2.2 % | 89.6 % |
| CIFAR-10 | adaptive, step 0.05 | 89.9 % | 88.3 % | 102 | 18/18 | 2.90 | 16.1 % | 90.0 % |

The larger step recovers as fast as the window allows (100 images is the smallest possible value), but it often does so by returning all ten labels. Both "set size" and "all ten labels" refer to the sudden stream, including its clean first half.

![Coverage over a stream with a sudden shift](figures/streams.png)

The adaptive lines in the figure use step 0.05.

## Results on clean images

The promise is 90 %. Each model's 10,000 test images are divided 100 times into 5,000 for calibration and 5,000 for testing. Single models are averaged (5 seeds on Fashion-MNIST, 3 on CIFAR-10). The ensemble averages their probabilities. The mean test accuracy of the single networks is 92.4 % on Fashion-MNIST and 88.9 % on CIFAR-10.

| Data | Model | Score | Coverage | Set size | Worst class | Single label | Empty |
|---|---|---|---|---|---|---|---|
| CIFAR-10 | mean of 3 | APS | 90.0 % | 1.313 | 87.8 % | 70.7 % | 5.7 % |
| CIFAR-10 | mean of 3 | LAC | 89.9 % | 1.022 | 79.7 % | 95.4 % | 1.2 % |
| CIFAR-10 | mean of 3 | RAPS | 89.8 % | 1.037 | 79.5 % | 96.3 % | 0.0 % |
| CIFAR-10 | ensemble | APS | 90.0 % | 1.248 | 87.7 % | 73.0 % | 6.0 % |
| CIFAR-10 | ensemble | LAC | 89.9 % | 0.987 | 78.3 % | 96.9 % | 2.2 % |
| CIFAR-10 | ensemble | RAPS | 89.8 % | 0.994 | 79.1 % | 99.4 % | 0.6 % |
| Fashion-MNIST | mean of 5 | APS | 90.0 % | 1.110 | 86.2 % | 79.2 % | 6.6 % |
| Fashion-MNIST | mean of 5 | LAC | 90.0 % | 0.952 | 68.0 % | 95.2 % | 4.8 % |
| Fashion-MNIST | mean of 5 | RAPS | 90.0 % | 0.975 | 74.7 % | 97.5 % | 2.5 % |
| Fashion-MNIST | ensemble | APS | 90.0 % | 1.095 | 86.1 % | 79.8 % | 6.8 % |
| Fashion-MNIST | ensemble | LAC | 90.0 % | 0.944 | 67.9 % | 94.4 % | 5.6 % |
| Fashion-MNIST | ensemble | RAPS | 90.0 % | 0.970 | 75.2 % | 97.0 % | 3.0 % |

"Set size" is the mean number of labels in a set. "Worst class" is the coverage of the class that is covered least.

![Coverage over the splits, with the expected spread](figures/clean_coverage.png)

- All three scores keep the promise on average. The coverage differs from split to split as much as theory expects (Beta-binomial distribution, black line).
- The average hides the classes. With LAC, shirts are covered far less than 90 % of the time, and so are cats on CIFAR-10.
- APS covers the classes most evenly and pays for it with larger sets.
- RAPS was tuned for small sets. The tuning chose a strong penalty, so its sets rarely hold more than one label and it loses much of the even coverage of APS.

![Coverage of each class](figures/clean_classes.png)

## The shifts

![One image of each data set under every shift](figures/shifts.png)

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
pytest
```

The result files are in the repository, so delete `results/shift/` to compute them again. That takes about 80 minutes on four cores when eight runs (one shift and one `--dataset` each) go four at a time with `--threads 1` and `OMP_NUM_THREADS=1`. One after the other it takes several hours.

To train again from the start:

```
python -m conformal.train fashion   # about 20 minutes per seed on one CPU core
python -m conformal.train cifar10   # about 70 minutes per seed on one CPU core
```

## Limits

- The shifts are artificial and are applied after the images were made.
- The unlabelled new images are 5,000 images of exactly the new condition (600 under label shift). With fewer or mixed images, weighted conformal prediction and adapted batch normalisation may do worse.
- The chosen step size of adaptive inference, 0.05, is the largest one tried.
- The weights of weighted conformal prediction come from one kind of domain classifier, a logistic regression on network features, and are hardly clipped.
- The intervals over models do not include the choice of the 10,000 test images. With three models on CIFAR-10 they are wide.
- The networks are small and do not reach the best known accuracy.

## License

[MIT](LICENSE)
