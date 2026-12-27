# More results

Details behind the [README](../README.md). The same findings, with intervals, are in the [report](../paper/report.pdf).

![Coverage without repair against severity](../figures/severity.png)

## The hypotheses

They were written before any experiment ([docs/plan.md](plan.md)). "Broken" means that coverage without repair is below 89 %. H2 to H4 are judged with LAC. Counts are Fashion-MNIST / CIFAR-10, and they are in [results/shift/hypotheses.csv](../results/shift/hypotheses.csv).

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

![Coverage over a stream with a sudden shift](../figures/streams.png)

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

![Coverage over the splits, with the expected spread](../figures/clean_coverage.png)

- All three scores keep the promise on average. The coverage differs from split to split as much as theory expects (Beta-binomial distribution, black line).
- The average hides the classes. With LAC, shirts are covered far less than 90 % of the time, and so are cats on CIFAR-10.
- APS covers the classes most evenly and pays for it with larger sets.
- RAPS was tuned for small sets. The tuning chose a strong penalty, so its sets rarely hold more than one label and it loses much of the even coverage of APS.

![Coverage of each class](../figures/clean_classes.png)

## The shifts

![One image of each data set under every shift](../figures/shifts.png)
