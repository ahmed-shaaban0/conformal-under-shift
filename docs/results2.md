# Results of the second part

The questions H5 to H10 are in the [plan](plan2.md). So far milestones 5 and 6 are done: real shift, a stronger network and an alarm without labels. The first part is in the [README](../README.md) and in [results.md](results.md). All numbers here are for the LAC score at the 90 % promise.

## Answers so far

| Hypothesis | Verdict | Evidence |
|---|---|---|
| H5: on CIFAR-10.1 and CIFAR-10.2 coverage falls below 88 % but stays above 80 %, 50 labels repair it, adapted batch normalisation does not help | half right | Without repair the residual networks cover 80.9 ± 1.7 % of CIFAR-10.1 and 76.7 ± 1.8 % of CIFAR-10.2, so the loss on CIFAR-10.2 is larger than expected. 50 labels bring both back, to 90.3 % and 89.8 %. Adapted batch normalisation adds 0.5 ± 0.5 and 0.5 ± 0.6 points more than in the control, too little to help. |
| H6: the transformer gives smaller sets in every condition, but its mean coverage under the image shifts stays below 85 % | first half wrong, second half holds | With 50 labels its sets are smaller in 30 of 33 conditions. The exceptions are noise at severities 4 and 5 and rotation at severity 1. Without repair it covers 57.7 ± 18.4 %, and the residual networks 57.6 ± 16.1 %. |
| H7: coverage can be predicted from unlabelled images with a mean error below 5 points on kinds of shift not used for the fit; it fails for label shift | first half wrong, second half holds by the rule | On the residual networks the judged predictor is off by 7.4 ± 4.1 points (on the transformer by 2.4 ± 1.6). No predictor is below 5 points there; the closest is the regression on all, at 6.7. Under label shift the judged one is off by 6.1 points, but other predictors are not. |

A stronger network makes the sets smaller. It does not keep the promise.

## Real shift

[CIFAR-10.1](https://github.com/modestyachts/CIFAR-10.1) and [CIFAR-10.2](https://github.com/modestyachts/cifar-10.2) are 2,000 images each, collected again by the recipe of CIFAR-10. The control is 2,000 test images of CIFAR-10 that go through the same steps.

| Models | CIFAR-10 (control) | CIFAR-10.1 | CIFAR-10.2 |
|---|---|---|---|
| residual networks | 89.5 % | 79.8 % | 75.5 % |
| their ensemble | 90.6 % | 80.8 % | 77.4 % |
| transformer | 93.1 % | 86.1 % | 84.5 % |

The 2,000 images are divided 100 times into 1,000 tested images, 800 without labels and 200 with labels. "Adapted" means batch normalisation, or for the transformer the standardisation of its features, with the statistics of the 800 images. The intervals are 95 % intervals over the images.

![Coverage against set size on the control and on both new sets](../figures/real.png)

| Models | Adapted | Repair | CIFAR-10 (control): coverage | set size | CIFAR-10.1: coverage | set size | CIFAR-10.2: coverage | set size |
|---|---|---|---|---|---|---|---|---|
| residual networks | no | no repair | 90.7 ± 1.3 % | 1.03 | 80.9 ± 1.7 % | 1.02 | 76.7 ± 1.8 % | 1.02 |
| residual networks | no | weighted conformal | 91.0 ± 1.2 % | 1.03 | 82.4 ± 1.6 % | 1.07 | 78.0 ± 1.7 % | 1.07 |
| residual networks | no | 10 new labels | 90.8 ± 0.8 % | 1.30 | 91.4 ± 0.8 % | 2.08 | 91.7 ± 0.8 % | 2.58 |
| residual networks | no | 50 new labels | 90.8 ± 1.0 % | 1.06 | 90.3 ± 1.0 % | 1.50 | 89.8 ± 1.1 % | 1.79 |
| residual networks | no | 200 new labels | 90.3 ± 1.1 % | 1.02 | 89.8 ± 1.1 % | 1.41 | 89.9 ± 1.1 % | 1.72 |
| residual networks | yes | no repair | 90.6 ± 1.3 % | 1.02 | 81.2 ± 1.6 % | 1.02 | 77.1 ± 1.8 % | 1.02 |
| residual networks | yes | weighted conformal | 90.9 ± 1.2 % | 1.03 | 83.0 ± 1.6 % | 1.07 | 78.5 ± 1.7 % | 1.06 |
| residual networks | yes | 10 new labels | 90.8 ± 0.8 % | 1.30 | 91.5 ± 0.8 % | 2.07 | 91.5 ± 0.8 % | 2.52 |
| residual networks | yes | 50 new labels | 90.7 ± 1.0 % | 1.06 | 90.3 ± 1.0 % | 1.47 | 89.8 ± 1.1 % | 1.77 |
| residual networks | yes | 200 new labels | 90.3 ± 1.1 % | 1.02 | 89.9 ± 1.1 % | 1.39 | 89.9 ± 1.1 % | 1.71 |
| transformer | no | no repair | 89.1 ± 1.5 % | 0.93 | 79.9 ± 1.8 % | 0.87 | 77.5 ± 1.9 % | 0.87 |
| transformer | no | weighted conformal | 89.6 ± 1.4 % | 0.93 | 85.7 ± 1.6 % | 0.99 | 82.4 ± 1.7 % | 0.96 |
| transformer | no | 10 new labels | 91.0 ± 0.9 % | 1.04 | 91.5 ± 0.9 % | 1.54 | 91.1 ± 0.9 % | 1.69 |
| transformer | no | 50 new labels | 90.1 ± 1.1 % | 0.95 | 89.7 ± 1.2 % | 1.16 | 90.1 ± 1.1 % | 1.29 |
| transformer | no | 200 new labels | 90.4 ± 1.2 % | 0.95 | 89.9 ± 1.2 % | 1.12 | 89.8 ± 1.2 % | 1.21 |
| transformer | yes | no repair | 89.2 ± 1.5 % | 0.93 | 80.5 ± 1.8 % | 0.88 | 78.0 ± 1.9 % | 0.87 |
| transformer | yes | weighted conformal | 89.7 ± 1.4 % | 0.94 | 85.7 ± 1.6 % | 0.99 | 82.6 ± 1.7 % | 0.96 |
| transformer | yes | 10 new labels | 91.1 ± 0.9 % | 1.04 | 91.5 ± 0.8 % | 1.55 | 91.1 ± 0.9 % | 1.71 |
| transformer | yes | 50 new labels | 90.2 ± 1.1 % | 0.95 | 89.8 ± 1.2 % | 1.15 | 90.1 ± 1.1 % | 1.29 |
| transformer | yes | 200 new labels | 90.4 ± 1.2 % | 0.95 | 89.8 ± 1.2 % | 1.11 | 89.8 ± 1.2 % | 1.20 |

- The sets hardly change on the new images: without repair they hold 1.02 labels, as in the control with 1.03. Nothing in the size of the sets warns the user.
- Weighted conformal prediction gains more with the transformer (85.7 % and 82.4 %) than with the residual networks (82.4 % and 78.0 %), but it does not reach 89 % on either set.
- 50 labels cost larger sets: 1.50 and 1.79 labels for the residual networks, 1.16 and 1.29 for the transformer.
- Adapted batch normalisation was the best help without labels under the shifts by formula. Here it changes the coverage by less than one point.
- No new image is a near copy of an image in CIFAR-10. The smallest root mean square difference is 0.046 on a scale from 0 to 1.

In a stream 1,000 images of CIFAR-10 are followed by 1,000 new ones, and each label is known after the prediction. The step 0.005 is the one of the authors of adaptive conformal inference, and 0.05 was chosen in the first part. The larger step covers a little more and pays with much larger sets.

| Models | Method | CIFAR-10 (control): after the change | set size | CIFAR-10.1: after the change | set size | CIFAR-10.2: after the change | set size |
|---|---|---|---|---|---|---|---|
| residual networks | no repair | 90.7 % | 1.03 | 80.8 % | 1.02 | 76.8 % | 1.02 |
| residual networks | adaptive, step 0.005 | 90.2 % | 1.02 | 88.9 % | 1.36 | 88.6 % | 1.64 |
| residual networks | adaptive, step 0.05 | 90.0 % | 1.14 | 89.9 % | 2.28 | 89.9 % | 3.13 |
| transformer | no repair | 89.1 % | 0.93 | 80.1 % | 0.87 | 77.5 % | 0.87 |
| transformer | adaptive, step 0.005 | 89.9 % | 0.94 | 88.9 % | 1.08 | 88.7 % | 1.16 |
| transformer | adaptive, step 0.05 | 90.0 % | 1.06 | 89.9 % | 2.10 | 89.9 % | 2.48 |

## A stronger network

The transformer (Ti/16, trained on ImageNet-21k) is a fixed feature extractor at 192 pixels with a linear layer trained on CIFAR-10. Its test accuracy is 93.2 %, against 88.9 % for the residual networks. The table is over the 30 image-shift conditions of the first part.

![Coverage without repair and set size with 50 labels against severity](../figures/transformer.png)

| Repair | Adapted | residual networks: coverage | lowest | restored | set size | transformer: coverage | lowest | restored | set size |
|---|---|---|---|---|---|---|---|---|---|
| no repair | no | 57.6 % | 12.6 % | 3/30 | 0.97 | 57.7 % | 6.6 % | 0/30 | 0.69 |
| weighted conformal | no | 87.8 % | 62.5 % | 15/30 | 5.08 | 92.8 % | 80.5 % | 21/30 | 5.94 |
| 10 new labels | no | 91.4 % | 90.3 % | 30/30 | 4.19 | 91.7 % | 90.4 % | 30/30 | 3.14 |
| 50 new labels | no | 90.3 % | 89.8 % | 30/30 | 3.75 | 90.4 % | 89.5 % | 30/30 | 2.71 |
| 200 new labels | no | 89.9 % | 89.5 % | 30/30 | 3.65 | 89.7 % | 89.3 % | 30/30 | 2.60 |
| no repair | yes | 90.3 % | 60.0 % | 20/30 | 3.01 | 68.5 % | 37.2 % | 0/30 | 1.06 |
| weighted conformal | yes | 90.9 % | 75.3 % | 23/30 | 5.00 | 93.3 % | 81.9 % | 21/30 | 5.95 |
| 10 new labels | yes | 91.3 % | 89.9 % | 30/30 | 2.66 | 91.6 % | 89.3 % | 30/30 | 2.75 |
| 50 new labels | yes | 90.3 % | 89.4 % | 30/30 | 2.25 | 90.4 % | 89.4 % | 30/30 | 2.30 |
| 200 new labels | yes | 89.9 % | 89.6 % | 30/30 | 2.17 | 89.7 % | 89.3 % | 30/30 | 2.20 |

- The coverage without repair is as low as for the residual networks, and the transformer restores 0 of 30 conditions.
- With 50 labels its sets hold 2.71 labels instead of 3.75.
- Once batch normalisation is adapted, the small residual networks catch up: 2.25 labels against 2.30. The transformer has no batch normalisation, and adapting its last step helps less.
- Weighted conformal prediction restores 21 of 30 conditions with the transformer and 15 with the residual networks, with sets of 5.94 and 5.08 labels.

## An alarm without labels

Can unlabelled images tell how much of the promise is left? Each predictor reads the outputs of one model on 2,500 new images, without their labels, and guesses the coverage of LAC without repair. The reference is another 2,500 clean images with labels. The fitted predictors learn from five kinds of shift applied to the reference images and are tested on the sixth, in turn. The rules were fixed in the [plan](plan2.md) before any predictor was computed. "Selected" picks one predictor for each model and left-out kind, using the five fitting kinds only, and is the one judged.

Errors are mean absolute differences in points of coverage over the image shifts, with 95 % intervals over the six kinds. An alarm is raised below a predicted 87 %. "Missed" is the share of conditions below 85 % coverage without an alarm, "false alarms" the share of conditions at 89 % or more with one. The residual networks (five on Fashion-MNIST, three on CIFAR-10) have 240 shifted conditions, of which 194 are below 85 % and 15 at 89 % or more. The transformer has 30, of which 24 are below 85 % and none at 89 % or more. The last three rows estimate the coverage from labelled new images, for comparison.

| Predictor | residual networks: error | bias | missed | false alarms | transformer: error | bias | missed | false alarms |
|---|---|---|---|---|---|---|---|---|
| probability of the sets | 16.9 ± 10.9 | +16.2 | 6 % | 0 % | 4.6 ± 4.0 | +4.6 | 0 % |  |
| confident label | 29.1 ± 12.5 | +29.1 | 45 % | 0 % | 11.3 ± 4.9 | +11.3 | 8 % |  |
| thresholded confidence | 14.3 ± 10.9 | +12.7 | 3 % | 0 % | 1.9 ± 1.9 | -0.2 | 0 % |  |
| difference of confidences | 21.4 ± 13.1 | +21.1 | 5 % | 0 % | 15.7 ± 10.0 | +15.7 | 0 % |  |
| feature distance | 10.1 ± 5.0 | -0.4 | 0 % | 87 % | 5.4 ± 2.3 | +0.5 | 0 % |  |
| change of set size | 16.5 ± 7.8 | +0.2 | 1 % | 80 % | 2.3 ± 1.7 | +1.0 | 0 % |  |
| regression on all | 6.7 ± 3.7 | -0.8 | 0 % | 13 % | 2.1 ± 1.6 | +1.1 | 0 % |  |
| selected (judged) | 7.4 ± 4.1 | -0.7 | 0 % | 20 % | 2.4 ± 1.6 | +0.8 | 0 % |  |
| always 90 % | 35.3 ± 18.7 | +35.3 | 100 % | 0 % | 32.3 ± 18.4 | +32.3 | 100 % |  |
| mean of fitting shifts | 28.0 ± 5.7 | +1.0 | 0 % | 100 % | 23.0 ± 8.0 | +1.9 | 0 % |  |
| 20 labelled images | 7.2 ± 0.4 |  |  |  | 7.6 ± 0.6 |  |  |  |
| 50 labelled images | 4.6 ± 0.3 |  |  |  | 4.8 ± 0.4 |  |  |  |
| 100 labelled images | 3.2 ± 0.2 |  |  |  | 3.4 ± 0.3 |  |  |  |

![Predicted against true coverage for the residual networks](../figures/alarm_scatter.png)

The error for each kind of shift, for label shift and for the newly collected images. Label shift and the new sets are predicted by lines fitted to all six kinds.

![Mean error of every predictor for each kind of shift](../figures/alarm_errors.png)

On each data set alone the judged predictor also stays above the target: 7.2 points on Fashion-MNIST and 7.7 on CIFAR-10.

Where the predictors fail, and why:

- **Overconfidence.** Under the image shifts the mean top probability of the residual networks is 18.5 points above their accuracy, and that of the transformer 8.2 points. With contrast at severity 5 the Fashion-MNIST networks are right 13.9 % of the time and report 86.5 %. Every predictor built on confidence alone then guesses too high: thresholded confidence by 12.7 points on average on the residual networks.
- **Kinds unlike the others.** On the residual networks the judged predictor is worst for contrast (12.4 points) and rotation (11.6), and best for darkness (3.5) and occlusion (4.3). A line learnt on five kinds does not know how confidence or feature distance behave under the sixth.
- **The errors are still large enough to matter.** The judged predictor misses no broken condition on the residual networks, but raises an alarm in 20 % of the conditions that are fine. With 20 labelled new images the error is 7.2 points, about the same, and with 50 it is 4.6.
- **Label shift.** The judged predictor guesses 5.5 points too low. Assuming 90 % is off by only 4.8 points there, because coverage loses little, and thresholded confidence by 1.2. So label shift is not hard to predict in itself: the lines fitted to image shifts are wrong for it.
- **New image sets.** The judged predictor guesses too high by 4.6 points on CIFAR-10.1 and 7.6 on CIFAR-10.2 with the residual networks, but still raises the alarm in 97 % of the cases, and in none of the control.
- **The number of images matters little.** With 100 unlabelled images instead of 2,500 the judged predictor is off by 7.6 instead of 7.4 points on the residual networks, and by 4.9 instead of 2.4 on the transformer.

The error by the number of unlabelled images:

| Predictor | residual networks: 100 | 500 | all | transformer: 100 | 500 | all |
|---|---|---|---|---|---|---|
| probability of the sets | 18.0 | 17.5 | 16.9 | 4.8 | 4.8 | 4.6 |
| confident label | 29.5 | 29.3 | 29.1 | 10.8 | 11.5 | 11.3 |
| thresholded confidence | 15.5 | 14.9 | 14.3 | 4.0 | 2.4 | 1.9 |
| difference of confidences | 22.3 | 21.8 | 21.4 | 15.1 | 15.7 | 15.7 |
| feature distance | 11.2 | 10.2 | 10.1 | 7.7 | 5.7 | 5.4 |
| change of set size | 18.6 | 18.1 | 16.5 | 5.7 | 2.7 | 2.3 |
| regression on all | 7.1 | 6.8 | 6.7 | 4.0 | 2.2 | 2.1 |
| selected (judged) | 7.6 | 7.1 | 7.4 | 4.9 | 2.9 | 2.4 |

## Limits

- The fitted predictors need labelled reference images and shifts that can be applied to them. The shifts to test them are made by the same kind of formula. The new kinds of shift are still closed.
- The temperature was chosen on all 5,000 development images, and so also on the labels of those later used as new images. It is one number for each model.
- The fitted lines learn from the coverage of 2,500 reference images, and are judged against the stored coverage on test images. The two differ by 0.8 points on average.
- Each new set has only 2,000 images, so the coverage is known to about ±2 points.
- There are three residual networks and one transformer. The spread between transformers is not known.
- The transformer has seen many more images in its first training. Whether some of them are in the test sets was not checked.
- The accuracy of the transformer still rises with the image size (90.3 % at 160 pixels and 91.2 % at 192 pixels in a small comparison on development images). 192 pixels were chosen for the computing time.

## How to compute it again

```
python -m conformal.real distances control cifar10.1 cifar10.2
python -m conformal.strong sizes prepare clean noise blur contrast darkness rotation occlusion label
python -m conformal.part2             # statistics, hypotheses, figures and tables
python -m conformal.alarm seed0 --dataset fashion   # one model, also seed1 ... transformer
python -m conformal.alarm_report      # fits, errors and figures of the alarm
python -m conformal.repeat_rows       # draws stored rows and computes them again
```

The features of the transformer need more than an hour on four cores. Finished files are skipped, except by `sizes`, `prepare` and `distances`. Delete a file in `results/part2/` to compute it again.
