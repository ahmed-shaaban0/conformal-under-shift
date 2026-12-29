# Results of the second part

The questions H5 to H10 are in the [plan](plan2.md). So far milestone 5 is done: real shift and a stronger network. The first part is in the [README](../README.md) and in [results.md](results.md). All numbers here are for the LAC score at the 90 % promise.

## Answers so far

| Hypothesis | Verdict | Evidence |
|---|---|---|
| H5: on CIFAR-10.1 and CIFAR-10.2 coverage falls below 88 % but stays above 80 %, 50 labels repair it, adapted batch normalisation does not help | half right | Without repair the residual networks cover 80.9 ± 1.7 % of CIFAR-10.1 and 76.7 ± 1.8 % of CIFAR-10.2, so the loss on CIFAR-10.2 is larger than expected. 50 labels bring both back, to 90.3 % and 89.8 %. Adapted batch normalisation adds 0.5 ± 0.5 and 0.5 ± 0.6 points more than in the control, too little to help. |
| H6: the transformer gives smaller sets in every condition, but its mean coverage under the image shifts stays below 85 % | first half wrong, second half holds | With 50 labels its sets are smaller in 30 of 33 conditions. The exceptions are noise at severities 4 and 5 and rotation at severity 1. Without repair it covers 57.7 ± 18.4 %, and the residual networks 57.6 ± 16.1 %. |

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

## Limits

- Each new set has only 2,000 images, so the coverage is known to about ±2 points.
- There are three residual networks and one transformer. The spread between transformers is not known.
- The transformer has seen many more images in its first training. Whether some of them are in the test sets was not checked.
- The accuracy of the transformer still rises with the image size (90.3 % at 160 pixels and 91.2 % at 192 pixels in a small comparison on development images). 192 pixels were chosen for the computing time.

## How to compute it again

```
python -m conformal.real distances control cifar10.1 cifar10.2
python -m conformal.strong sizes prepare clean noise blur contrast darkness rotation occlusion label
python -m conformal.part2             # statistics, hypotheses, figures and tables
python -m conformal.repeat_rows       # draws stored rows and computes them again
```

The features of the transformer need more than an hour on four cores. Finished files are skipped, except by `sizes`, `prepare` and `distances`. Delete a file in `results/part2/` to compute it again.
