# Does the 90 % Promise Survive?

Conformal prediction under distribution shift, and what it costs to repair.

Conformal prediction turns any classifier into one that answers with a set of labels and promises that the true label is inside, for example, 90 % of the time. The promise needs new data to look like the calibration data. This project measures what is left of it when images become blurred, noisy or dark, and compares repairs by what they cost in extra labels and larger sets.

**Status:** milestones 1 and 2 of 4 are done: conformal prediction on clean images, the shifts and repairs, and first results on one shift (Gaussian noise). The other shifts and the check of the hypotheses come next. The question, hypotheses, methods and milestones are in [docs/plan.md](docs/plan.md).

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

## First results: Gaussian noise

Calibration stays clean and noise is added to the test images. The table is for the LAC score at severity 3 of 5 (noise with standard deviation 0.12 for pixels in [0, 1]), averaged over the single models and 100 splits. The promise is 90 %.

| Repair | BN adapted | Fashion-MNIST coverage | set size | CIFAR-10 coverage | set size |
|---|---|---|---|---|---|
| no repair | no | 34.2 % | 0.63 | 20.1 % | 0.93 |
| weighted conformal | no | 97.6 % | 9.45 | 94.8 % | 9.39 |
| 10 new labels | no | 90.8 % | 4.22 | 90.8 % | 7.11 |
| 20 new labels | no | 90.9 % | 4.00 | 89.7 % | 6.78 |
| 50 new labels | no | 90.1 % | 3.75 | 89.9 % | 6.69 |
| 100 new labels | no | 89.6 % | 3.64 | 90.1 % | 6.68 |
| 200 new labels | no | 89.8 % | 3.64 | 90.0 % | 6.64 |
| no repair | yes | 96.8 % | 1.94 | 99.9 % | 8.64 |
| weighted conformal | yes | 94.7 % | 6.85 | 99.9 % | 9.99 |
| 10 new labels | yes | 91.1 % | 1.54 | 91.5 % | 3.68 |
| 20 new labels | yes | 91.3 % | 1.37 | 90.9 % | 3.31 |
| 50 new labels | yes | 90.2 % | 1.26 | 90.3 % | 3.03 |
| 100 new labels | yes | 89.7 % | 1.22 | 90.2 % | 2.94 |
| 200 new labels | yes | 89.8 % | 1.22 | 90.0 % | 2.88 |

![Coverage and set size under noise, for every score](figures/noise_repairs.png)

- Without repair the promise breaks: LAC covers 34 % on Fashion-MNIST and 20 % on CIFAR-10. APS loses less and still covers far too little.
- A few labelled noisy images restore the coverage. With 10 labels the average is right, but the coverage of a single draw varies by 7 to 10 points (standard deviation). With 200 it varies by about 2.
- Adapting batch normalisation first makes the sets with new labels much smaller, because the classifier recovers much of its accuracy.
- Adapted batch normalisation without new labels covers too much. The threshold still comes from clean images, and the adapted model handles clean images badly.
- Weighted conformal prediction does not work here. A classifier tells clean from noisy features almost without error, so very few calibration images carry the weight. At mild noise the coverage can fall below 90 %. At strong noise most sets hold all ten labels.

The second test is a stream of 5,000 images in which the labels arrive after each prediction. Adaptive conformal inference keeps the average coverage near 90 %, but after a sudden change it dips before it recovers.

![Coverage over a stream](figures/noise_stream.png)

The shifts, with their five strengths:

![One image of each data set under every shift](figures/shifts.png)

## How it works

A small residual network is trained on the training images. 5,000 of them are held out as development images, where the temperature of the softmax and the two RAPS settings are chosen. A score says how badly each label fits an image. The threshold is a corrected 90 % quantile of the scores of the true labels on the calibration images. The set of a new image holds every label with a score up to the threshold.

Three repairs change the threshold. Weighted conformal prediction weights each calibration image by how much it resembles the new ones, judged by a logistic regression on the network features. Recalibration takes the threshold from 10 to 200 labelled new images. Adaptive conformal inference moves the error level up and down after each label of a stream. A fourth changes the model: batch normalisation takes its statistics from unlabelled new images. These are the 5,000 development images with the shift applied, so no test image is used to fit anything. The labelled new images come from the calibration half.

## How to run it

Python 3.12 or newer. The trained weights and network outputs are in `results/`, so the results can be computed again without training.

```
pip install -e ".[dev]"
python -m conformal.evaluate   # results/clean/
python -m conformal.figures    # figures/clean_*.png and the clean table
python -m conformal.data       # the shift experiment needs the images
python -m conformal.experiment noise      # results/shift/noise/, about 40 minutes on four cores
python -m conformal.shift_figures noise   # figures/noise_*.png and the noise table
python -m conformal.shift_examples        # figures/shifts.png
pytest
```

To train again from the start:

```
python -m conformal.data            # downloads both data sets into data/
python -m conformal.train fashion   # about 20 minutes per seed on one CPU core
python -m conformal.train cifar10   # about 70 minutes per seed on one CPU core
```

## Limits

- Only one shift has been studied so far. The noise is artificial and is added after the images were made.
- The step size of adaptive conformal inference is the one of its authors (0.005) and was not tuned here.
- The intervals over models do not include the choice of the 10,000 test images.
- The networks are small and do not reach the best known accuracy.

## License

[MIT](LICENSE)
