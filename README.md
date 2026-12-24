# Does the 90 % Promise Survive?

Conformal prediction under distribution shift, and what it costs to repair.

Conformal prediction turns any classifier into one that answers with a set of labels and promises that the true label is inside, for example, 90 % of the time. The promise needs new data to look like the calibration data. This project measures what is left of it when images become blurred, noisy or dark, and compares repairs by what they cost in extra labels and larger sets.

**Status:** milestone 1 of 4 is done: conformal prediction on clean images. The shifts and the repairs come next. The question, hypotheses, methods and milestones are in [docs/plan.md](docs/plan.md).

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

## How it works

A small residual network is trained on the training images. 5,000 of them are held out as development images, where the temperature of the softmax and the two RAPS settings are chosen. A score says how badly each label fits an image. The threshold is a corrected 90 % quantile of the scores of the true labels on the calibration images. The set of a new image holds every label with a score up to the threshold.

## How to run it

Python 3.12 or newer. The trained weights and network outputs are in `results/`, so the results can be computed again without training.

```
pip install -e ".[dev]"
python -m conformal.evaluate   # results/clean/
python -m conformal.figures    # figures/ and the table above
pytest
```

To train again from the start:

```
python -m conformal.data            # downloads both data sets into data/
python -m conformal.train fashion   # about 20 minutes per seed on one CPU core
python -m conformal.train cifar10   # about 70 minutes per seed on one CPU core
```

## Limits

- These numbers are for clean images only.
- The intervals over models do not include the choice of the 10,000 test images.
- The networks are small and do not reach the best known accuracy.

## License

[MIT](LICENSE)
