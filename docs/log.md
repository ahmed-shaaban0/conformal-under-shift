# Lab log

## 2026-12-24: milestone 1, conformal prediction on clean data

Done:

- Data loading, a residual network with one block per stage, training, the LAC, APS and RAPS scores, split conformal calibration, evaluation, figures, tests and GitHub Actions.
- Trained 5 seeds on Fashion-MNIST (width 16, 15 epochs, 77,754 parameters) and 3 seeds on CIFAR-10 (width 32, 20 epochs, 308,650 parameters). Shift by 2 or 4 pixels and horizontal flip as augmentation.

Main numbers (details in `results/clean/summary.csv`):

- Test accuracy: Fashion-MNIST 92.2 to 92.6 %, CIFAR-10 88.3 to 89.2 %.
- Coverage at a 90 % target: 89.8 to 90.0 % for every score. Spread between splits about 0.6 points, as the Beta-binomial distribution predicts.
- Mean set size of single models, LAC / APS / RAPS: Fashion-MNIST 0.952 / 1.110 / 0.975, CIFAR-10 1.022 / 1.313 / 1.037.
- Worst class coverage, LAC / APS / RAPS: Fashion-MNIST 68 / 86 / 75 %, CIFAR-10 80 / 88 / 79 %.

Decisions:

- Temperature scaling before all scores, fitted on the development images.
- APS and RAPS are randomised, so sets can be empty. The share of empty sets is reported.
- RAPS is tuned for the smallest mean set size on halves of the development images.
- Saved per model: weights (`results/models/`), logits for the development and test images (`results/outputs/`). Features are not saved. `conformal.model.predict` recomputes them from the weights.

Open problems:

- Every model chose the largest penalty (1.0) and the smallest `k_reg` (1). Then RAPS sets rarely hold more than one label and are not very adaptive, which matters for H1. Before the shift experiments, decide on development data whether set size is the right tuning target.
- Coverage differs a lot between classes. Shift results should keep reporting the worst class.

## 2026-12-25: milestone 2, shifts, repairs and first results on noise

Done:

- Six image shifts in five strengths and label shift (`conformal/shifts.py`). Strengths were fixed before any conformal result on shifted images.
- Weighted conformal prediction, adaptive conformal inference, window coverage and recovery time (`conformal/repairs.py`), adapted batch normalisation (`model.adapt_batchnorm`), tests for each.
- `conformal/experiment.py`: one shift, all strengths, scores and repairs, single models. Run for noise (5 and 3 models, 100 splits).

Main numbers, severity 3, LAC, Fashion-MNIST / CIFAR-10 (details in `results/shift/noise/`):

- Accuracy falls from 92.4 / 88.9 % to 45.5 / 20.7 %. With adapted batch normalisation it is 82.6 / 60.0 %.
- Coverage without repair: 34.2 / 20.1 %.
- 100 new labels: 89.6 / 90.1 % with sets of 3.64 / 6.68 labels. With adapted batch normalisation: 89.7 / 90.2 % with 1.22 / 2.94 labels.
- Weighted: 97.6 / 94.8 % with sets of 9.45 / 9.39 labels. Effective number of calibration images 3.4 / 1.1 out of 10,000.
- Sudden stream: coverage after the change 34 / 20 % without repair and 89 / 89 % with adaptive inference. Lowest window of 100 images 72 / 70 %.

Decisions:

- RAPS stays tuned for set size, as in the plan and milestone 1. On development images of one model per data set, a penalty of 1 and `k_reg` 1 gave the smallest sets and nearly always one label. So APS is the adaptive score when H1 is judged, and RAPS the small-set one.
- Unlabelled new images are the shifted development images (see the plan).
- The domain classifier chose the smallest L2 penalty offered, so the grid was extended downwards (0.01). The rule is still the smallest cross-validated log loss, without image labels.
- The stream window went from 500 to 100 images after a first look: with 500 the recovery time could not be below 500. Recovery time counts the images until a window of only new images reaches 89 %, so its smallest value is 100.

Open problems for milestone 3:

- Weights are not clipped below exp(30). Clipping or a weaker classifier might help weighted conformal prediction; any such choice must be made without test labels.
- The step size of adaptive inference (0.005) is taken from its authors. Tune it on development streams.
- Adapted batch normalisation alone overcovers because calibration is clean. Keep this in mind for H4, which speaks of cost: compare set sizes at matched coverage.
- Run the other five shifts, label shift and the ensemble. The noise run took about 40 minutes, mostly CIFAR-10, so time the run before starting all shifts.
