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
