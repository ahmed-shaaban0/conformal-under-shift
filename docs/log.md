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

## 2026-12-26: milestone 3, experiments

Done:

- `conformal/experiment.py` now runs one shift for one data set with all single models and the ensemble, plus label shift. `conformal/analysis.py` replaces `shift_figures.py`: averages with intervals, hypothesis counts, figures and tables.
- All six image shifts in five severities, clean, and label shift: 16 runs of one shift and data set, four at a time on four cores, about 80 minutes.
- The noise run of milestone 2 was computed again in the new layout. Coverage without adaptation is identical. With adapted batch normalisation it differs by up to 0.8 points, because the statistics are now collected in batches of 600 instead of 500.

Main numbers, LAC, mean over 30 shifted conditions, Fashion-MNIST / CIFAR-10 (details in `results/shift/`):

- Coverage without repair 52.9 / 57.6 %. Weighted 85.3 / 87.8 %. Adapted batch normalisation alone 84.3 / 90.3 %.
- 50 new labels: 90.2 / 90.3 % with sets of 3.82 / 3.75. With adapted batch normalisation: 90.0 / 90.3 % with 2.05 / 2.25.
- H1 holds. H2 is wrong. H3: 50 labels restore coverage but do not always beat the free repairs. H4 holds with new labels, not for every method.
- Adaptive inference with step 0.05: recovery after about 100 images, but 20 / 16 % of the sets in the sudden stream hold all ten labels.

Decisions:

- Criteria, label shift and the step size rule are written in the plan.
- Prediction batches are 100 instead of 1,000 images, about twice as fast on this CPU. Outputs in evaluation mode do not depend on the batch.
- The ensemble uses the mean probabilities of its members and, for the domain classifier, their features side by side.

Open problems for milestone 4:

- The chosen step size is at the end of the grid. A rule that also counts set size would likely choose a smaller one.
- Streams were run without adapted batch normalisation.
- With 5,000 images and batches of 600, the last batch of 200 counts as much as each of the others in the adapted statistics. The effect is small (see above). Equal batches would be cleaner.
- H2 to H4 are only counted for LAC. APS and RAPS numbers are in `results/shift/summary.csv`.
- The report, and a script that checks every number in README and report against the result files.

## 2026-12-27: milestone 4, report and final README

Done:

- `paper/report.typ` and `paper/report.pdf`, four pages in two columns. `conformal/report.py` writes its tables and figures from the result files and builds the PDF.
- `conformal/check.py` checks every number in the README, `docs/results.md` and the report: each must be part of a phrase or table line built from `results/`. The tests run it.
- The README now starts with the main result, then the results table, how it works, how to run it and limits. The other tables moved to `docs/results.md`.

Main numbers are unchanged. New in the report: intervals over models for the main table, and the H3 counts for APS and RAPS (50 labels are often beaten by a repair without labels for them too).

Decisions:

- Added the CIFAR-10 technical report (Krizhevsky, 2009) to the references.
- Removed the run time of the shift experiments from the README, because no result file records it.
- The open points of milestone 3 stay as they are and are listed under limits: the step size at the end of the grid, streams without adapted batch normalisation, the smaller last batch, and H2 to H4 judged with LAC.

All four milestones are done.

## 2026-12-29: milestone 5, real shift and a stronger network

Done:

- Readers for CIFAR-10.1 and 10.2 with checksums, the port of the Ti/16 transformer (`conformal/vit.py`), its linear layer and all repairs under every shift (`conformal/strong.py`), and all repairs on the new sets and a control (`conformal/real.py`).
- `conformal/part2.py` for statistics, figures and tables, `conformal/repeat_rows.py` for repeated rows, and `docs/results2.md`, whose numbers `conformal/check.py` checks.

Main numbers, LAC, CIFAR-10.1 / 10.2:

- Coverage without repair: residual networks 80.9 / 76.7 %, transformer 79.9 / 77.5 %. With 50 labels all are between 89.7 and 90.3 %.
- Gain of adapted batch normalisation over the control: 0.5 / 0.5 points.
- Under the 30 image shifts the transformer covers 57.7 % without repair (residual networks 57.6 %). With 50 labels its sets hold 2.71 instead of 3.75 labels.
- H5 is half right: the coverage on CIFAR-10.2 is below the expected range. H6 is wrong in its first half (smaller sets in 30 of 33 conditions) and holds in its second.

Checks:

- The port gives the same features as the implementation in the `timm` package on 32 images at 224 pixels.
- No new image is a near copy of a CIFAR-10 image in pixel distance (`results/part2/real/distances.csv`).
- `repeat_rows`: 8 rows drawn at random (3 of the first part, 2 of the transformer, 3 of the new sets) were computed again from the images with all rows of the same model and condition. All agree up to the rounding of the files.

Decisions:

- The rules for judging H5 and H6 were written into the plan before the results.
- Ten divisions share one draw of 800 unlabelled images, because each draw needs its own adapted networks.
- The transformer works at 192 pixels. Its accuracy was still rising with the size, so 224 pixels would probably be a little better.
- `evaluate_model` in `conformal/experiment.py` now takes the settings of the scores as an argument. The rows of the first part do not change.

Open problems for milestone 6:

- The mean set size does not change on the new sets while the coverage falls by 9 to 14 points. A predictor built on set sizes alone will miss this.
- The features of the transformer under shift are not stored in the repository, because they are too large. They need more than an hour to compute.
- Overlap between ImageNet-21k and the test sets was not checked.

## 2026-12-31: milestone 6, an alarm without labels

Done:

- Predictors of the coverage (`conformal/predictors.py`), their inputs for 9 models and every condition (`conformal/alarm.py`), fits, errors and two figures (`conformal/alarm_report.py`). The rules for judging H7 were committed before any predictor was computed.

Main numbers, mean error over the image shifts in points of coverage, each kind left out in turn:

- Judged predictor: residual networks 7.4 ± 4.1, transformer 2.4 ± 1.6. H7 fails on the residual networks. No predictor is below 5 there.
- Label shift: 6.1 and 1.5. Thresholded confidence gives 1.2 on the residual networks, so the error comes from the fit to image shifts.
- 20 labelled images give 7.2, about the same as the judged predictor on the residual networks.
- As an alarm below 87 % it misses no broken image shift and raises 20 % false alarms (3 of 15 fine conditions).

Checks:

- New images and reference images are different images, so no predictor compares an image with its own shifted copy. The fits read no test image and nothing of the left-out kind, and a test hides the truth from the predictors.
- `repeat_rows --seed 6 --number 2`: all 8 rows, two of each group, agree up to the rounding of the files.

Decisions:

- The unlabelled images are 2,500 of the development images, half as many as the repairs of the first part used, to keep the other half as reference.
- The mean probability of the sets was added to the predictors of the plan.

Open problems for milestone 7:

- The residual networks are confidently wrong under noise, contrast and rotation. An alarm from labels does not depend on this.
- The alarm has few fine conditions to be wrong about, so its false alarm rate is poorly known.
- The adapted models were not watched. The new kinds of shift are still closed.
