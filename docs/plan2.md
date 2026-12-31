# Research plan, part 2: knowing when the promise is broken

The first part ([plan.md](plan.md)) showed that the 90 % promise breaks under image shift and that a few labelled images repair it. It ended with a gap: the repairs without labels work in some conditions and fail in others, and nothing tells the user which case it is. This part builds the missing alarm, spends labels only when they are needed, and checks everything on real shifts and a stronger network.

## What the first part left open

- We did not find or test a way to tell without labels whether the promise still holds.
- The number of labels was fixed in advance, also when nothing was broken.
- All shifts were made by a formula. Images that differ because other people collected them were not tried.
- The networks were small.
- The 5,000 unlabelled images came from exactly one new condition.

## Data and models

- **Real shift:** CIFAR-10.1 (Recht et al., 2018; version 6, 2,000 images) and CIFAR-10.2 (its test part, 2,000 images), collected again by the recipe of CIFAR-10. From `https://raw.githubusercontent.com/modestyachts/CIFAR-10.1/master/datasets/cifar10.1_v6_data.npy` (and `_labels.npy`) and `https://raw.githubusercontent.com/modestyachts/cifar-10.2/master/cifar102_test.npz`.
- **Shifts by formula:** the six kinds and five strengths of the first part, and new kinds that are used for nothing but the last test of the alarm: JPEG compression, pixelation, colour cast, and pairs of shifts at once.
- **Stronger network:** a small vision transformer trained on ImageNet-21k (Ti/16, Steiner et al., 2022) from `https://storage.googleapis.com/vit_models/augreg/Ti_16-i21k-300ep-lr_0.001-aug_none-wd_0.03-do_0.0-sd_0.0.npz`, used as a fixed feature extractor at a reduced image size with a linear layer trained on CIFAR-10. A test checks the port of the weights.

## Questions and hypotheses

Written on 28 December 2026, after the results of the first part and before any experiment of this one. A hypothesis that turns out wrong is reported as wrong.

- **H5, real shift.** On CIFAR-10.1 and 10.2 the coverage without repair falls below 88 %, but stays above 80 %, and 50 labels repair it. Adapted batch normalisation, which helped most under shifts by formula, does not help here.
- **H6, a stronger network.** The transformer gives smaller sets in every condition, but it does not save the promise: averaged over the shifts by formula its coverage stays below 85 %.
- **H7, an alarm without labels.** Coverage can be predicted from unlabelled images with a mean absolute error below 5 points on kinds of shift that were not used to build the predictor. It fails for label shift.
- **H8, labels one at a time.** A sequential test that may stop at any time finds a coverage below 80 % with a median of at most 30 labels, with at most 5 % false alarms over the whole stream.
- **H9, sets that are robust by design.** Robust conformal prediction keeps the promise under strong shift only with sets of more than five of the ten classes, so 20 labels are cheaper.
- **H10, the whole rule.** Watch without labels, ask for labels only after an alarm, stop asking when the test is sure, then recalibrate with old and new images together. This rule reaches at least 89 % coverage in 90 % of the conditions with less than half of the labels of "always 50".

## Methods

1. **Predicting coverage.** The share of images whose set would hold a confident label, average thresholded confidence (Garg et al., 2022), difference of confidences, distance between feature statistics (Deng and Zheng, 2021), change of the set sizes, and a small regression on all of them. Fitted on some kinds of shift, tested on the others in turn, and at the end on the new kinds once.
2. **Sequential tests.** Betting confidence sequences for the coverage (Waudby-Smith and Ramdas, 2024) and the tracking test of Podkopaev and Ramdas (2022). Tests of the code: the false alarm rate over 10,000 streams without shift, and the time to an alarm for a known drop. Compared with a fixed sample and with a test that is repeated without correction, to show what goes wrong then.
3. **Robust sets.** Thresholds for all distributions within a divergence ball (Cauchois et al., 2024), with the radius chosen on development shifts.
4. **Better use of few labels.** Old and new calibration images together with weights, prediction-powered inference (Angelopoulos et al., 2023, `angelopoulos2023ppi`) with the network's own labels, and the plain threshold from new labels as in the first part.
5. **Adapting the network.** Batch normalisation from 16, 64, 256 and 5,000 unlabelled images and from mixed conditions, and entropy minimisation (Wang et al., 2021), alone and before the other steps.
6. **Who pays.** Coverage per class and per difficulty before and after each repair, with class-wise and clustered thresholds (Ding et al., 2023).
7. **A tool.** `python -m conformal.watch` reads saved network outputs and incoming labels, prints the predicted coverage, says when labels are needed and when to stop. Documented with one example.

## Evaluation

- Same splits, scores and intervals as in the first part; new image sets are split in half for calibration and testing 100 times. The small size of CIFAR-10.1 and 10.2 is shown in the intervals.
- Streams: 200 per condition, with no shift, sudden shift, slow shift and a shift that goes away again.
- Costs are given as labels asked for, set size, and share of images with coverage below 85 % while nobody knew.
- **Judging:** by the numbers in the hypotheses, with 95 % intervals over models and kinds of shift. The new kinds of shift are opened once, after every setting is fixed.

Fixed in milestone 5, before the coverage of any model on the new sets or of the transformer was computed:

- H5 and H6 are judged with LAC. For H5 the coverage is the average of the three residual networks. The intervals there are over the 2,000 images, because the few images are the largest source of chance. The transformer and the ensemble are reported next to it.
- The 2,000 images are divided into 1,000 for testing, 800 without labels and 200 with labels. The parts never overlap, so no repair sees a tested image. A control with 2,000 images of CIFAR-10 itself goes through the same steps, to separate the effect of the shift from that of the few images.
- 50 labels "repair" if the mean coverage is at least 89 %, as in the first part. Adapted batch normalisation "helps" if it raises the coverage without other repair by at least one point more than in the control, or makes the sets with 50 labels at least 5 % smaller.
- For H6 the set sizes are compared at equal coverage: with 50 new labels, without adaptation, in the 30 image shifts, on clean images, and on both new sets. The mean coverage without repair is taken over the 30 image shifts, with an interval over the six kinds.
- The transformer has no batch normalisation. Its features are standardised before the linear layer, and adapting this step takes the place of adapted batch normalisation. There is one pretrained network, so nothing is said about the spread between transformers.
- The image size of the transformer is chosen by the accuracy of a linear layer on development images, within the computing time at hand.

Fixed in milestone 6, before any predictor was computed:

- The target is the coverage of LAC with clean calibration and no repair, of one single model without adaptation, as stored in the result files. The residual networks of both data sets (8 models) are judged, the transformer is reported next to them. Ensembles are left out.
- The development images are divided into two halves. One is the clean reference, with labels. The other gives the unlabelled new images, so that no new image is a shifted copy of a reference image. The threshold inside the predictors comes from the reference half.
- The predictors: the share of images with a label of probability at least one minus the threshold (the "confident label"), the mean probability of the labels in the sets, average thresholded confidence and difference of confidences (both moved from accuracy to coverage), a straight line in the distance between feature statistics, a straight line in the change of the set size and of the share of empty sets, and a ridge regression on all of these.
- The lines and the regression are fitted for each model to the shifts of five kinds and clean images, with the coverage of the shifted reference half as the target. No test image and no image of the left-out kind is used.
- H7 is judged with one predictor for each model and left-out kind: the one with the smallest error in a second leave-one-kind-out round inside the five fitting kinds. All predictors are reported. The error is the mean absolute difference over the five severities, the six left-out kinds and the models, with a 95 % t interval over the kinds. The first half of H7 holds if the mean is below 5 points. It fails for label shift, as the hypothesis says, if the error there is 5 points or more.
- Compared with: always saying 90 %, the mean coverage of the fitting conditions, and the share of 20, 50 or 100 labelled new images that are covered.
- As an alarm, a predicted coverage below 87 % raises it. Reported are the share of conditions below 85 % that are missed, and the share of conditions at 89 % or more that raise it.
- The new kinds of shift stay closed until milestone 9.

## Milestones

- [x] **5. Real shift and a stronger network.** Readers with checksums, transformer features, all repairs of the first part on both, tests, first answers to H5 and H6.
- [x] **6. An alarm without labels.** The predictors, tests on kinds of shift left out, where they fail and why, first answer to H7.
- [ ] **7. Labels one at a time.** Sequential tests, streams, error rates checked by simulation, first answer to H8.
- [ ] **8. Robust sets, small batches, and who pays.** Robust conformal prediction, better use of few labels, small and mixed batches, coverage per class, first answer to H9.
- [ ] **9. The whole rule and second report.** The rule and the tool, the new kinds of shift once, statistics, H10, a six-page report `paper/report2.typ` and `paper/report2.pdf`, README with both parts, every number checked against the result files.

## Working rules

The rules of [plan.md](plan.md) stay in force. Added after the first part:

- `conformal/repeat_rows.py` draws stored result rows at random, computes them again in a fresh process and compares them. It is run before a result is reported, and its outcome goes into the log.
- No function changes a setting that another run can see. Settings are passed as arguments.
- New results get their own files (`results/part2/`). The files of the first part are not overwritten.
