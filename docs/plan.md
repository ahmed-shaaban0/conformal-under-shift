# Research plan: does the 90 % promise survive?

## Question

Conformal prediction turns any classifier into one that answers with a set of labels and promises that the true label is inside, for example, 90 % of the time. The promise needs new data to look like the calibration data. **What is left of it when images become blurred, noisy or dark, and which repair brings it back at the lowest cost in extra labels and larger sets?**

## Hypotheses (written before any experiment)

- **H1.** Coverage falls well below 90 % under shift, and it falls more for the score with the smallest sets (LAC) than for the adaptive ones (APS, RAPS).
- **H2.** Weighted conformal prediction, which needs only unlabelled images from the new condition, repairs mild shift but not strong shift, because few calibration images still resemble the new ones.
- **H3.** About 50 labelled images from the new condition are enough to restore coverage, and beat every repair that uses no labels.
- **H4.** Adapting batch normalisation first makes every method cheaper, because the classifier itself recovers.

A hypothesis that turns out wrong is reported as wrong.

## Data and models

- Fashion-MNIST for the full study, and CIFAR-10 to check whether the conclusions hold on colour images. The 10,000 test images of each are divided at random into 5,000 for calibration and 5,000 for testing.
- Sources: [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) from its repository, CIFAR-10 as PNG files from the [fast.ai mirror](https://s3.amazonaws.com/fast-ai-imageclas/cifar10.tgz).
- Shifts written from scratch in five strengths: Gaussian noise, blur, low contrast, darkness, rotation, occlusion. Label shift as a separate case. The strengths are fixed before any conformal result is computed.
- A small residual network with batch normalisation, trained on a CPU, with five training seeds (three on CIFAR-10), and an ensemble of them.

## Methods

1. **Scores:** LAC (Sadinle et al., 2019), APS (Romano et al., 2020), RAPS (Angelopoulos et al., 2021). All three use probabilities after temperature scaling. The temperature and the RAPS penalty and `k_reg` are chosen on 5,000 training images held out from training.
2. **No repair:** thresholds from clean calibration data.
3. **Weighted conformal prediction** (Tibshirani et al., 2019), with weights from a classifier that separates old from new images in feature space.
4. **A few new labels:** recalibration with 10, 20, 50, 100 and 200 labelled images from the new condition, with the exact finite-sample correction.
5. **Batch normalisation adapted** to unlabelled new images, alone and combined with 2 to 4.
The unlabelled new images for 3 and 5 are the 5,000 development images with the shift applied, and the labelled ones for 4 come from the calibration half. This was fixed in milestone 2: one classifier or adapted model then serves all splits, and no test image is used to fit anything.

6. **Streams:** adaptive conformal inference (Gibbs and Candès, 2021) when the shift grows slowly or arrives suddenly and the labels come after the prediction.

## Evaluation

- Coverage, mean set size, coverage of the worst class, and share of single-label answers. For streams, coverage in a sliding window and the time needed to recover.
- 100 random calibration and test splits per model, five models, intervals over models. The expected spread of coverage from a finite calibration set (a Beta distribution, here Beta-binomial because the test set is finite) is drawn in the figures, so luck is not mistaken for an effect.
- The main figure shows coverage against set size for every repair, one panel per shift.

Fixed in milestone 3, before the results of the new runs were looked at (noise at severity 3 had been seen in milestone 2):

- A repair restores coverage in a condition (data set, shift, severity) if the average is at least 89 %. A condition is broken if coverage without repair is below that. H2 to H4 are judged with LAC on the six image shifts. The sets of weighted conformal prediction count as useful up to 1.5 times the size with 200 new labels.
- Label shift makes the classes that are hardest for the ensemble on development images most frequent, 2 to 50 times as frequent as the rarest. 1,200 test images are drawn per split.
- The step size of adaptive inference is chosen from 0.001, 0.005, 0.02 and 0.05 by the smallest mean distance of the windowed coverage from 90 % on streams of development images. The value of its authors (0.005) is reported as well.

## Milestones

- [x] **1. Conformal prediction on clean data.** Data loading, network and training, the three scores, tests (coverage on synthetic exchangeable data follows the Beta distribution, sets are nested, RAPS with no penalty equals APS), continuous integration, clean-data results.
- [x] **2. Shift and repairs.** The shifts, weighted conformal prediction, few-label recalibration, adapted batch normalisation, adaptive conformal inference, tests for each, first results on one shift.
- [x] **3. Experiments.** All shifts, strengths, scores and repairs with five models, label shift, streams, statistics, figures, hypotheses checked one by one.
- [x] **4. Report.** Four-page report in `paper/`, final README, every number checked against the result files.

The second part, milestones 5 to 9, is planned in [plan2.md](plan2.md).

## Working rules

- Every number in the README and the report comes from a script in this repository. Raw results are stored in `results/` as CSV or JSON, with seeds and settings.
- Settings are chosen on training or development conditions, never on test conditions, and baselines are tuned with the same care as the proposed method.
- Negative results and wrong hypotheses are reported like any other result. If the plan has to change, it is changed here, with the reason.
- `docs/log.md` is the lab log: short dated entries with what was done, the main numbers, decisions and open problems.
- `ruff` and the tests pass on every commit. Large jobs save partial results and can resume.
- The report is written in Typst (`paper/report.typ`, `paper/report.pdf`), four pages in two columns: abstract, question, related work, method, experiments, results with intervals, the hypotheses one by one, limits. It cites the works in `docs/references.bib`, each only for what it says.
- The final README starts with the main result and figure, followed by the results table, how it works, how to run it, limits and a link to the report. A script checks every number in the README and the report against the result files.

## Known limits

Small images and small networks. Artificial shifts are cleaner than real ones. Conformal prediction gives an average guarantee, not one for each image.
