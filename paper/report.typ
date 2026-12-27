#import "layout.typ": *

#show: layout

#title-block[
  *Abstract.* Conformal prediction turns a classifier into one that returns a set of labels which
  holds the true label, for example, 90 % of the time, as long as new data look like the
  calibration data. We measure what is left of this promise for small image classifiers when the
  images become noisy, blurred, dark, faded, rotated or partly hidden, and compare repairs by the
  labels they need and the size of their sets. Without repair the score with the smallest sets
  covers 52.9 % on Fashion-MNIST and 57.6 % on CIFAR-10, averaged over 30 shifted conditions.
  Recalibration with a few labelled images of the new condition restores coverage in every
  condition. With 50 of them and batch normalisation adapted to unlabelled new images, the sets
  hold 2.05 and 2.25 labels on average. Repairs without labels work in some conditions and fail
  in others.
]

= Question

A conformal classifier answers with a set of labels and promises that the true one is inside with
a chosen probability @vovk2005 @angelopoulos2023. The promise rests on calibration and new data
being exchangeable. Cameras get dirty, light changes and objects are half hidden, so this
assumption often fails in use. We ask what is left of a 90 % promise under such shifts, and which
repair brings it back at the lowest cost in extra labels and larger sets.

Four hypotheses were written down before any experiment. *H1:* coverage falls well below 90 %
under shift, more for the score with the smallest sets than for adaptive scores. *H2:* weighted
conformal prediction repairs mild shift but not strong shift. *H3:* about 50 labelled new images
are enough to restore coverage, and beat every repair without labels. *H4:* adapting batch
normalisation first makes every method cheaper.

= Related work

We compare three scores. LAC uses one minus the probability of a label and aims at the smallest
average sets @sadinle2019. APS sums the probabilities down to the label, which adapts the set size
to the image @romano2020. RAPS adds a penalty on low ranked labels to APS to shrink its sets
@angelopoulos2021.

Without exchangeability, the loss of coverage can be bounded by how far the distributions of the
data are apart @barber2023. When only the inputs change and the ratio of the new to the old
density is known, weighting the calibration scores by this ratio restores the guarantee
@tibshirani2019. Weights can also correct a change of the class frequencies @podkopaev2021.
For data that arrive one by one, adaptive conformal inference moves the error level after every
observed label and keeps the long-run coverage on target @gibbs2021.

Image classifiers lose accuracy under common corruptions @hendrycks2019. Taking the statistics of
batch normalisation from unlabelled corrupted images wins back part of it @schneider2020.

= Method

*Sets.* A score says how badly a label fits an image. With $n$ calibration images, the threshold
is the $ceil((n + 1)(1 - alpha))$-th smallest score of their true labels, with $alpha = 0.1$, and
the set of a new image holds every label with a score up to the threshold. All scores use softmax
probabilities after temperature scaling. APS and RAPS are randomised. The temperature and the two
RAPS settings are chosen on 5,000 development images held out from training. RAPS is tuned for
small sets.

*Repairs.* _Weighted_ conformal prediction weights each calibration image by an estimate of the
density ratio from a logistic regression that separates old from new images in the space of the
network features. _Labels_ takes the threshold from 10, 20, 50, 100 or 200 labelled images of the
new condition alone, with the same finite-sample correction. _Adapted BN_ replaces the statistics
of batch normalisation with those of unlabelled new images and can be combined with the others.
_Adaptive inference_ changes the working error level by $gamma (alpha - e_t)$ after image $t$,
where $e_t$ is one for a miss and zero otherwise.

= Experiments

*Data and models.* Fashion-MNIST @xiao2017 carries the full study and CIFAR-10 @krizhevsky2009
checks the conclusions on colour images. A residual network @he2016 with batch normalisation and
one block in each of three stages is trained on a CPU, with 5 seeds on Fashion-MNIST and 3 on
CIFAR-10. The mean test accuracy is 92.4 % and 88.9 %.

*Splits.* The 10,000 test images are divided 100 times into 5,000 for calibration and 5,000 for
testing. Only the testing half is judged under shift. Labelled new images come from the
calibration half. The unlabelled new images are the development images with the shift applied,
so no test image is used to fit anything.

*Shifts.* Gaussian noise, Gaussian blur, low contrast, darkness, rotation and occlusion by a grey
square, each in five strengths that were fixed before any conformal result was computed. This
gives 30 conditions for each data set. Label shift is a separate case: the classes that are
hardest on development images become more frequent, up to 50 times as frequent as the rarest.

*Criteria.* A condition is _broken_ if coverage without repair is below 89 %, and a repair
_restores_ it at 89 % or more. H2 to H4 are judged with LAC. Intervals are 95 % $t$ intervals
over the models. They do not include the choice of the test images.

= Results

#wide-figure("figures/main_fashion.png")[Coverage against set size on Fashion-MNIST at severity 3.
  A good repair lies on or above the dotted line and far to the left.]

*Clean images.* All scores keep the promise (@tab-clean). The average hides the classes: the
least covered class of LAC is far below 90 %. APS covers the classes most evenly and pays with
larger sets.

#clean-table[Clean test images, single models. Coverage in percent.] <tab-clean>

#shift-table[LAC over the 30 image-shift conditions of each data set: mean coverage in percent,
  mean set size and the number of conditions restored. BN says whether batch normalisation was
  adapted.]

*No repair.* The promise mostly breaks (@tab-shift). The sets do not grow to warn of it: LAC
returns 0.80 labels on average on Fashion-MNIST, so many sets are empty or hold one wrong label.
Noise at severity 3 takes the accuracy down to 45.5 % on Fashion-MNIST and 20.7 % on CIFAR-10.

*Labels.* Recalibration restores all 30 conditions with as few as 10 labels. More labels do not
raise the average coverage, but they make it dependable: the standard deviation of coverage over
the draws is 8.5 points with 10 labels, 4.1 with 50 and 2.2 with 200 on Fashion-MNIST. A single
user with 10 labels can therefore end far below the promise.

*Weighted conformal prediction* restores 17 conditions on Fashion-MNIST and 15 on CIFAR-10. It
pays with large sets: in 42.7 % and 44.3 % of the cases the threshold is infinite and the set
holds all labels. The reason is visible in the weights. Under noise at severity 3 the 10,000
calibration images carry the information of only 3.4 and 1.1 equally weighted images.

*Adapted BN* without labels lifts the mean coverage to 84.3 % and 90.3 %, but the worst condition
on Fashion-MNIST still covers only 12.1 %. Together with labels it helps more reliably: the
classifier recovers, so the sets hold fewer labels (@fig-cifar).

*Ensemble.* An ensemble of the models restores 25 and 23 conditions with weighted conformal
prediction and no adaptation, with larger sets of 6.72 and 6.11 labels.

#wide-figure("figures/main_cifar10.png", name: "fig-cifar")[The same as for Fashion-MNIST, on CIFAR-10.]

*Label shift* is mild compared with the image shifts (@tab-label). Weighted conformal prediction
wins back part of the loss with small sets. Adapting batch normalisation to a skewed set of
images makes coverage worse.

#label-table[Label shift with a ratio of 50, LAC. Coverage in percent.] <tab-label>

*Streams.* In 5,000 images the shift of severity 3 arrives half way, and each label is known
after the prediction (@tab-stream). Without repair coverage stays low. Adaptive inference brings
the coverage after the change close to 90 %. With the step size 0.005 of its authors a window of
100 images is back at 89 % after a median of 204 images on Fashion-MNIST and 222 on CIFAR-10.
The step size 0.05, chosen on streams of development images, needs 102 images, about the minimum
that the window allows. The price is that 20.3 % and 16.1 % of the sets in the whole stream hold
all labels.

#stream-table[Sudden streams, LAC, mean over the six shifts. Method is none or the step size.
  Coverage after the change and the share of sets with all labels in percent.] <tab-stream>

= The hypotheses one by one

*H1 holds.* Mean coverage without repair over the 30 conditions, Fashion-MNIST and CIFAR-10:
LAC 52.9 ± 1.4 % and 57.6 ± 1.1 %, APS 69.8 ± 2.6 % and 75.3 ± 2.3 %, RAPS 57.5 ± 1.7 % and
61.1 ± 1.3 %. LAC is 16.9 ± 1.4 and 17.7 ± 3.4 points below APS, and 4.6 ± 0.3 and 3.5 ± 0.7
points below RAPS. APS pays for this with sets that are larger under shift. RAPS, tuned for small
sets, behaves much like LAC (@fig-severity).

#figure(
  image("figures/severity.png", width: 100%),
  caption: [Coverage without repair against severity, mean over the six image shifts.],
) <fig-severity>

*H2 is wrong.* Of the broken conditions at severities 1 and 2, weighted conformal prediction
restores 6 of 10 on Fashion-MNIST and 3 of 9 on CIFAR-10. At severities 4 and 5 it restores 6 of
12 and 7 of 12. It fails often on mild shift too, and its success does not follow the severity.
Counting only sets at most 1.5 times as large as with 200 labels, the numbers are 4 of 10 and 2
of 9 for mild shift, and 3 of 12 and 5 of 12 for strong shift.

*H3 holds only in its first half.* 50 labels restore all 30 conditions of both data sets. But in
16 of 28 broken conditions on Fashion-MNIST and 13 of 27 on CIFAR-10, a repair without labels
also restores coverage, and with smaller sets. It is not the same repair each time, and we did
not find or test a way to pick it without labels. With adapted BN added to the 50 labels, this
happens in only 2 and 3 conditions.

*H4 holds with new labels, not for every method.* With 50 labels adapted BN makes the sets
smaller in 30 and 29 of 30 conditions, on average 0.66 and 0.70 times as large. With weighted
conformal prediction the sets are smaller in only 18 and 20 conditions and about the same size on
average. Without repair they grow in every condition, because the sets without adaptation were
small and wrong. Adaptation then restores 20 conditions on each data set, instead of 2 and 3.

*Other scores.* The same counts for APS and RAPS were not part of the criteria. They agree that
50 labels restore every condition and are often beaten by a repair without labels: in 17 of 22
and 10 of 21 broken conditions for APS, and in 20 of 29 and 13 of 27 for RAPS.

= Limits

The shifts are artificial and applied to finished images, which is cleaner than a real camera.
The unlabelled new images are 5,000 images of exactly one new condition (600 under label shift).
With few or mixed images, weighted conformal prediction and adapted BN may do worse. In the
adapted statistics the last, smaller batch counts as much as each full one. The weights come from
one kind of domain classifier and are hardly clipped, so a better estimate of the density ratio
could change H2. The chosen step size is the largest one tried, and streams were run without
adapted BN. The networks and images are small, and with 3 models the intervals on CIFAR-10 are
rough. Finally, the guarantee of conformal prediction is an average over images and calibration
sets, not a promise for each image or class.

The code, the trained weights and all result files are in the repository
#link("https://github.com/ahmed-shaaban0/conformal-under-shift")[conformal-under-shift].

#bibliography("/docs/references.bib", title: "References", style: "ieee")
