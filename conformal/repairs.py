"""Repairs for conformal prediction under shift.

Weighted conformal prediction: Tibshirani et al. (2019). Adaptive conformal inference: Gibbs
and Candès (2021). Recalibration with a few labels needs no code of its own: it is
`calibration.threshold` on the scores of the labelled new images. Adapted batch normalisation
is in `model.adapt_batchnorm`.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from conformal import calibration

L2_PENALTIES = (0.01, 0.1, 1.0, 10.0, 100.0)
MAX_LOG_WEIGHT = 30.0


def fit_logistic(x, y, l2):
    """Weights and intercept of a logistic regression with an L2 penalty on the weights."""

    def loss(parameters):
        weights, intercept = parameters[:-1], parameters[-1]
        z = x @ weights + intercept
        error = expit(z) - y
        value = np.logaddexp(0, z).sum() - y @ z + 0.5 * l2 * weights @ weights
        return value, np.append(x.T @ error + l2 * weights, error.sum())

    start = np.zeros(x.shape[1] + 1)
    result = minimize(loss, start, jac=True, method="L-BFGS-B", options={"maxiter": 1000})
    return result.x[:-1], result.x[-1]


class DomainClassifier:
    """Separates old from new images in feature space and returns density ratios.

    It needs no labels of the images. The penalty is the one with the smallest log loss in
    two-fold cross-validation. Row i of `old` and of `new` goes into the same fold, so a clean
    image and its shifted copy are never on both sides.
    """

    def __init__(self, old, new, penalties=L2_PENALTIES):
        old, new = np.asarray(old, dtype=np.float64), np.asarray(new, dtype=np.float64)
        x = np.concatenate([old, new])
        y = np.concatenate([np.zeros(len(old)), np.ones(len(new))])
        fold = np.concatenate([np.arange(len(old)) % 2, np.arange(len(new)) % 2])
        self.mean, self.std = x.mean(axis=0), x.std(axis=0) + 1e-8
        x = (x - self.mean) / self.std
        losses = []
        for l2 in penalties:
            total = 0.0
            for k in (0, 1):
                weights, intercept = fit_logistic(x[fold != k], y[fold != k], l2)
                z = x[fold == k] @ weights + intercept
                total += (np.logaddexp(0, z) - y[fold == k] * z).sum()
            losses.append(total / len(y))
        self.penalty = penalties[int(np.argmin(losses))]
        self.log_loss = float(min(losses))
        self.weights, self.intercept = fit_logistic(x, y, self.penalty)
        self.prior = np.log(len(old) / len(new))

    def density_ratio(self, features):
        """Estimated density of the new condition divided by that of the old one."""
        x = (np.asarray(features, dtype=np.float64) - self.mean) / self.std
        z = x @ self.weights + self.intercept + self.prior
        return np.exp(np.clip(z, -MAX_LOG_WEIGHT, MAX_LOG_WEIGHT))


def weighted_thresholds(scores, weights, test_weights, alpha):
    """One threshold for each test image.

    `scores` and `weights` belong to the calibration images. The test image carries its own
    weight at an infinite score, so the threshold is infinite when that weight is large.
    """
    order = np.argsort(scores, kind="stable")
    total = np.cumsum(weights[order])
    target = (1 - alpha) * (total[-1] + test_weights)
    position = np.searchsorted(total, target * (1 - 1e-12))
    return np.append(scores[order], np.inf)[position]


def effective_size(weights):
    """How many equally weighted images would carry the same information."""
    return float(weights.sum() ** 2 / (weights**2).sum())


def adaptive_thresholds(calibration_scores, stream_scores, alpha, gamma):
    """Adaptive conformal inference over a stream.

    `stream_scores` holds the score of the true label of each image in the order of arrival.
    The label is known only after the prediction. A miss lowers the working error level and so
    widens the next sets; a hit raises it a little. Returns one threshold per image.
    """
    ordered = np.sort(calibration_scores)
    limits = np.empty(len(stream_scores))
    level = alpha
    for i, value in enumerate(stream_scores):
        if level <= 0:
            limits[i] = np.inf
        elif level >= 1:
            limits[i] = -np.inf
        else:
            rank = calibration.threshold_rank(len(ordered), level)
            limits[i] = ordered[rank - 1] if rank <= len(ordered) else np.inf
        level += gamma * (alpha - (value > limits[i]))
    return limits


def window_coverage(covered, window):
    """Coverage among the last `window` images, from the first full window on."""
    total = np.concatenate([[0.0], np.cumsum(covered, dtype=float)])
    return (total[window:] - total[:-window]) / window


def recovery_time(curve, window, change, level):
    """Images after the change until a window made only of new images reaches `level`.

    `curve` is the result of `window_coverage`. Returns None if it never does.
    """
    ends = np.arange(window, window + len(curve))
    good = np.flatnonzero((ends >= change + window) & (curve >= level))
    return int(ends[good[0]] - change) if len(good) else None
