"""Split conformal prediction: threshold, prediction sets and what they achieve."""

import math

import numpy as np
from scipy.stats import betabinom


def threshold_rank(number, alpha):
    """Position, counting from one, of the calibration score that becomes the threshold."""
    return math.ceil((number + 1) * (1 - alpha) - 1e-9)


def threshold(scores, alpha):
    """Threshold from the scores of the true labels of the calibration images.

    It is infinite when there are too few images to promise the coverage.
    """
    rank = threshold_rank(len(scores), alpha)
    if rank > len(scores):
        return np.inf
    return float(np.partition(scores, rank - 1)[rank - 1])


def prediction_sets(scores, limit):
    """Boolean array (images, classes): which labels are in each set."""
    return scores <= limit


def split(number, size, seed):
    """Random calibration and test indices."""
    order = np.random.default_rng(seed).permutation(number)
    return order[:size], order[size:]


def class_coverage(sets, labels):
    """Coverage among the images of each class that occurs."""
    covered = sets[np.arange(len(labels)), labels]
    return np.array([covered[labels == k].mean() for k in np.unique(labels)])


def metrics(sets, labels):
    """Coverage, mean set size, worst class coverage and shares of special set sizes."""
    size = sets.sum(axis=1)
    return {
        "coverage": float(sets[np.arange(len(labels)), labels].mean()),
        "set_size": float(size.mean()),
        "worst_class_coverage": float(class_coverage(sets, labels).min()),
        "single_share": float((size == 1).mean()),
        "empty_share": float((size == 0).mean()),
    }


def coverage_distribution(calibration_size, test_size, alpha):
    """Distribution of the number of covered test images for exchangeable data.

    The coverage of one calibration set follows a Beta distribution. A finite test set adds
    binomial noise, which gives the Beta-binomial distribution returned here.
    """
    rank = threshold_rank(calibration_size, alpha)
    return betabinom(test_size, rank, calibration_size + 1 - rank)
