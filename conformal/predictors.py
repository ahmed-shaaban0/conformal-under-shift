"""Guesses of the coverage from unlabelled images, and what they read.

The reference is a set of clean images with labels. The new images come without labels. All
sets are those of LAC with a threshold from the reference images.

Average thresholded confidence (Garg et al., 2022) and difference of confidences (Guillory et al.,
2021) were made to guess accuracy. Here they guess coverage. The distance between feature
statistics follows Deng and Zheng (2021).
"""

import numpy as np

from conformal import calibration

INPUTS = (
    "set_mass",
    "confident",
    "atc",
    "doc",
    "distance",
    "size_change",
    "empty_change",
)


class Reference:
    """What is kept of the clean labelled images: threshold, coverage and statistics."""

    def __init__(self, probs, features, labels, alpha=0.1):
        true = probs[np.arange(len(labels)), labels]
        self.limit = calibration.threshold(1 - true, alpha)
        self.coverage = self.covered(probs, labels)
        sets = self.sets(probs)
        self.set_size = sets.sum(axis=1).mean()
        self.empty = (~sets.any(axis=1)).mean()
        top = probs.max(axis=1)
        self.confidence = top.mean()
        # the confidence that as many images reach as are covered
        self.cut = np.quantile(top, 1 - self.coverage)
        self.shift = features.mean(axis=0, dtype=np.float64)
        spread = features.std(axis=0, dtype=np.float64)
        self.scale = np.maximum(spread, 1e-3 * spread.max())
        self.mean, self.cov = self.statistics(features)

    def sets(self, probs):
        return calibration.prediction_sets(1 - probs, self.limit)

    def covered(self, probs, labels):
        """Coverage of the sets. This needs labels."""
        return float(self.sets(probs)[np.arange(len(labels)), labels].mean())

    def statistics(self, features):
        """Mean and covariance of the features, in units of the reference spread."""
        x = (features.astype(np.float64) - self.shift) / self.scale
        return x.mean(axis=0), np.cov(x, rowvar=False)

    def read(self, probs, features):
        """The inputs of the predictors for a set of unlabelled images."""
        sets = self.sets(probs)
        top = probs.max(axis=1)
        mean, cov = self.statistics(features)
        return {
            "set_mass": float((probs * sets).sum(axis=1).mean()),
            "confident": float(sets.any(axis=1).mean()),
            "atc": float((top >= self.cut).mean()),
            "doc": float(self.coverage - (self.confidence - top.mean())),
            "distance": frechet(self.mean, self.cov, mean, cov) / len(mean),
            "size_change": float(sets.sum(axis=1).mean() - self.set_size),
            "empty_change": float((~sets.any(axis=1)).mean() - self.empty),
        }


def root(matrix):
    """Square root of a symmetric matrix without negative eigenvalues."""
    values, vectors = np.linalg.eigh(matrix)
    return (vectors * np.sqrt(np.clip(values, 0, None))) @ vectors.T


def frechet(mean, cov, other_mean, other_cov):
    """Squared Fréchet distance between two Gaussians."""
    half = root(cov)
    inner = np.linalg.eigvalsh(half @ other_cov @ half)
    cross = np.sqrt(np.clip(inner, 0, None)).sum()
    apart = np.sum((mean - other_mean) ** 2)
    return float(max(apart + np.trace(cov) + np.trace(other_cov) - 2 * cross, 0.0))
