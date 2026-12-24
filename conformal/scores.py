"""Probabilities and conformity scores. A small score means that a label fits the image well.

LAC: Sadinle et al. (2019). APS: Romano et al. (2020). RAPS: Angelopoulos et al. (2021).
"""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax

SCORES = ("lac", "aps", "raps")


def probabilities(logits, temperature=1.0):
    """Softmax of the logits divided by a temperature."""
    return softmax(np.asarray(logits, dtype=np.float64) / temperature, axis=1)


def fit_temperature(logits, labels):
    """The temperature that gives the smallest negative log-likelihood."""
    logits = np.asarray(logits, dtype=np.float64)
    rows = np.arange(len(labels))

    def loss(log_temperature):
        return -log_softmax(logits / np.exp(log_temperature), axis=1)[rows, labels].mean()

    return float(np.exp(minimize_scalar(loss, bounds=(-3, 3), method="bounded").x))


def lac(probs):
    """One minus the probability of the label."""
    return 1 - probs


def raps(probs, u, penalty, k_reg):
    """Probability mass ranked above the label, plus a random share of its own mass.

    Labels ranked below position `k_reg` pay `penalty` for each further step.
    `u` holds one uniform number per image.
    """
    order = np.argsort(-probs, axis=1, kind="stable")
    ranked = np.take_along_axis(probs, order, axis=1)
    rank = np.arange(1, probs.shape[1] + 1)
    values = np.cumsum(ranked, axis=1) - ranked + u[:, None] * ranked
    values += penalty * np.maximum(0, rank - k_reg)
    scores = np.empty_like(values)
    np.put_along_axis(scores, order, values, axis=1)
    return scores


def aps(probs, u):
    """RAPS without a penalty."""
    return raps(probs, u, penalty=0.0, k_reg=0)


def score(name, probs, u, penalty=0.0, k_reg=0):
    """Scores of all labels, shape (images, classes)."""
    if name == "lac":
        return lac(probs)
    if name == "aps":
        return aps(probs, u)
    if name == "raps":
        return raps(probs, u, penalty, k_reg)
    raise ValueError(f"unknown score {name!r}")
