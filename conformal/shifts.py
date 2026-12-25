"""Image shifts in five strengths, and label shift.

Images are uint8 arrays of shape (number, channels, height, width). The strengths were fixed
before any conformal result was computed on shifted images.
"""

import numpy as np
from scipy.ndimage import map_coordinates

STRENGTHS = {
    "noise": (0.04, 0.08, 0.12, 0.18, 0.26),  # standard deviation, pixels in [0, 1]
    "blur": (0.4, 0.6, 0.8, 1.1, 1.5),  # standard deviation of the Gaussian, in pixels
    "contrast": (0.75, 0.6, 0.45, 0.3, 0.2),  # factor on the distance from the image mean
    "darkness": (0.8, 0.65, 0.5, 0.35, 0.2),  # factor on the brightness
    "rotation": (10, 20, 30, 45, 60),  # degrees, to the left or to the right
    "occlusion": (0.2, 0.3, 0.4, 0.5, 0.6),  # side of a grey square, share of the image width
}
SHIFTS = tuple(STRENGTHS)


def noise(x, deviation, rng):
    """Add Gaussian noise to every pixel and channel."""
    return x + deviation * rng.standard_normal(x.shape, dtype=np.float32)


def blur(x, deviation, rng):
    """Gaussian blur, applied to the rows and then to the columns."""
    radius = int(np.ceil(3 * deviation))
    weights = np.exp(-0.5 * (np.arange(-radius, radius + 1) / deviation) ** 2)
    weights = (weights / weights.sum()).astype(np.float32)
    for axis in (2, 3):
        pad = [(0, 0)] * 4
        pad[axis] = (radius, radius)
        windows = np.lib.stride_tricks.sliding_window_view(
            np.pad(x, pad, mode="reflect"), len(weights), axis=axis
        )
        x = windows @ weights
    return x


def contrast(x, factor, rng):
    """Move every pixel towards the mean of its image."""
    mean = x.mean(axis=(1, 2, 3), keepdims=True)
    return mean + factor * (x - mean)


def darkness(x, factor, rng):
    """Scale the brightness down."""
    return factor * x


def rotation(x, degrees, rng):
    """Rotate each image about its centre, in a random direction, with black corners."""
    number, channels, height, width = x.shape
    angles = np.deg2rad(degrees) * rng.choice((-1.0, 1.0), number)
    rows, columns = np.mgrid[0:height, 0:width]
    rows, columns = rows - (height - 1) / 2, columns - (width - 1) / 2
    out = np.empty_like(x)
    for i, angle in enumerate(angles):
        cos, sin = np.cos(angle), np.sin(angle)
        where = [
            cos * rows - sin * columns + (height - 1) / 2,
            sin * rows + cos * columns + (width - 1) / 2,
        ]
        for channel in range(channels):
            out[i, channel] = map_coordinates(x[i, channel], where, order=1)
    return out


def occlusion(x, share, rng):
    """Cover a square at a random position with grey."""
    number, _, height, width = x.shape
    side = round(share * width)
    top = rng.integers(0, height - side + 1, number)
    left = rng.integers(0, width - side + 1, number)
    out = x.copy()
    for i in range(number):
        out[i, :, top[i] : top[i] + side, left[i] : left[i] + side] = 0.5
    return out


FUNCTIONS = {
    "noise": noise,
    "blur": blur,
    "contrast": contrast,
    "darkness": darkness,
    "rotation": rotation,
    "occlusion": occlusion,
}


def apply(images, name, severity, seed=0):
    """Shifted copy of the images. Severity 0 leaves them unchanged.

    The same arguments give the same result. Use another `seed` for another set of images,
    so that the two sets do not share their noise, angles or positions.
    """
    if severity == 0:
        return images.copy()
    if severity not in range(1, 6):
        raise ValueError("severity must be between 0 and 5")
    rng = np.random.default_rng([seed, SHIFTS.index(name), severity])
    x = images.astype(np.float32) / 255
    x = FUNCTIONS[name](x, STRENGTHS[name][severity - 1], rng)
    return np.rint(np.clip(x, 0, 1) * 255).astype(np.uint8)


def label_shift_indices(labels, proportions, number, seed):
    """Draw `number` images without replacement so that the classes have the given shares."""
    proportions = np.asarray(proportions, dtype=float)
    exact = number * proportions / proportions.sum()
    counts = np.floor(exact).astype(int)
    counts[np.argsort(counts - exact, kind="stable")[: number - counts.sum()]] += 1
    rng = np.random.default_rng(seed)
    chosen = [
        rng.choice(np.flatnonzero(labels == k), count, replace=False)
        for k, count in enumerate(counts)
    ]
    return rng.permutation(np.concatenate(chosen))
