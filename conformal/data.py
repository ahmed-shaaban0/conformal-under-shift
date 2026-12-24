"""Download and load Fashion-MNIST and CIFAR-10.

Images are returned as uint8 arrays of shape (number, channels, height, width).
"""

import argparse
import gzip
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

DATA_DIR = Path("data")
DATASETS = ("fashion", "cifar10")

FASHION_URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
CIFAR_URL = "https://s3.amazonaws.com/fast-ai-imageclas/cifar10.tgz"
CIFAR_CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck",
)  # fmt: skip

DEV_SIZE = 5000
DEV_SEED = 0


def download(url, path):
    """Fetch a file once. A partial download never takes the final name."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.parent / (path.name + ".part")
    urllib.request.urlretrieve(url, partial)
    partial.rename(path)
    return path


def read_idx(path):
    """Read a gzipped IDX file of unsigned bytes."""
    with gzip.open(path, "rb") as file:
        raw = file.read()
    if raw[:3] != b"\x00\x00\x08":
        raise ValueError(f"{path} is not an IDX file of unsigned bytes")
    ndim = raw[3]
    shape = np.frombuffer(raw, dtype=">u4", count=ndim, offset=4)
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim).reshape(shape).copy()


def load_fashion(root=DATA_DIR):
    """Return train images, train labels, test images, test labels."""
    arrays = []
    for part in ("train", "t10k"):
        images_name = f"{part}-images-idx3-ubyte.gz"
        labels_name = f"{part}-labels-idx1-ubyte.gz"
        images = read_idx(download(FASHION_URL + images_name, root / "fashion" / images_name))
        labels = read_idx(download(FASHION_URL + labels_name, root / "fashion" / labels_name))
        arrays += [images[:, None], labels.astype(np.int64)]
    return tuple(arrays)


def read_png_folders(folder):
    """Read class folders of PNG files in a fixed order."""
    images, labels = [], []
    for label, name in enumerate(CIFAR_CLASSES):
        for path in sorted((folder / name).glob("*.png")):
            with Image.open(path) as image:
                images.append(np.asarray(image.convert("RGB")).transpose(2, 0, 1))
            labels.append(label)
    return np.stack(images), np.array(labels, dtype=np.int64)


def load_cifar10(root=DATA_DIR):
    """Return train images, train labels, test images, test labels."""
    cache = root / "cifar10" / "arrays.npz"
    if not cache.exists():
        archive = download(CIFAR_URL, root / "cifar10" / "cifar10.tgz")
        with tarfile.open(archive) as tar:
            tar.extractall(root / "cifar10" / "png", filter="data")
        folder = root / "cifar10" / "png" / "cifar10"
        train_images, train_labels = read_png_folders(folder / "train")
        test_images, test_labels = read_png_folders(folder / "test")
        np.savez(
            cache,
            train_images=train_images,
            train_labels=train_labels,
            test_images=test_images,
            test_labels=test_labels,
        )
    with np.load(cache) as arrays:
        return tuple(
            arrays[key] for key in ("train_images", "train_labels", "test_images", "test_labels")
        )


def load(dataset, root=DATA_DIR):
    """Load one of the two data sets by name."""
    loaders = {"fashion": load_fashion, "cifar10": load_cifar10}
    return loaders[dataset](root)


def dev_split(number, dev_size=DEV_SIZE, seed=DEV_SEED):
    """Indices of the training part and of the development part of the training set.

    The development images are never used for training. Settings are chosen on them.
    """
    order = np.random.default_rng(seed).permutation(number)
    return np.sort(order[dev_size:]), np.sort(order[:dev_size])


def main():
    parser = argparse.ArgumentParser(description="Download the data sets.")
    parser.add_argument("datasets", nargs="*", default=DATASETS)
    for dataset in parser.parse_args().datasets:
        train_images, _, test_images, _ = load(dataset)
        print(dataset, train_images.shape, test_images.shape)


if __name__ == "__main__":
    main()
