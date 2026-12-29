"""Download and load Fashion-MNIST, CIFAR-10 and the newly collected CIFAR-10.1 and 10.2.

Images are returned as uint8 arrays of shape (number, channels, height, width).
"""

import argparse
import gzip
import hashlib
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

# file name: address and SHA-256 checksum
NEW_SET_FILES = {
    "cifar10.1_v6_data.npy": (
        "https://raw.githubusercontent.com/modestyachts/CIFAR-10.1/master/datasets/",
        "2997188e5816f5bd545dc77771b6227828c28146049fcecf3fa10775474cacc6",
    ),
    "cifar10.1_v6_labels.npy": (
        "https://raw.githubusercontent.com/modestyachts/CIFAR-10.1/master/datasets/",
        "ae40beda001693674edc94d925ee8268cfe68905f8f9aff800c8dcdfcd6c9448",
    ),
    "cifar102_test.npz": (
        "https://raw.githubusercontent.com/modestyachts/cifar-10.2/master/",
        "e4fd6462bd5141ed293acd52ea570952f65d1bfd4ec9b068f87742f75a7a632e",
    ),
}
NEW_SETS = ("cifar10.1", "cifar10.2")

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


def verify(path, sha256):
    """Raise an error if the file does not have this checksum."""
    found = hashlib.sha256(path.read_bytes()).hexdigest()
    if found != sha256:
        raise ValueError(f"{path} has the checksum {found} instead of {sha256}")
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


def load_new_set(name, root=DATA_DIR):
    """Images and labels of CIFAR-10.1 (version 6) or of the test part of CIFAR-10.2."""

    def fetch(file):
        address, sha256 = NEW_SET_FILES[file]
        return verify(download(address + file, root / name / file), sha256)

    if name == "cifar10.1":
        images = np.load(fetch("cifar10.1_v6_data.npy"))
        labels = np.load(fetch("cifar10.1_v6_labels.npy"))
    elif name == "cifar10.2":
        with np.load(fetch("cifar102_test.npz")) as arrays:
            images, labels = arrays["images"], arrays["labels"]
            if tuple(arrays["label_names"]) != CIFAR_CLASSES:
                raise ValueError("the classes of CIFAR-10.2 are in another order")
    else:
        raise ValueError(f"unknown image set {name!r}")
    return images.transpose(0, 3, 1, 2).copy(), labels.astype(np.int64)


def load(dataset, root=DATA_DIR):
    """Load Fashion-MNIST or CIFAR-10 by name."""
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
    for name in NEW_SETS:
        print(name, load_new_set(name)[0].shape)


if __name__ == "__main__":
    main()
