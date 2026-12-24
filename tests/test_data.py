import gzip

import numpy as np

from conformal import data


def write_idx(path, array):
    header = bytes([0, 0, 8, array.ndim]) + np.array(array.shape, dtype=">u4").tobytes()
    with gzip.open(path, "wb") as file:
        file.write(header + array.tobytes())


def test_read_idx_returns_the_written_array(tmp_path):
    array = np.arange(24, dtype=np.uint8).reshape(2, 3, 4)
    write_idx(tmp_path / "array.gz", array)
    assert np.array_equal(data.read_idx(tmp_path / "array.gz"), array)


def test_read_png_folders_orders_by_class_and_name(tmp_path):
    for label, name in enumerate(data.CIFAR_CLASSES):
        (tmp_path / name).mkdir()
        pixels = np.full((4, 4, 3), label, dtype=np.uint8)
        data.Image.fromarray(pixels).save(tmp_path / name / "0.png")
    images, labels = data.read_png_folders(tmp_path)
    assert images.shape == (10, 3, 4, 4)
    assert np.array_equal(labels, np.arange(10))
    assert np.array_equal(images[:, 0, 0, 0], np.arange(10))


def test_dev_split_is_disjoint_complete_and_repeatable():
    train, dev = data.dev_split(1000, dev_size=100)
    assert len(dev) == 100
    assert np.array_equal(np.sort(np.concatenate([train, dev])), np.arange(1000))
    assert np.array_equal(dev, data.dev_split(1000, dev_size=100)[1])
