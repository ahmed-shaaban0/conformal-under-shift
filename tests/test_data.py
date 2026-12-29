import gzip
import hashlib

import numpy as np
import pytest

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


def test_verify_accepts_only_the_right_file(tmp_path):
    path = tmp_path / "file"
    path.write_bytes(b"abc")
    right = hashlib.sha256(b"abc").hexdigest()
    assert data.verify(path, right) == path
    with pytest.raises(ValueError, match="checksum"):
        data.verify(path, "0" * 64)


def test_new_sets_are_read_in_the_layout_of_cifar10(tmp_path, monkeypatch):
    images = np.random.default_rng(0).integers(0, 256, (20, 32, 32, 3), dtype=np.uint8)
    labels = np.arange(20) % 10
    for folder in data.NEW_SETS:
        (tmp_path / folder).mkdir()
    np.save(tmp_path / "cifar10.1" / "cifar10.1_v6_data.npy", images)
    np.save(tmp_path / "cifar10.1" / "cifar10.1_v6_labels.npy", labels.astype(np.int32))
    names = np.array(data.CIFAR_CLASSES)
    np.savez(
        tmp_path / "cifar10.2" / "cifar102_test.npz",
        images=images,
        labels=labels,
        label_names=names,
    )
    with pytest.raises(ValueError, match="checksum"):
        data.load_new_set("cifar10.1", tmp_path)
    monkeypatch.setattr(data, "verify", lambda path, sha256: path)
    for name in data.NEW_SETS:
        found, found_labels = data.load_new_set(name, tmp_path)
        assert found.shape == (20, 3, 32, 32)
        assert np.array_equal(found[3, 2], images[3, :, :, 2])
        assert np.array_equal(found_labels, labels) and found_labels.dtype == np.int64
