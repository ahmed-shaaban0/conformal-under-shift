import numpy as np
import pytest

from conformal import shifts


def images(number=20, channels=3, size=16):
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (number, channels, size, size), dtype=np.uint8)


@pytest.mark.parametrize("name", shifts.SHIFTS)
def test_shift_keeps_shape_is_repeatable_and_grows_with_severity(name):
    clean = images()
    clean_copy = clean.copy()
    changes = []
    for severity in range(1, 6):
        shifted = shifts.apply(clean, name, severity, seed=3)
        assert shifted.shape == clean.shape
        assert shifted.dtype == np.uint8
        assert np.array_equal(shifted, shifts.apply(clean, name, severity, seed=3))
        changes.append(np.abs(shifted.astype(float) - clean).mean())
    assert np.array_equal(clean, clean_copy)
    assert changes[0] > 0
    assert changes[-1] > changes[0]
    assert np.array_equal(shifts.apply(clean, name, 0), clean)


@pytest.mark.parametrize("name", ("noise", "rotation", "occlusion"))
def test_random_shifts_depend_on_the_seed(name):
    clean = images()
    assert not np.array_equal(
        shifts.apply(clean, name, 3, seed=0), shifts.apply(clean, name, 3, seed=1)
    )


def test_blur_and_contrast_keep_a_constant_image():
    flat = np.full((2, 1, 8, 8), 100, dtype=np.uint8)
    assert np.array_equal(shifts.apply(flat, "blur", 5), flat)
    assert np.array_equal(shifts.apply(flat, "contrast", 5), flat)


def test_darkness_scales_the_pixels():
    flat = np.full((1, 1, 4, 4), 200, dtype=np.uint8)
    assert np.all(shifts.apply(flat, "darkness", 3) == 100)


def test_occlusion_covers_a_square_of_the_stated_size():
    black = np.zeros((5, 1, 20, 20), dtype=np.uint8)
    covered = shifts.apply(black, "occlusion", 2) > 0
    assert np.all(covered.sum(axis=(1, 2, 3)) == 36)


def test_rotation_by_a_quarter_turn_moves_a_bar():
    x = np.zeros((1, 1, 9, 9), dtype=np.float32)
    x[0, 0, 4, :] = 1
    out = shifts.rotation(x, 90, np.random.default_rng(0))
    assert out[0, 0, :, 4] == pytest.approx(np.ones(9), abs=1e-5)
    assert out[0, 0, 4, 0] == pytest.approx(0, abs=1e-5)


def test_label_shift_draws_the_requested_shares():
    labels = np.repeat(np.arange(3), 100)
    chosen = shifts.label_shift_indices(labels, (0.5, 0.3, 0.2), 99, seed=1)
    assert len(np.unique(chosen)) == 99
    assert np.array_equal(np.bincount(labels[chosen]), [49, 30, 20])
