"""The port of the transformer weights, checked against a plain NumPy version of the network."""

import numpy as np
import pytest
import torch

from conformal import data, vit

WIDTH, HEADS, HIDDEN, LAYERS, GRID, PATCH = 12, 3, 20, 2, 3, 4


def fake_weights(seed=0):
    """Random arrays with the names and shapes of the published files."""
    rng = np.random.default_rng(seed)
    part = WIDTH // HEADS
    shapes = {
        "cls": (1, 1, WIDTH),
        "embedding/kernel": (PATCH, PATCH, 3, WIDTH),
        "embedding/bias": (WIDTH,),
        "Transformer/posembed_input/pos_embedding": (1, GRID**2 + 1, WIDTH),
        "Transformer/encoder_norm/scale": (WIDTH,),
        "Transformer/encoder_norm/bias": (WIDTH,),
    }
    for i in range(LAYERS):
        block = f"Transformer/encoderblock_{i}/"
        for norm in ("LayerNorm_0", "LayerNorm_2"):
            shapes |= {f"{block}{norm}/scale": (WIDTH,), f"{block}{norm}/bias": (WIDTH,)}
        attention = block + "MultiHeadDotProductAttention_1/"
        for name in ("query", "key", "value"):
            shapes[f"{attention}{name}/kernel"] = (WIDTH, HEADS, part)
            shapes[f"{attention}{name}/bias"] = (HEADS, part)
        shapes[f"{attention}out/kernel"] = (HEADS, part, WIDTH)
        shapes[f"{attention}out/bias"] = (WIDTH,)
        shapes[f"{block}MlpBlock_3/Dense_0/kernel"] = (WIDTH, HIDDEN)
        shapes[f"{block}MlpBlock_3/Dense_0/bias"] = (HIDDEN,)
        shapes[f"{block}MlpBlock_3/Dense_1/kernel"] = (HIDDEN, WIDTH)
        shapes[f"{block}MlpBlock_3/Dense_1/bias"] = (WIDTH,)
    return {name: rng.normal(0, 0.5, shape) for name, shape in shapes.items()}


def reference(w, image):
    """The class token of one image (height, width, 3), written with the published layout."""

    def norm(x, name):
        x = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-6)
        return x * w[name + "/scale"] + w[name + "/bias"]

    def gelu(x):
        return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))

    tokens = [w["cls"][0, 0]]
    for row in range(GRID):
        for column in range(GRID):
            top, left = PATCH * row, PATCH * column
            patch = image[top : top + PATCH, left : left + PATCH]
            tokens.append(np.einsum("hwc,hwcd->d", patch, w["embedding/kernel"]))
            tokens[-1] = tokens[-1] + w["embedding/bias"]
    x = np.stack(tokens) + w["Transformer/posembed_input/pos_embedding"][0]
    for i in range(LAYERS):
        block = f"Transformer/encoderblock_{i}/"
        attention = block + "MultiHeadDotProductAttention_1/"
        y = norm(x, block + "LayerNorm_0")
        q, k, v = (
            np.einsum("td,dhp->htp", y, w[f"{attention}{name}/kernel"])
            + w[f"{attention}{name}/bias"][:, None]
            for name in ("query", "key", "value")
        )
        share = np.exp(np.einsum("hap,hbp->hab", q, k) / np.sqrt(WIDTH // HEADS))
        share /= share.sum(-1, keepdims=True)
        y = np.einsum("hab,hbp->ahp", share, v)
        x = x + np.einsum("ahp,hpd->ad", y, w[f"{attention}out/kernel"])
        x = x + w[f"{attention}out/bias"]
        y = norm(x, block + "LayerNorm_2")
        y = gelu(y @ w[f"{block}MlpBlock_3/Dense_0/kernel"] + w[f"{block}MlpBlock_3/Dense_0/bias"])
        x = x + y @ w[f"{block}MlpBlock_3/Dense_1/kernel"] + w[f"{block}MlpBlock_3/Dense_1/bias"]
    return norm(x, "Transformer/encoder_norm")[0]


def test_converted_weights_give_the_output_of_the_published_layout():
    w = fake_weights()
    model = vit.VisionTransformer(WIDTH, HEADS, HIDDEN, LAYERS, GRID, PATCH)
    model.load_state_dict(vit.convert(w))
    images = np.random.default_rng(1).normal(size=(2, GRID * PATCH, GRID * PATCH, 3))
    with torch.no_grad():
        out = model(torch.from_numpy(images).float().permute(0, 3, 1, 2)).numpy()
    for image, found in zip(images, out, strict=True):
        assert found == pytest.approx(reference(w, image), abs=1e-4)


def test_position_embedding_keeps_the_token_and_the_corners():
    old = torch.randn(1, 14**2 + 1, 5)
    new = vit.resize_position(old, 6)
    assert new.shape == (1, 37, 5)
    assert torch.equal(new[:, 0], old[:, 0])
    for a, b in ((1, 1), (6, 14), (31, 183), (36, 196)):
        assert torch.allclose(new[:, a], old[:, b])
    assert vit.resize_position(old, 14) is old


def test_input_range_and_size():
    images = torch.tensor([0, 255], dtype=torch.uint8).view(2, 1, 1, 1).expand(2, 3, 32, 32)
    x = vit.to_input(images, 96)
    assert x.shape == (2, 3, 96, 96)
    assert x[0].unique().tolist() == [-1] and x[1].unique().tolist() == [1]


@pytest.mark.skipif(not (data.DATA_DIR / "vit" / vit.NAME).exists(), reason="weights not here")
def test_published_weights_load_at_two_sizes():
    images = np.random.default_rng(0).integers(0, 256, (2, 3, 32, 32), dtype=np.uint8)
    for size in (96, 224):
        out = vit.features(vit.load(size), images, size)
        assert out.shape == (2, 192) and np.isfinite(out).all()
