"""A small vision transformer trained on ImageNet-21k, used as a fixed feature extractor.

The weights (Ti/16, Steiner et al., 2022) were published for JAX. `convert` brings them into the
layout of PyTorch. The images are enlarged from 32 pixels to `size` pixels, less than the 224
pixels of the original training, and the position embedding is resized to match.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from conformal import data

NAME = "Ti_16-i21k-300ep-lr_0.001-aug_none-wd_0.03-do_0.0-sd_0.0.npz"
URL = "https://storage.googleapis.com/vit_models/augreg/" + NAME
SHA256 = "fb2d916f8ea4ada5ab098c7bcd7695dbfbde0fa8a8df0df7fe9b76e17c4d23ce"
PATCH = 16


class Layer(nn.Module):
    """Self-attention and a two-layer network, each with a shortcut."""

    def __init__(self, width, heads, hidden):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width, eps=1e-6)
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.out = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width, eps=1e-6)
        self.dense1 = nn.Linear(width, hidden)
        self.dense2 = nn.Linear(hidden, width)

    def attend(self, x):
        number, length, width = x.shape
        shape = (number, length, self.heads, width // self.heads)
        q, k, v = (f(x).view(shape).transpose(1, 2) for f in (self.query, self.key, self.value))
        y = F.scaled_dot_product_attention(q, k, v)
        return self.out(y.transpose(1, 2).reshape(number, length, width))

    def forward(self, x):
        x = x + self.attend(self.norm1(x))
        return x + self.dense2(F.gelu(self.dense1(self.norm2(x)), approximate="tanh"))


class VisionTransformer(nn.Module):
    """Returns the class token after the last normalisation."""

    def __init__(self, width=192, heads=3, hidden=768, layers=12, grid=14, patch=PATCH):
        super().__init__()
        self.embedding = nn.Conv2d(3, width, patch, patch)
        self.token = nn.Parameter(torch.zeros(1, 1, width))
        self.position = nn.Parameter(torch.zeros(1, grid**2 + 1, width))
        self.layers = nn.Sequential(*(Layer(width, heads, hidden) for _ in range(layers)))
        self.norm = nn.LayerNorm(width, eps=1e-6)

    def forward(self, x):
        x = self.embedding(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.token.expand(len(x), -1, -1), x], dim=1) + self.position
        return self.norm(self.layers(x))[:, 0]


def convert(arrays):
    """The published arrays as a state dictionary. The ImageNet-21k head is left out."""

    def tensor(name):
        return torch.from_numpy(np.asarray(arrays[name], dtype=np.float32))

    state = {
        "embedding.weight": tensor("embedding/kernel").permute(3, 2, 0, 1),
        "embedding.bias": tensor("embedding/bias"),
        "token": tensor("cls"),
        "position": tensor("Transformer/posembed_input/pos_embedding"),
        "norm.weight": tensor("Transformer/encoder_norm/scale"),
        "norm.bias": tensor("Transformer/encoder_norm/bias"),
    }
    width = state["token"].shape[-1]
    layers = sum(name.endswith("LayerNorm_0/scale") for name in arrays)
    for i in range(layers):
        source, target = f"Transformer/encoderblock_{i}/", f"layers.{i}."
        for old, new in (("LayerNorm_0", "norm1"), ("LayerNorm_2", "norm2")):
            state[f"{target}{new}.weight"] = tensor(f"{source}{old}/scale")
            state[f"{target}{new}.bias"] = tensor(f"{source}{old}/bias")
        attention = source + "MultiHeadDotProductAttention_1/"
        for name in ("query", "key", "value", "out"):
            # (width, heads, part) for the first three and (heads, part, width) for the last
            kernel = tensor(f"{attention}{name}/kernel").reshape(width, width)
            state[f"{target}{name}.weight"] = kernel.T
            state[f"{target}{name}.bias"] = tensor(f"{attention}{name}/bias").reshape(width)
        for old, new in (("Dense_0", "dense1"), ("Dense_1", "dense2")):
            state[f"{target}{new}.weight"] = tensor(f"{source}MlpBlock_3/{old}/kernel").T
            state[f"{target}{new}.bias"] = tensor(f"{source}MlpBlock_3/{old}/bias")
    return state


def resize_position(position, grid):
    """Bilinear interpolation of the position embedding to another number of patches."""
    old = round((position.shape[1] - 1) ** 0.5)
    if old == grid:
        return position
    square = position[:, 1:].reshape(1, old, old, -1).permute(0, 3, 1, 2)
    square = F.interpolate(square, size=(grid, grid), mode="bilinear", align_corners=True)
    return torch.cat([position[:, :1], square.flatten(2).transpose(1, 2)], dim=1)


def load(size, root=data.DATA_DIR):
    """The pretrained network for images of `size` pixels, a multiple of 16."""
    path = data.verify(data.download(URL, root / "vit" / NAME), SHA256)
    with np.load(path) as arrays:
        state = convert(arrays)
    state["position"] = resize_position(state["position"], size // PATCH)
    model = VisionTransformer(grid=size // PATCH)
    model.load_state_dict(state)
    return model.eval()


def to_input(images, size):
    """Enlarge uint8 images and bring the pixels to the range from -1 to 1."""
    x = images.float() / 127.5 - 1
    return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)


@torch.no_grad()
def features(model, images, size, batch_size=64):
    """Features of a uint8 array of images, shape (images, 192)."""
    batches = torch.from_numpy(images).split(batch_size)
    return torch.cat([model(to_input(batch, size)) for batch in batches]).numpy()
