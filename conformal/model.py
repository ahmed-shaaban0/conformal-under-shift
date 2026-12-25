"""A small residual network with batch normalisation, and the settings used to train it."""

import copy

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    """Two 3x3 convolutions with a shortcut."""

    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.norm1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.norm2 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        y = F.relu(self.norm1(self.conv1(x)))
        return F.relu(self.norm2(self.conv2(y)) + self.shortcut(x))


class ResNet(nn.Module):
    """Three stages of residual blocks, average pooling and a linear layer."""

    def __init__(self, in_channels, width, blocks=1, classes=10):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, width, 3, 1, 1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(),
        ]
        channels = width
        for stage in range(3):
            for block in range(blocks):
                out_channels = width * 2**stage
                stride = 2 if stage > 0 and block == 0 else 1
                layers.append(Block(channels, out_channels, stride))
                channels = out_channels
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(channels, classes)

    def features(self, x):
        """The vector that enters the last layer."""
        return self.body(x).mean(dim=(2, 3))

    def forward(self, x):
        return self.head(self.features(x))


def augment(images, pad, generator):
    """Random shift by up to `pad` pixels and random horizontal flip."""
    number, _, height, width = images.shape
    padded = F.pad(images, (pad,) * 4, mode="reflect")
    top = torch.randint(0, 2 * pad + 1, (number,), generator=generator)
    left = torch.randint(0, 2 * pad + 1, (number,), generator=generator)
    rows = top[:, None] + torch.arange(height)
    columns = left[:, None] + torch.arange(width)
    flip = torch.rand(number, generator=generator) < 0.5
    columns[flip] = columns[flip].flip(1)
    index = torch.arange(number)[:, None, None]
    return padded[index, :, rows[:, :, None], columns[:, None, :]].permute(0, 3, 1, 2)


def to_input(images, mean, std):
    """Turn uint8 images into normalised floats."""
    return (images.float() / 255 - mean) / std


def train(
    model, images, labels, *, epochs, seed, pad, batch_size=128, lr=0.2, checkpoint=None, log=print
):
    """Train with SGD and a one-cycle learning rate.

    `images` is a uint8 tensor. With a `checkpoint` path the state is saved after every epoch
    and a stopped run continues from it. Returns the mean and standard deviation used for
    normalisation.
    """
    generator = torch.Generator().manual_seed(seed)
    mean = float(images.float().mean() / 255)
    std = float(images.float().std() / 255)
    optimiser = torch.optim.SGD(
        model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4, nesterov=True
    )
    steps = len(images) // batch_size
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, lr, total_steps=epochs * steps)
    parts = {"model": model, "optimiser": optimiser, "schedule": schedule}
    first = 0
    if checkpoint is not None and checkpoint.exists():
        state = torch.load(checkpoint, weights_only=True)
        for name, part in parts.items():
            part.load_state_dict(state[name])
        generator.set_state(state["generator"])
        first = state["epoch"]
    model.train()
    for epoch in range(first, epochs):
        order = torch.randperm(len(images), generator=generator)
        total, correct = 0.0, 0
        for step in range(steps):
            batch = order[step * batch_size : (step + 1) * batch_size]
            inputs = to_input(augment(images[batch], pad, generator), mean, std)
            logits = model(inputs)
            loss = F.cross_entropy(logits, labels[batch])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
            total += loss.item()
            correct += int((logits.argmax(1) == labels[batch]).sum())
        accuracy = correct / (steps * batch_size)
        log(f"epoch {epoch + 1}/{epochs} loss {total / steps:.4f} accuracy {accuracy:.4f}")
        if checkpoint is not None:
            state = {name: part.state_dict() for name, part in parts.items()}
            state |= {"generator": generator.get_state(), "epoch": epoch + 1}
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(state, checkpoint.with_suffix(".part"))
            checkpoint.with_suffix(".part").rename(checkpoint)
    return mean, std


@torch.no_grad()
def predict(model, images, mean, std, batch_size=1000):
    """Logits and features for uint8 images, with the model in evaluation mode."""
    model.eval()
    logits, features = [], []
    for batch in images.split(batch_size):
        hidden = model.features(to_input(batch, mean, std))
        features.append(hidden)
        logits.append(model.head(hidden))
    return torch.cat(logits).numpy(), torch.cat(features).numpy()


@torch.no_grad()
def adapt_batchnorm(model, images, mean, std, batch_size=500):
    """A copy of the model whose batch normalisation uses the statistics of these images.

    The weights stay as they are and no labels are used (Schneider et al., 2020). The
    statistics of training are replaced, not mixed, so many images are needed.
    """
    adapted = copy.deepcopy(model)
    for layer in adapted.modules():
        if isinstance(layer, nn.BatchNorm2d):
            layer.reset_running_stats()
            layer.momentum = None  # plain average over the batches
    adapted.train()
    for batch in images.split(batch_size):
        adapted(to_input(batch, mean, std))
    return adapted.eval()
