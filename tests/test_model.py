import torch

from conformal.model import ResNet, augment, predict, train


def test_output_shapes():
    model = ResNet(1, 8)
    images = torch.randint(0, 256, (6, 1, 28, 28), dtype=torch.uint8)
    logits, features = predict(model, images, 0.5, 0.3, batch_size=4)
    assert logits.shape == (6, 10)
    assert features.shape == (6, 32)


def test_augment_without_padding_only_flips():
    images = torch.arange(2 * 3 * 4 * 4, dtype=torch.uint8).reshape(2, 3, 4, 4)
    out = augment(images, 0, torch.Generator().manual_seed(0))
    for before, after in zip(images, out, strict=True):
        assert torch.equal(after, before) or torch.equal(after, before.flip(2))


def run_training(checkpoint=None, epochs=4):
    torch.manual_seed(0)
    images = torch.randint(0, 100, (64, 1, 8, 8), dtype=torch.uint8)
    labels = torch.arange(64) % 2
    images[labels == 1] += 150
    model = ResNet(1, 4)
    losses = []
    train(
        model, images, labels, epochs=epochs, seed=0, pad=1, batch_size=16, lr=0.05,
        checkpoint=checkpoint, log=losses.append,
    )  # fmt: skip
    return model, losses


def test_training_lowers_the_loss():
    _, log = run_training()
    losses = [float(line.split()[3]) for line in log]
    assert losses[-1] < losses[0]


def test_finished_checkpoint_restores_the_model(tmp_path):
    model, _ = run_training(tmp_path / "state.pt")
    restored, log = run_training(tmp_path / "state.pt")
    assert log == []
    for a, b in zip(model.state_dict().values(), restored.state_dict().values(), strict=True):
        assert torch.equal(a, b)
