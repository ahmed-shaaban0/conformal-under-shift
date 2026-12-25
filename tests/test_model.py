import torch

from conformal.model import ResNet, adapt_batchnorm, augment, predict, train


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


def test_adapted_batchnorm_takes_the_statistics_of_the_new_images():
    torch.manual_seed(0)
    model = ResNet(1, 4).eval()
    before = {name: value.clone() for name, value in model.state_dict().items()}
    images = torch.randint(0, 80, (40, 1, 8, 8), dtype=torch.uint8)
    adapted = adapt_batchnorm(model, images, 0.5, 0.25, batch_size=40)

    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name])
    for name, value in adapted.named_parameters():
        assert torch.equal(value, before[name])
    first_input = adapted.body[0]((images.float() / 255 - 0.5) / 0.25)
    assert torch.allclose(adapted.body[1].running_mean, first_input.mean(dim=(0, 2, 3)), atol=1e-5)
    assert torch.allclose(adapted.body[1].running_var, first_input.var(dim=(0, 2, 3)), atol=1e-5)
    assert not adapted.training
