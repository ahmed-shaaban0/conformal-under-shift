"""Train one network and save its weights and its outputs on the development and test images."""

import argparse
import json
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch

from conformal import data
from conformal.model import ResNet, predict, train

RESULTS = Path("results")

SETTINGS = {
    "fashion": {"in_channels": 1, "width": 16, "epochs": 15, "pad": 2},
    "cifar10": {"in_channels": 3, "width": 32, "epochs": 20, "pad": 4},
}
SEEDS = {"fashion": range(5), "cifar10": range(3)}


def build(dataset):
    """An untrained network of the size used for this data set."""
    settings = SETTINGS[dataset]
    return ResNet(settings["in_channels"], settings["width"])


def load_model(dataset, seed, results=RESULTS):
    """A trained network with the mean and standard deviation of its inputs."""
    saved = torch.load(results / "models" / f"{dataset}-seed{seed}.pt", weights_only=True)
    model = build(dataset)
    model.load_state_dict(saved["weights"])
    model.eval()
    return model, saved["mean"], saved["std"]


def run(dataset, seed):
    """Train, then write the weights, the outputs and a summary of the run."""
    name = f"{dataset}-seed{seed}"
    summary_path = RESULTS / "training" / f"{name}.json"
    if summary_path.exists():
        print(f"{name} is done already")
        return
    settings = SETTINGS[dataset]
    torch.manual_seed(seed)
    train_images, train_labels, test_images, test_labels = data.load(dataset)
    kept, dev = data.dev_split(len(train_images))
    images = torch.from_numpy(train_images)
    labels = torch.from_numpy(train_labels)

    model = build(dataset)
    checkpoint = data.DATA_DIR / "checkpoints" / f"{name}.pt"
    start = time.time()
    mean, std = train(
        model,
        images[kept],
        labels[kept],
        epochs=settings["epochs"],
        seed=seed,
        pad=settings["pad"],
        checkpoint=checkpoint,
        log=partial(print, name, flush=True),
    )
    minutes = (time.time() - start) / 60

    dev_logits, _ = predict(model, images[dev], mean, std)
    test_logits, _ = predict(model, torch.from_numpy(test_images), mean, std)
    for folder in ("models", "outputs", "training"):
        (RESULTS / folder).mkdir(parents=True, exist_ok=True)
    torch.save(
        {"weights": model.state_dict(), "mean": mean, "std": std},
        RESULTS / "models" / f"{name}.pt",
    )
    np.savez_compressed(
        RESULTS / "outputs" / f"{name}.npz",
        dev_logits=dev_logits,
        dev_labels=train_labels[dev],
        test_logits=test_logits,
        test_labels=test_labels,
    )
    summary = {
        "dataset": dataset,
        "seed": seed,
        **settings,
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_images": len(kept),
        "dev_images": len(dev),
        "dev_accuracy": float((dev_logits.argmax(1) == train_labels[dev]).mean()),
        "test_accuracy": float((test_logits.argmax(1) == test_labels).mean()),
        "minutes": round(minutes, 1),
        "torch": torch.__version__.split("+")[0],
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    checkpoint.unlink(missing_ok=True)
    print(name, "test accuracy", summary["test_accuracy"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=data.DATASETS)
    parser.add_argument("--seeds", type=int, nargs="+", help="default: all seeds of the plan")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    for seed in args.seeds or SEEDS[args.dataset]:
        run(args.dataset, seed)


if __name__ == "__main__":
    main()
