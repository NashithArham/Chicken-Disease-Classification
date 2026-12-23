"""Repeat the tutorial's model on the same four-class split.

Same design as tutorial/src/cnnClassifier/components/prepare_base_model.py: a
frozen VGG16 without its top, one dense layer, plain SGD with learning rate 0.01,
batches of 16 and pixels scaled to 0..1. It runs once with the tutorial's single
epoch and once for up to 15 epochs, so the comparison with ResNet-18 is fair.
Unlike the tutorial, it doesn't augment the photos, because VGG16 runs only once.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torchvision
from sklearn.metrics import f1_score

from data import CLASSES
from images import load_split


def load_keras_vgg16(path: Path) -> torch.nn.Module:
    """VGG16 with the ImageNet weights that Keras uses, as in the tutorial."""
    arrays: dict[str, np.ndarray] = {}

    def collect(name: str, item) -> None:
        if isinstance(item, h5py.Dataset) and "conv" in name:
            layer = next(part for part in name.split("/") if "_conv" in part)
            layer = "_".join(layer.split("_")[:2])
            arrays[f"{layer}/{'bias' if item.ndim == 1 else 'kernel'}"] = np.array(item)

    with h5py.File(path) as file:
        file.visititems(collect)
    body = torchvision.models.vgg16(weights=None).features.eval()
    convolutions = [m for m in body if isinstance(m, torch.nn.Conv2d)]
    names = sorted({key.split("/")[0] for key in arrays})
    assert len(names) == len(convolutions) == 13
    with torch.no_grad():
        for module, name in zip(convolutions, names):
            module.weight.copy_(torch.from_numpy(arrays[f"{name}/kernel"].transpose(3, 2, 0, 1).copy()))
            module.bias.copy_(torch.from_numpy(arrays[f"{name}/bias"].copy()))
    return body


@torch.inference_mode()
def features(body: torch.nn.Module, images: torch.Tensor) -> torch.Tensor:
    chunks = []
    for batch in images.split(32):
        batch = (batch.float() / 255).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            chunks.append(body(batch).flatten(1).half())
    return torch.cat(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=Path("data/images"))
    parser.add_argument("--splits", type=Path, default=Path("data/splits.csv"))
    parser.add_argument("--weights", type=Path, required=True, help="Keras VGG16 weights without top (.h5)")
    args = parser.parse_args()

    torch.manual_seed(42)
    photos = pd.read_csv(args.splits)
    body = load_keras_vgg16(args.weights).to(memory_format=torch.channels_last)
    data = {}
    for part in ("train", "val", "test"):
        images, labels, files = load_split(photos, args.images, part)
        data[part] = (features(body, images), labels, files)
        print(part, tuple(data[part][0].shape), flush=True)

    train_x, train_y, _ = data["train"]
    head = torch.nn.Linear(train_x.shape[1], len(CLASSES))
    optimizer = torch.optim.SGD(head.parameters(), lr=0.01)

    @torch.inference_mode()
    def probabilities(part: str) -> np.ndarray:
        return head(data[part][0].float()).softmax(1).numpy()

    def save(name: str) -> None:
        table = pd.DataFrame(probabilities("test"), columns=CLASSES)
        table.insert(0, "file", data["test"][2])
        table.to_csv(f"reports/predictions_{name}.csv", index=False, float_format="%.4f")

    Path("reports").mkdir(exist_ok=True)
    best = -1.0
    for epoch in range(1, 16):
        for index in torch.randperm(len(train_x)).split(16):
            loss = torch.nn.functional.cross_entropy(head(train_x[index].float()), train_y[index])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        val_f1 = f1_score(data["val"][1], probabilities("val").argmax(1), average="macro")
        print({"epoch": epoch, "val_macro_f1": round(val_f1, 4)}, flush=True)
        if epoch == 1:
            save("vgg16_1_epoch")
        if val_f1 > best:
            best = val_f1
            save("vgg16_best_epoch")


if __name__ == "__main__":
    main()
