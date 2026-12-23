"""Fine-tune an ImageNet ResNet-18 on the four diagnoses."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
from sklearn.metrics import f1_score

from data import CLASSES
from images import augment, load_split, normalise

WEIGHTS_URL = (
    "https://github.com/huggingface/pytorch-image-models/releases/download/"
    "v0.1-rsb-weights/resnet18_a1_0-d63eafa0.pth"
)


def build_model(pretrained: bool = True) -> torch.nn.Module:
    model = torchvision.models.resnet18(weights=None)
    if pretrained:
        model.load_state_dict(torch.hub.load_state_dict_from_url(WEIGHTS_URL, map_location="cpu"))
    model.fc = torch.nn.Linear(model.fc.in_features, len(CLASSES))
    return model


@torch.inference_mode()
def predict(model: torch.nn.Module, images: torch.Tensor, device: str, batch_size: int = 64) -> np.ndarray:
    """Class probabilities for uint8 images."""
    model.eval()
    chunks = []
    for batch in images.split(batch_size):
        batch = normalise(batch).to(device, memory_format=torch.channels_last)
        with torch.autocast(device, dtype=torch.bfloat16):
            chunks.append(model(batch).float().softmax(1).cpu())
    return torch.cat(chunks).numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=Path("data/images"))
    parser.add_argument("--splits", type=Path, default=Path("data/splits.csv"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    photos = pd.read_csv(args.splits)
    train_x, train_y, _ = load_split(photos, args.images, "train")
    val_x, val_y, _ = load_split(photos, args.images, "val")

    model = build_model().to(device, memory_format=torch.channels_last)
    # Rare classes count more, so the model can't ignore Newcastle disease.
    counts = torch.bincount(train_y, minlength=len(CLASSES)).float()
    loss_function = torch.nn.CrossEntropyLoss(
        weight=(counts.sum() / counts).sqrt().to(device), label_smoothing=0.05
    )
    # The new last layer learns ten times faster than the pretrained layers.
    head = list(model.fc.parameters())
    body = [p for name, p in model.named_parameters() if not name.startswith("fc.")]
    steps = args.epochs * (len(train_x) // args.batch_size)
    optimizer = torch.optim.AdamW(
        [{"params": body, "lr": args.lr}, {"params": head, "lr": args.lr * 10}], weight_decay=0.05
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[args.lr, args.lr * 10], total_steps=steps, pct_start=0.2
    )

    history, best = [], -1.0
    Path("models").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, running = time.time(), 0.0
        order = torch.randperm(len(train_x))[: steps // args.epochs * args.batch_size]
        for index in order.split(args.batch_size):
            batch = normalise(augment(train_x[index])).to(device, memory_format=torch.channels_last)
            with torch.autocast(device, dtype=torch.bfloat16):
                output = model(batch)
            loss = loss_function(output.float(), train_y[index].to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            running += loss.item() * len(index)

        predicted = predict(model, val_x, device).argmax(1)
        row = {
            "epoch": epoch,
            "train_loss": round(running / len(order), 4),
            "val_accuracy": round(float((predicted == val_y.numpy()).mean()), 4),
            "val_macro_f1": round(float(f1_score(val_y, predicted, average="macro")), 4),
            "seconds": round(time.time() - start),
        }
        history.append(row)
        print(row, flush=True)
        # Keep the epoch with the best validation score. The test set stays untouched.
        if row["val_macro_f1"] > best:
            best = row["val_macro_f1"]
            half = {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}
            torch.save(half, "models/resnet18_chicken.pt")
        Path("reports/training_history.json").write_text(json.dumps(history, indent=2) + "\n")


if __name__ == "__main__":
    main()
