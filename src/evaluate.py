"""Score the models on the untouched test photos and draw the figures."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from data import CLASSES
from images import load_split
from train import build_model, predict

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, GREY = "#257de0", "#b9b9b9"
MODELS = {
    "vgg16_1_epoch": "Tutorial model, 1 epoch",
    "vgg16_best_epoch": "Tutorial model, trained longer",
    "resnet18": "ResNet-18, fine-tuned",
}


def confidence_interval(truth: np.ndarray, predicted: np.ndarray, metric, rounds: int = 2000) -> list[float]:
    """95% interval from resampling the test photos."""
    rng = np.random.default_rng(42)
    samples = rng.integers(0, len(truth), (rounds, len(truth)))
    values = [metric(truth[s], predicted[s]) for s in samples]
    return [round(float(v), 4) for v in np.percentile(values, [2.5, 97.5])]


def macro_f1(truth, predicted) -> float:
    return f1_score(truth, predicted, average="macro", labels=range(len(CLASSES)))


def score(table: pd.DataFrame) -> dict:
    truth = table["truth"].to_numpy()
    predicted = table[CLASSES].to_numpy().argmax(1)
    report = classification_report(truth, predicted, target_names=CLASSES, output_dict=True, zero_division=0)
    by_source = {
        source: {"photos": len(part), "accuracy": round(accuracy_score(part["truth"], part[CLASSES].to_numpy().argmax(1)), 4)}
        for source, part in table.groupby("source")
    }
    return {
        "accuracy": round(accuracy_score(truth, predicted), 4),
        "accuracy_95ci": confidence_interval(truth, predicted, accuracy_score),
        "macro_f1": round(macro_f1(truth, predicted), 4),
        "macro_f1_95ci": confidence_interval(truth, predicted, macro_f1),
        "per_class": {c: {k: round(v, 4) for k, v in report[c].items()} for c in CLASSES},
        "by_label_source": by_source,
        "confusion_matrix": confusion_matrix(truth, predicted).tolist(),
    }


def plot_confusion(matrix: np.ndarray, path: Path) -> None:
    share = matrix / matrix.sum(axis=1, keepdims=True)
    blues = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
    figure, axis = plt.subplots(figsize=(6.4, 5.2), dpi=160)
    axis.imshow(share, cmap=blues, vmin=0, vmax=1)
    for row in range(len(CLASSES)):
        for column in range(len(CLASSES)):
            colour = "white" if share[row, column] > 0.45 else INK
            axis.text(column, row, matrix[row, column], ha="center", va="center", color=colour, fontsize=12)
    axis.set_xticks(range(len(CLASSES)), [c.replace(" ", "\n") for c in CLASSES], color=INK)
    axis.set_yticks(range(len(CLASSES)), CLASSES, color=INK)
    axis.set_xticks(np.arange(-0.5, len(CLASSES)), minor=True)
    axis.set_yticks(np.arange(-0.5, len(CLASSES)), minor=True)
    axis.grid(which="minor", color="white", linewidth=2)
    axis.tick_params(which="both", length=0)
    axis.spines[:].set_visible(False)
    axis.set_xlabel("Predicted diagnosis", color=MUTED, labelpad=8)
    axis.set_ylabel("Actual diagnosis", color=MUTED, labelpad=8)
    axis.set_title("ResNet-18 on the test photos (number of photos)", color=INK, loc="left", fontsize=11, pad=12)
    figure.tight_layout()
    figure.savefig(path, facecolor="white")
    plt.close(figure)


def plot_comparison(results: dict, path: Path) -> None:
    names = [name for name in MODELS if name in results]
    figure, axis = plt.subplots(figsize=(7.4, 2.5), dpi=160)
    for y, name in enumerate(names):
        value, (low, high) = results[name]["macro_f1"], results[name]["macro_f1_95ci"]
        axis.barh(y, value, height=0.5, color=BLUE if name == "resnet18" else GREY)
        axis.plot([low, high], [y, y], color=INK, linewidth=1.5, solid_capstyle="butt")
        axis.text(high + 0.015, y, f"{value:.2f}", va="center", color=INK, fontsize=11)
    axis.set_yticks(range(len(names)), [MODELS[name] for name in names], color=INK)
    axis.invert_yaxis()
    axis.set_xlim(0, 1.1)
    axis.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    axis.tick_params(length=0, colors=MUTED)
    axis.tick_params(axis="y", colors=INK)
    axis.grid(axis="x", color=GRID, linewidth=1)
    axis.set_axisbelow(True)
    axis.spines[:].set_visible(False)
    axis.set_title("Macro F1 on the test photos (line: 95% interval)", color=INK, loc="left", fontsize=11, pad=10)
    figure.tight_layout()
    figure.savefig(path, facecolor="white")
    plt.close(figure)


def main() -> None:
    reports = Path("reports")
    photos = pd.read_csv("data/splits.csv")
    test_x, _, files = load_split(photos, Path("data/images"), "test")
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load("models/resnet18_chicken.pt", map_location="cpu", weights_only=True))
    table = pd.DataFrame(predict(model, test_x, "cpu"), columns=CLASSES)
    table.insert(0, "file", files)
    table.to_csv(reports / "predictions_resnet18.csv", index=False, float_format="%.4f")

    results = {}
    for name in MODELS:
        path = reports / f"predictions_{name}.csv"
        if path.exists():
            predictions = pd.read_csv(path).merge(photos, on="file", validate="one_to_one")
            predictions["truth"] = predictions["label"].map(CLASSES.index)
            results[name] = score(predictions)
            print(f"{MODELS[name]:32} accuracy {results[name]['accuracy']:.3f}  macro F1 {results[name]['macro_f1']:.3f}")
    (reports / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    plot_confusion(np.array(results["resnet18"]["confusion_matrix"]), reports / "confusion_matrix.png")
    plot_comparison(results, reports / "model_comparison.png")


if __name__ == "__main__":
    main()
