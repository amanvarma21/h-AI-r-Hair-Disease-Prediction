import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

import config
from .data_loader import load_datasets, make_loader
from .model import build_model
from .utils import get_device, load_checkpoint


@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    labels = []
    predictions = []
    for images, targets in loader:
        logits = model(images.to(device))
        labels.extend(targets.tolist())
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
    return np.asarray(labels), np.asarray(predictions)


def evaluate_model(model_name: str, checkpoint_path: Path):
    device = get_device()
    _, _, test_dataset = load_datasets()
    test_loader = make_loader(test_dataset, shuffle=False)
    state_dict, checkpoint_classes, metadata = load_checkpoint(checkpoint_path, device)
    if checkpoint_classes is not None and checkpoint_classes != test_dataset.classes:
        raise ValueError("Checkpoint class order does not match the test dataset.")

    model = build_model(model_name, num_classes=len(test_dataset.classes))
    model.load_state_dict(state_dict)
    model.to(device)
    labels, predictions = collect_predictions(model, test_loader, device)
    class_names = test_dataset.classes
    metrics = {
        "model_name": model_name,
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision_macro": float(precision_score(labels, predictions, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(labels, predictions, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "test_samples": int(len(labels)),
        "class_names": class_names,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "selected_epoch": metadata.get("selected_epoch", metadata.get("best_epoch")),
        "selected_val_loss": metadata.get("selected_val_loss", metadata.get("best_val_loss")),
        "best_epoch": metadata.get("best_epoch"),
        "best_val_loss": metadata.get("best_val_loss"),
        "dataset_root": str(config.DATASET_ROOT),
        "evaluated_split": "test",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_note": (
            "The supplied test split has already been inspected in historical "
            "comparisons; treat these results as exploratory."
        ),
    }

    results_dir = config.RESULTS_DIR
    report_dir = results_dir / "classification_reports"
    matrix_dir = results_dir / "confusion_matrices"
    graph_dir = results_dir / "graphs"
    for directory in (report_dir, matrix_dir, graph_dir):
        directory.mkdir(parents=True, exist_ok=True)

    report = classification_report(
        labels, predictions, labels=list(range(len(class_names))),
        target_names=class_names, zero_division=0, output_dict=True,
    )
    with (report_dir / f"{model_name}.json").open("w", encoding="utf-8") as file:
        json.dump({"metrics": metrics, "classification_report": report}, file, indent=2)

    matrix = confusion_matrix(labels, predictions, labels=list(range(len(class_names))))
    with (matrix_dir / f"{model_name}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["True / predicted", *class_names])
        for name, row in zip(class_names, matrix):
            writer.writerow([name, *row.tolist()])

    figure, axis = plt.subplots(figsize=(10, 8))
    axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    axis.set_yticks(range(len(class_names)), class_names)
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.set_title(f"{model_name} confusion matrix")
    figure.tight_layout()
    figure.savefig(graph_dir / f"{model_name}_confusion_matrix.png", dpi=150)
    plt.close(figure)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate a saved project model on the test split.")
    parser.add_argument("--model", choices=tuple(config.MODEL_SETTINGS), required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args()
    checkpoint = args.checkpoint or config.CHECKPOINT_PATHS[args.model]
    print(json.dumps(evaluate_model(args.model, checkpoint), indent=2))


if __name__ == "__main__":
    main()
