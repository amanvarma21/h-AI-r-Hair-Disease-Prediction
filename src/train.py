import argparse
import json

import torch
import matplotlib.pyplot as plt
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

import config
from .data_loader import load_datasets, make_loader
from .model import build_model
from .utils import get_device, save_history, set_seed


def save_training_plot(history, path):
    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, metric, title in (
        (axes[0], "loss", "Loss"),
        (axes[1], "accuracy", "Accuracy"),
    ):
        axis.plot(epochs, [row[f"train_{metric}"] for row in history], marker="o", label="Train")
        axis.plot(epochs, [row[f"val_{metric}"] for row in history], marker="o", label="Validation")
        axis.set_xlabel("Epoch")
        axis.set_ylabel(title)
        axis.legend()
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.enable_grad() if training else torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            if training:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_samples += labels.size(0)

    if total_samples == 0:
        raise ValueError("Cannot run an epoch with an empty dataset.")
    return total_loss / total_samples, total_correct / total_samples


def train_model(model_name: str):
    if model_name not in config.MODEL_SETTINGS:
        raise ValueError(f"model_name must be one of {tuple(config.MODEL_SETTINGS)}")

    settings = config.MODEL_SETTINGS[model_name]
    set_seed(config.SEED)
    device = get_device()
    train_dataset, val_dataset, _ = load_datasets()
    train_loader = make_loader(train_dataset, shuffle=True)
    val_loader = make_loader(val_dataset, shuffle=False)

    model = build_model(
        model_name,
        num_classes=config.NUM_CLASSES,
        pretrained=(model_name == "resnet18"),
    ).to(device)
    optimizer = Adam(
        model.parameters(),
        lr=settings["learning_rate"],
        weight_decay=settings["weight_decay"],
    )

    criterion = nn.CrossEntropyLoss()
    scheduler = (
        ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-6)
        if model_name == "resnet18"
        else None
    )
    history = []
    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    patience = settings["early_stopping_patience"]
    patience_count = 0

    for epoch in range(1, settings["epochs"] + 1):
        train_loss, train_accuracy = run_epoch(
            model, train_loader, criterion, device, optimizer
        )
        val_loss, val_accuracy = run_epoch(
            model, val_loader, criterion, device
        )
        if scheduler is not None:
            scheduler.step(val_loss)

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
        })
        print(
            f"Epoch {epoch:02d}/{settings['epochs']} | "
            f"Train loss {train_loss:.4f}, accuracy {train_accuracy:.4f} | "
            f"Val loss {val_loss:.4f}, accuracy {val_accuracy:.4f}"
        )

        if model_name == "custom_cnn":
            best_loss = val_loss
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
        elif val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            patience_count = 0
        elif model_name == "resnet18":
            patience_count += 1
            if patience is not None and patience_count >= patience:
                print(f"Early stopping after epoch {epoch}.")
                break

    if best_state is None:
        raise RuntimeError("Training completed without a best validation checkpoint.")

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = config.CHECKPOINT_PATHS[model_name]
    torch.save({
        "model_name": model_name,
        "model_state_dict": best_state,
        "class_names": train_dataset.classes,
        "selected_epoch": best_epoch,
        "selected_val_loss": best_loss,
        "best_epoch": best_epoch if model_name == "resnet18" else None,
        "best_val_loss": best_loss if model_name == "resnet18" else None,
        "config": {
            "image_size": config.IMAGE_SIZE,
            "batch_size": config.BATCH_SIZE,
            **settings,
        },
    }, checkpoint_path)

    history_path = config.RESULTS_DIR / "training_history" / f"{model_name}.csv"
    save_history(history, history_path)
    plot_path = config.RESULTS_DIR / "graphs" / f"{model_name}_training.png"
    save_training_plot(history, plot_path)
    metadata_path = config.RESULTS_DIR / "training_history" / f"{model_name}_metadata.json"
    metadata_path.write_text(json.dumps({
        "model_name": model_name,
        "class_names": train_dataset.classes,
        "selected_epoch": best_epoch,
        "selected_val_loss": best_loss,
        "best_epoch": best_epoch if model_name == "resnet18" else None,
        "best_val_loss": best_loss if model_name == "resnet18" else None,
        "checkpoint_path": str(checkpoint_path),
        "settings": settings,
    }, indent=2), encoding="utf-8")
    print(f"Saved selected checkpoint: {checkpoint_path}")
    print(f"Saved training history: {history_path}")
    print(f"Saved training plot: {plot_path}")
    print(f"Saved training metadata: {metadata_path}")
    return history


def main():
    parser = argparse.ArgumentParser(description="Train a project image classifier.")
    parser.add_argument(
        "--model",
        choices=tuple(config.MODEL_SETTINGS),
        default="resnet18",
        help="Choose the custom CNN or ResNet18.",
    )
    args = parser.parse_args()
    train_model(args.model)


if __name__ == "__main__":
    main()
