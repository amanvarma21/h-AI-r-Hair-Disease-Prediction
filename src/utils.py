import csv
import json
import random
from pathlib import Path

import numpy as np
import torch

from config import CLASS_NAMES_PATH, DEVICE_NAME, EXPECTED_CLASSES


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    if DEVICE_NAME == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_class_names(path: Path = CLASS_NAMES_PATH):
    with path.open("r", encoding="utf-8") as file:
        class_names = json.load(file)
    if class_names != list(EXPECTED_CLASSES):
        raise ValueError(f"Unexpected class mapping in {path}: {class_names!r}")
    return class_names


def save_history(history, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy"]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def load_checkpoint(checkpoint_path: Path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        class_names = checkpoint.get("class_names")
        metadata = checkpoint
    else:
        state_dict = checkpoint
        class_names = None
        metadata = {}
    return state_dict, class_names, metadata
