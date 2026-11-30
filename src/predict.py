from pathlib import Path
from typing import Optional

import torch
from PIL import Image

import config
from .data_loader import build_transforms
from .model import build_model
from .utils import get_device, load_checkpoint, load_class_names


def load_predictor(model_name: str, checkpoint_path: Optional[Path] = None):
    device = get_device()
    checkpoint_path = checkpoint_path or config.CHECKPOINT_PATHS[model_name]
    state_dict, saved_classes, _ = load_checkpoint(checkpoint_path, device)
    class_names = saved_classes or load_class_names()
    if len(class_names) != config.NUM_CLASSES:
        raise ValueError(f"Expected {config.NUM_CLASSES} class names, got {len(class_names)}.")

    model = build_model(model_name, num_classes=len(class_names))
    model.load_state_dict(state_dict)
    model.to(device).eval()
    _, evaluation_transform = build_transforms()
    return model, class_names, evaluation_transform, device


@torch.no_grad()
def predict_image(
    image_path: Path,
    model_name: str = "resnet18",
    checkpoint_path: Optional[Path] = None,
):
    model, class_names, transform, device = load_predictor(model_name, checkpoint_path)
    with Image.open(image_path) as image:
        input_tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
    probabilities = torch.softmax(model(input_tensor), dim=1)[0]
    confidence, predicted_index = probabilities.max(dim=0)
    return class_names[predicted_index.item()], float(confidence.item())
