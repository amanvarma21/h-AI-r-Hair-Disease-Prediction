from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image

import config
from .data_loader import build_transforms
from .model import build_model, gradcam_target_layer
from .utils import get_device, load_checkpoint


def compute_gradcam(model, image_tensor, target_layer):
    activations = {}
    gradients = {}

    def save_activation(_module, _inputs, output):
        activations["value"] = output
        output.register_hook(lambda gradient: gradients.setdefault("value", gradient))

    hook = target_layer.register_forward_hook(save_activation)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(image_tensor)
        predicted_index = logits.argmax(dim=1).item()
        logits[0, predicted_index].backward()
    finally:
        hook.remove()

    activation = activations["value"]
    gradient = gradients["value"]
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    heatmap = torch.relu((weights * activation).sum(dim=1, keepdim=True))
    heatmap = functional.interpolate(
        heatmap, size=image_tensor.shape[-2:], mode="bilinear", align_corners=False
    )[0, 0]
    heatmap -= heatmap.min()
    heatmap /= heatmap.max().clamp_min(1e-8)
    confidence = torch.softmax(logits, dim=1)[0, predicted_index].item()
    return heatmap.detach().cpu().numpy(), predicted_index, confidence


def save_gradcam(image_path: Path, model_name: str, output_path: Path):
    device = get_device()
    checkpoint_path = config.CHECKPOINT_PATHS[model_name]
    state_dict, class_names, _ = load_checkpoint(checkpoint_path, device)
    class_names = class_names or list(config.EXPECTED_CLASSES)
    model = build_model(model_name, num_classes=len(class_names)).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    transform = build_transforms()[1]

    with Image.open(image_path) as image:
        original = image.convert("RGB").resize((config.IMAGE_SIZE, config.IMAGE_SIZE))
        tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
    heatmap, index, confidence = compute_gradcam(
        model, tensor, gradcam_target_layer(model, model_name)
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(original)
    axes[0].set_title("Original")
    axes[1].imshow(heatmap, cmap="jet")
    axes[1].set_title("Grad-CAM")
    axes[2].imshow(original)
    axes[2].imshow(heatmap, cmap="jet", alpha=0.4)
    axes[2].set_title("Overlay")
    for axis in axes:
        axis.axis("off")
    figure.suptitle(f"{class_names[index]} ({confidence:.1%})")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return class_names[index], confidence
