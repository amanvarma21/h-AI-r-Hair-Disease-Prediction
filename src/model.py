from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from config import NUM_CLASSES


class CustomCNN(nn.Module):
    """The project's original three-block CNN architecture."""

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        if num_classes != NUM_CLASSES:
            raise ValueError(f"This project is configured for exactly {NUM_CLASSES} classes.")
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 28 * 28, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, images):
        return self.classifier(self.features(images))


def build_model(model_name: str, num_classes: int = NUM_CLASSES, pretrained: bool = False):
    """Create either supported model with the requested number of output classes."""
    if num_classes != NUM_CLASSES:
        raise ValueError(f"This project is configured for exactly {NUM_CLASSES} classes.")
    if model_name == "custom_cnn":
        return CustomCNN(num_classes)
    if model_name == "resnet18":
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        model = resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    raise ValueError(f"Unknown model name: {model_name!r}")


def gradcam_target_layer(model, model_name: str):
    if model_name == "custom_cnn":
        return model.features[6]
    if model_name == "resnet18":
        return model.layer4[-1]
    raise ValueError(f"Unknown model name: {model_name!r}")
