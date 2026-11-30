from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from config import (
    BATCH_SIZE,
    EXPECTED_CLASSES,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    NUM_WORKERS,
    TEST_DIR,
    TRAIN_DIR,
    VAL_DIR,
)


def build_transforms(image_size: int = IMAGE_SIZE):
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    evaluation_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_transform, evaluation_transform


def load_datasets():
    train_transform, evaluation_transform = build_transforms()
    train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transform)
    val_dataset = datasets.ImageFolder(VAL_DIR, transform=evaluation_transform)
    test_dataset = datasets.ImageFolder(TEST_DIR, transform=evaluation_transform)

    expected = list(EXPECTED_CLASSES)
    for split_name, dataset in (
        ("train", train_dataset),
        ("validation", val_dataset),
        ("test", test_dataset),
    ):
        if dataset.classes != expected:
            raise ValueError(
                f"{split_name} class names/order must match the project's 10 classes. "
                f"Expected {expected!r}, got {dataset.classes!r}."
            )
    return train_dataset, val_dataset, test_dataset


def make_loader(dataset, shuffle: bool, batch_size: int = BATCH_SIZE):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=False,
    )


def make_dataloaders(batch_size: int = BATCH_SIZE):
    train_dataset, val_dataset, test_dataset = load_datasets()
    return (
        make_loader(train_dataset, True, batch_size),
        make_loader(val_dataset, False, batch_size),
        make_loader(test_dataset, False, batch_size),
    )
