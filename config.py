from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = PROJECT_ROOT / "dataset"
TRAIN_DIR = DATASET_ROOT / "train"
VAL_DIR = DATASET_ROOT / "val"
TEST_DIR = DATASET_ROOT / "test"

CLASS_NAMES_PATH = PROJECT_ROOT / "class_names.json"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
CHECKPOINT_PATHS = {
    "custom_cnn": MODELS_DIR / "baseline_cnn.pth",
    "resnet18": MODELS_DIR / "resnet18_hair.pth",
}

NUM_CLASSES = 10
IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 0
SEED = 42
DEVICE_NAME = "cuda"

MODEL_SETTINGS = {
    "custom_cnn": {
        "learning_rate": 0.001,
        "epochs": 10,
        "weight_decay": 0.0,
        "early_stopping_patience": None,
    },
    "resnet18": {
        "learning_rate": 0.0005,
        "epochs": 10,
        "weight_decay": 0.0001,
        "early_stopping_patience": None,
    },
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

EXPECTED_CLASSES = (
    "Alopecia Areata",
    "Contact Dermatitis",
    "Folliculitis",
    "Head Lice",
    "Lichen Planus",
    "Male Pattern Baldness",
    "Psoriasis",
    "Seborrheic Dermatitis",
    "Telogen Effluvium",
    "Tinea Capitis",
)
