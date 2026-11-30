# h(AI)r: Scalp-Condition Image Classification

An educational project comparing a custom convolutional neural network trained from scratch with an ImageNet-pretrained ResNet18 fine-tuned to classify scalp images into ten dataset classes. It is an image-classification and awareness tool, not a medical diagnostic system.

## Objectives

- Explore the supplied image dataset and its train/validation/test splits.
- Train and compare a custom CNN and transfer-learned ResNet18.
- Evaluate saved models with accuracy, precision, recall, F1-score, classification reports, and confusion matrices.
- Visualize model attention using Grad-CAM while recognizing its limitations.

## Classes

The project has exactly ten classes:

1. Alopecia Areata
2. Contact Dermatitis
3. Folliculitis
4. Head Lice
5. Lichen Planus
6. Male Pattern Baldness
7. Psoriasis
8. Seborrheic Dermatitis
9. Telogen Effluvium
10. Tinea Capitis

## Project structure

```text
h(AI)r/
├── dataset/                   # train, val, test, each with 10 class folders
├── notebooks/                 # five focused project notebooks
├── src/                       # models, data, training, evaluation, prediction
├── models/                    # preserved trained model checkpoints
├── archive/                   # original notebook, config, and sample images
├── results/
│   ├── graphs/
│   ├── confusion_matrices/
│   ├── classification_reports/
│   └── training_history/
├── app.py                     # small Tkinter image-prediction application
├── config.py                  # shared class, path, and training settings
├── class_names.json
├── requirements.txt
└── README.md
```

The original notebook and sample images are archived under `archive/` as historical references. Canonical model checkpoints and histories are stored under `models/` and `results/`. `config.py` is the source of truth for project paths and settings. The dataset files were moved intact into `dataset/`; no images were changed.

## Dataset and preprocessing

The dataset is at `dataset/`, with `train/`, `val/`, and `test/` folders. Each split must contain the same ten class folders. The dataset loader verifies the class names and ordering for all splits. Dataset files are not changed by this project.

All images are resized to 224×224 and normalized with ImageNet channel means and standard deviations. Training images additionally receive a random horizontal flip and random rotation up to 10 degrees. Validation and test images are not augmented.

## Models and training

### Custom CNN

The custom network is the original three convolution-block design (16, 32, then 64 channels) followed by a 128-unit fully connected layer and a 10-output classifier. It is trained from scratch with CrossEntropyLoss and Adam at learning rate 0.001 for 10 epochs; its final-epoch weights are saved.

### ResNet18

ResNet18 starts from ImageNet pretrained weights. Its 1000-class output layer is replaced by a 10-class layer, and all model layers are fine-tuned. New training runs use CrossEntropyLoss and Adam at learning rate 0.0005 with weight decay 0.0001, up to 20 epochs, and validation-loss early stopping (patience 4). The legacy ResNet checkpoint was trained using AdamW; the existing checkpoint is preserved and was not retrained. Results from a future Adam run should therefore be identified as a new experiment.

Training saves the custom CNN's final-epoch weights and the ResNet18's best-validation weights to `models/`. Both produce an epoch-by-epoch CSV under `results/training_history/` and a training plot under `results/graphs/`. Do not use the test split to select training settings.

```powershell
python -m src.train --model custom_cnn
python -m src.train --model resnet18
```

Training is not run automatically by importing the project or opening the app.

## Evaluation

Evaluation runs against the supplied test split and saves a JSON classification report, confusion-matrix CSV, and confusion-matrix graph under `results/`.

```powershell
python -m src.evaluate --model custom_cnn
python -m src.evaluate --model resnet18
```

The supplied test split has already been inspected for historical comparisons. Treat new results on that split as exploratory, not as an untouched final estimate. The available dataset metadata also does not establish patient/source-separated splits or external validation.

## Dataset audit

```powershell
python -m src.audit_dataset --data-root dataset --output-json results/dataset_audit.json
```

## Prediction application

Run the app from the project root after installing dependencies and placing checkpoints in `models/`:

```powershell
python app.py
```

Choose a model and image to view the predicted class and model confidence. Predictions are not diagnoses and may be unreliable for unrelated or poor-quality images.

Prediction can also be used from Python:

```python
from pathlib import Path
from src.predict import predict_image

class_name, confidence = predict_image(Path("example.jpg"), model_name="resnet18")
print(class_name, confidence)
```

## Grad-CAM

`src/gradcam.py` uses the last CNN convolution layer or the final ResNet18 residual block. A Grad-CAM heatmap indicates image regions that influenced a particular prediction; it does not establish that the model reasoned correctly or that a highlighted region is clinically meaningful.

## Installation

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

The application uses Python's built-in Tkinter UI toolkit. On some Linux distributions Tkinter is installed separately by the operating system.

## Notebooks

Open the notebooks in `notebooks/` in order:

1. `01_data_exploration.ipynb`
2. `02_custom_cnn.ipynb`
3. `03_resnet18.ipynb`
4. `04_model_evaluation.ipynb`
5. `05_gradcam.ipynb`

The training notebooks contain explicit training calls. Running them trains a model; do not execute those cells if you only want to inspect or evaluate the preserved checkpoints.

## Results and limitations

The archived notebook, histories, and comparison CSVs are historical project artifacts. Existing accuracy values must not be presented as independently verified medical performance. The dataset audit checks exact byte-identical files but does not detect near-duplicates or group images by patient/source. Grad-CAM and confidence scores do not indicate clinical certainty.
