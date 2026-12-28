
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

import matplotlib.pyplot as plt
import seaborn as sns


# ==========================================
# KONFIGURASI
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

CSV_PATH = BASE_DIR / "results" / "dataset_split.csv"
CHECKPOINT_DIR = BASE_DIR / "models" / "checkpoints"
RESULT_DIR = BASE_DIR / "results"
PLOT_DIR = RESULT_DIR / "plots"
REPORT_DIR = RESULT_DIR / "reports"

IMAGE_SIZE = 224
BATCH_SIZE = 16

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

PLOT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# DATASET
# ==========================================

class EndoscopyDataset(Dataset):
    def __init__(self, dataframe, class_to_idx, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]

        image = Image.open(row["image_path"]).convert("RGB")
        label = self.class_to_idx[row["label"]]

        if self.transform:
            image = self.transform(image)

        return image, label


# ==========================================
# TRANSFORMASI GAMBAR
# ==========================================

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==========================================
# ARSITEKTUR CUSTOM CNN
# Harus sama dengan train.py
# ==========================================

class CustomCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


# ==========================================
# ARSITEKTUR EFFICIENTNETB0
# ==========================================

def create_efficientnet(num_classes):
    model = models.efficientnet_b0(weights=None)

    input_features = model.classifier[1].in_features

    model.classifier[1] = nn.Linear(
        input_features,
        num_classes
    )

    return model


# ==========================================
# PROSES PREDIKSI
# ==========================================

def predict_model(model, loader):
    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(labels.numpy())

    return np.array(all_labels), np.array(all_predictions)


# ==========================================
# EVALUASI MODEL
# ==========================================

def evaluate_model(model, model_name, loader, class_names):

    checkpoint_path = (
        CHECKPOINT_DIR / f"{model_name}_best.pth"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint tidak ditemukan: {checkpoint_path}"
        )

    state_dict = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model = model.to(DEVICE)

    y_true, y_pred = predict_model(model, loader)

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_true, y_pred,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred,
        average="macro",
        zero_division=0
    )

    print("\n" + "=" * 60)
    print(f"HASIL EVALUASI: {model_name}")
    print("=" * 60)

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1-Score  : {f1:.4f}")

    print("\nClassification Report:")
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0
    )

    print(report)

    report_file = (
        REPORT_DIR / f"{model_name}_classification_report.txt"
    )

    report_file.write_text(report, encoding="utf-8")

    # Confusion Matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(class_names)))
    )

    plt.figure(figsize=(12, 10))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / f"{model_name}_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    return {
        "model": model_name,
        "accuracy": accuracy,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1
    }


# ==========================================
# MAIN
# ==========================================

def main():

    print("=" * 60)
    print("EVALUASI MODEL KLASIFIKASI ENDOSKOPI")
    print("=" * 60)

    print("Device:", DEVICE)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    dataframe = pd.read_csv(CSV_PATH)

    with open(
        RESULT_DIR / "class_mapping.json",
        "r",
        encoding="utf-8"
    ) as file:
        class_to_idx = json.load(file)

    class_names = [
        name for name, index in sorted(
            class_to_idx.items(),
            key=lambda item: item[1]
        )
    ]

    test_df = dataframe[
        dataframe["split"] == "test"
    ]

    print("\nJumlah data testing:", len(test_df))
    print("Jumlah kelas:", len(class_names))

    test_dataset = EndoscopyDataset(
        test_df,
        class_to_idx,
        eval_transform
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    results = []

    # Evaluasi Custom CNN
    cnn_model = CustomCNN(len(class_names))

    cnn_result = evaluate_model(
        cnn_model,
        "custom_cnn",
        test_loader,
        class_names
    )

    results.append(cnn_result)

    del cnn_model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Evaluasi EfficientNetB0
    efficientnet_model = create_efficientnet(
        len(class_names)
    )

    efficientnet_result = evaluate_model(
        efficientnet_model,
        "efficientnet_b0",
        test_loader,
        class_names
    )

    results.append(efficientnet_result)

    # Perbandingan kedua model
    comparison_df = pd.DataFrame(results)

    comparison_file = (
        REPORT_DIR / "model_comparison.csv"
    )

    comparison_df.to_csv(
        comparison_file,
        index=False
    )

    print("\n" + "=" * 60)
    print("PERBANDINGAN KEDUA MODEL")
    print("=" * 60)

    print(comparison_df.to_string(index=False))

    print("\nHasil evaluasi disimpan di:", REPORT_DIR)
    print("Confusion matrix disimpan di:", PLOT_DIR)


if __name__ == "__main__":
    main()
