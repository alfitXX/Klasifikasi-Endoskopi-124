
from pathlib import Path
import copy
import json
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from tqdm import tqdm


# ==========================================
# KONFIGURASI
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = BASE_DIR / "results" / "dataset_split.csv"
CHECKPOINT_DIR = BASE_DIR / "models" / "checkpoints"
RESULT_DIR = BASE_DIR / "results"

IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 15
LEARNING_RATE = 0.001
RANDOM_STATE = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_STATE)

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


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

        image_path = row["image_path"]
        label = self.class_to_idx[row["label"]]

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


# ==========================================
# TRANSFORMASI GAMBAR
# ==========================================

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==========================================
# CUSTOM CNN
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
# EFFICIENTNETB0
# ==========================================

def create_efficientnet(num_classes):
    weights = models.EfficientNet_B0_Weights.DEFAULT

    model = models.efficientnet_b0(weights=weights)

    # Membekukan sebagian besar feature extractor
    for parameter in model.features.parameters():
        parameter.requires_grad = False

    # Melatih ulang bagian classifier
    input_features = model.classifier[1].in_features

    model.classifier[1] = nn.Linear(
        input_features,
        num_classes
    )

    return model


# ==========================================
# TRAINING DAN VALIDATION
# ==========================================

def train_one_epoch(model, loader, criterion, optimizer):
    model.train()

    total_loss = 0
    correct = 0
    total = 0

    progress = tqdm(loader, desc="Training", leave=False)

    for images, labels in progress:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        progress.set_postfix(loss=loss.item())

    return total_loss / total, correct / total


def validate(model, loader, criterion):
    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(
            loader, desc="Validation", leave=False
        ):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


# ==========================================
# PROSES TRAINING MODEL
# ==========================================

def train_model(model, model_name, train_loader, val_loader):
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        filter(
            lambda parameter: parameter.requires_grad,
            model.parameters()
        ),
        lr=LEARNING_RATE
    )

    best_val_loss = float("inf")
    best_model_state = copy.deepcopy(model.state_dict())

    history = []

    print(f"\n{'=' * 60}")
    print(f"MEMULAI TRAINING: {model_name}")
    print(f"Device: {DEVICE}")
    print(f"{'=' * 60}")

    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch + 1}/{EPOCHS}")

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer
        )

        val_loss, val_acc = validate(
            model, val_loader, criterion
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc
        })

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Accuracy: {train_acc:.4f}"
        )

        print(
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {val_acc:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = copy.deepcopy(model.state_dict())

            checkpoint_path = (
                CHECKPOINT_DIR / f"{model_name}_best.pth"
            )

            torch.save(best_model_state, checkpoint_path)

            print("Model terbaik berhasil disimpan.")

    model.load_state_dict(best_model_state)

    history_df = pd.DataFrame(history)
    history_df.to_csv(
        RESULT_DIR / f"{model_name}_history.csv",
        index=False
    )

    print(f"\nTraining {model_name} selesai.")

    return model


# ==========================================
# MAIN
# ==========================================

def main():
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"File dataset tidak ditemukan: {CSV_PATH}"
        )

    print("Perangkat yang digunakan:", DEVICE)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    dataframe = pd.read_csv(CSV_PATH)

    classes = sorted(dataframe["label"].unique())
    class_to_idx = {
        class_name: index
        for index, class_name in enumerate(classes)
    }

    print("\nJumlah kelas:", len(classes))
    print("Daftar kelas:", classes)

    with open(
        RESULT_DIR / "class_mapping.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            class_to_idx,
            file,
            indent=4,
            ensure_ascii=False
        )

    train_df = dataframe[
        dataframe["split"] == "train"
    ]

    val_df = dataframe[
        dataframe["split"] == "validation"
    ]

    train_dataset = EndoscopyDataset(
        train_df,
        class_to_idx,
        train_transform
    )

    val_dataset = EndoscopyDataset(
        val_df,
        class_to_idx,
        eval_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    print("\nJumlah data training:", len(train_dataset))
    print("Jumlah data validation:", len(val_dataset))

    # MODEL 1: CUSTOM CNN
    cnn_model = CustomCNN(len(classes))

    train_model(
        cnn_model,
        "custom_cnn",
        train_loader,
        val_loader
    )

    del cnn_model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # MODEL 2: EFFICIENTNETB0
    efficientnet_model = create_efficientnet(len(classes))

    train_model(
        efficientnet_model,
        "efficientnet_b0",
        train_loader,
        val_loader
    )

    print("\n" + "=" * 60)
    print("SEMUA PROSES TRAINING SELESAI")
    print("=" * 60)


if __name__ == "__main__":
    main()
