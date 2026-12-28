from pathlib import Path

import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split


# ==========================================
# KONFIGURASI
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset" / "kvasir-dataset-v2"
OUTPUT_DIR = BASE_DIR / "results"

RANDOM_STATE = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def check_image(image_path):
    try:
        with Image.open(image_path) as img:
            img.verify()
        return True
    except (UnidentifiedImageError, OSError, ValueError):
        return False


def collect_dataset():
    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Folder dataset tidak ditemukan: {DATASET_DIR}"
        )

    records = []
    corrupted_images = []

    class_folders = sorted(
        folder for folder in DATASET_DIR.iterdir()
        if folder.is_dir()
    )

    if len(class_folders) < 3:
        raise ValueError("Dataset harus memiliki minimal 3 kelas.")

    print("=" * 55)
    print("PEMERIKSAAN DATASET KVASIR")
    print("=" * 55)

    for class_folder in class_folders:
        class_name = class_folder.name

        image_paths = [
            path for path in class_folder.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ]

        valid_count = 0

        for image_path in image_paths:
            if check_image(image_path):
                records.append({
                    "image_path": str(image_path.resolve()),
                    "label": class_name
                })
                valid_count += 1
            else:
                corrupted_images.append(str(image_path))

        print(f"{class_name:<25} : {valid_count} gambar")

    print("-" * 55)
    print(f"Total gambar valid : {len(records)}")
    print(f"Gambar rusak       : {len(corrupted_images)}")

    if corrupted_images:
        corrupted_file = OUTPUT_DIR / "corrupted_images.txt"
        corrupted_file.write_text(
            "\n".join(corrupted_images),
            encoding="utf-8"
        )
        print(f"Daftar gambar rusak disimpan: {corrupted_file}")

    if not records:
        raise ValueError("Tidak ditemukan gambar yang valid.")

    return pd.DataFrame(records)


def split_dataset(df):
    train_df, temporary_df = train_test_split(
        df,
        test_size=TEST_SIZE + VAL_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["label"]
    )

    relative_val_size = VAL_SIZE / (TEST_SIZE + VAL_SIZE)

    val_df, test_df = train_test_split(
        temporary_df,
        test_size=1 - relative_val_size,
        random_state=RANDOM_STATE,
        stratify=temporary_df["label"]
    )

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()

    train_df["split"] = "train"
    val_df["split"] = "validation"
    test_df["split"] = "test"

    return pd.concat(
        [train_df, val_df, test_df],
        ignore_index=True
    )


def show_distribution(df):
    print("\nDISTRIBUSI DATASET")
    print("=" * 65)

    distribution = pd.crosstab(
        df["label"],
        df["split"],
        margins=True
    )

    print(distribution)

    print("\nTOTAL PEMBAGIAN")
    print("-" * 40)

    for split_name in ["train", "validation", "test"]:
        total = (df["split"] == split_name).sum()
        print(f"{split_name:<15}: {total} gambar")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset_df = collect_dataset()

    print("\nMembagi dataset...")
    split_df = split_dataset(dataset_df)

    output_file = OUTPUT_DIR / "dataset_split.csv"
    split_df.to_csv(output_file, index=False)

    show_distribution(split_df)

    print("\n" + "=" * 55)
    print("PREPROCESSING BERHASIL")
    print("=" * 55)
    print(f"File pembagian dataset: {output_file}")


if __name__ == "__main__":
    main()