<div align="center">

# 🩺 EndoAI

### Sistem Klasifikasi Temuan Endoskopi Saluran Pencernaan Berbasis Web Menggunakan CNN dan EfficientNetB0

![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

![Dataset](https://img.shields.io/badge/Dataset-8000_Images-2563EB?style=flat-square)
![Classes](https://img.shields.io/badge/Classes-8-14B8A6?style=flat-square)
![Accuracy](https://img.shields.io/badge/Test_Accuracy-85.42%25-success?style=flat-square)

**Final Exam Project — Machine Learning 2026**

Universitas Muhammadiyah Malang

</div>

---

## 📖 Project Overview

EndoAI merupakan aplikasi berbasis web untuk melakukan
klasifikasi citra endoskopi saluran pencernaan menggunakan
pendekatan deep learning.

Penelitian ini membandingkan dua arsitektur model,
yaitu Custom Convolutional Neural Network (CNN) dan
EfficientNetB0 dengan pendekatan transfer learning.

Model dengan performa terbaik diimplementasikan
ke dalam aplikasi web interaktif menggunakan Streamlit.

Aplikasi dikembangkan untuk kebutuhan penelitian dan
pembelajaran, bukan sebagai alat diagnosis medis.

## 🎯 Tujuan Penelitian

- Mengimplementasikan deep learning pada citra endoskopi.
- Membandingkan performa Custom CNN dan EfficientNetB0.
- Mengevaluasi model menggunakan data testing terpisah.
- Mengembangkan aplikasi klasifikasi berbasis web.
- Menampilkan hasil prediksi secara visual dan interaktif.

## 📊 Dataset

Dataset yang digunakan adalah **Kvasir Dataset V2**.

| Informasi | Keterangan |
|---|---|
| Jenis data | Citra endoskopi |
| Jumlah gambar | 8.000 |
| Jumlah kelas | 8 |
| Ukuran input model | 224 × 224 piksel |
| Format warna | RGB |
| Task | Multiclass Image Classification |

Sumber dataset:

- [Kvasir Dataset - Kaggle](https://www.kaggle.com/datasets/yasserhessein/the-kvasir-dataset)
- [Official Kvasir Dataset - Simula](https://datasets.simula.no/kvasir/)

### Target Classes

| ID | Kelas |
|---:|---|
| 0 | dyed-lifted-polyps |
| 1 | dyed-resection-margins |
| 2 | esophagitis |
| 3 | normal-cecum |
| 4 | normal-pylorus |
| 5 | normal-z-line |
| 6 | polyps |
| 7 | ulcerative-colitis |

### Data Splitting

| Subset | Persentase | Jumlah gambar |
|---|---:|---:|
| Training | 70% | 5.600 |
| Validation | 15% | 1.200 |
| Testing | 15% | 1.200 |
| Total | 100% | 8.000 |

Pembagian data menggunakan stratified split
dengan random state 42.

## 🔄 Research Workflow

```mermaid
flowchart TD
    A[Kvasir Dataset V2] --> B[Data Validation]
    B --> C[Stratified Data Splitting]
    C --> D[Image Preprocessing]
    D --> E[Custom CNN]
    D --> F[EfficientNetB0]
    E --> G[Model Training]
    F --> G
    G --> H[Testing and Evaluation]
    H --> I[Model Comparison]
    I --> J[EfficientNetB0]
    J --> K[EndoAI Streamlit App]
```

## 🧹 Image Preprocessing

Tahapan preprocessing yang digunakan:

1. Validasi file gambar.
2. Konversi gambar ke RGB.
3. Resize menjadi 224 × 224 piksel.
4. Random Horizontal Flip pada data training.
5. Random Rotation hingga 10 derajat pada data training.
6. Konversi gambar menjadi tensor.
7. Normalisasi menggunakan statistik ImageNet.

| Normalization | Nilai |
|---|---|
| Mean | [0.485, 0.456, 0.406] |
| Standard deviation | [0.229, 0.224, 0.225] |

Augmentasi hanya diterapkan pada data training.

## 🧠 Model Architecture

### 1. Custom CNN

Custom CNN dibangun dan dilatih dari awal.

Komponen arsitektur:

- Four Convolutional Layers
- Batch Normalization
- ReLU Activation
- Max Pooling
- Adaptive Average Pooling
- Fully Connected Layer
- Dropout 0.4 dan 0.3
- Eight Output Classes

```mermaid
flowchart TD
    A[RGB Image 224x224] --> B[Conv2D 32]
    B --> C[Conv2D 64]
    C --> D[Conv2D 128]
    D --> E[Conv2D 256]
    E --> F[Adaptive Average Pooling]
    F --> G[Classifier]
    G --> H[8 Output Classes]
```

### 2. EfficientNetB0

EfficientNetB0 menggunakan pretrained weights ImageNet
dengan pendekatan transfer learning.

Parameter feature extractor dibekukan dan classifier
terakhir disesuaikan dengan delapan kelas target.

Model ini dipilih sebagai model utama aplikasi
berdasarkan hasil evaluasi testing.

## ⚙️ Training Configuration

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Epochs | 15 |
| Batch Size | 16 |
| Learning Rate | 0.001 |
| Optimizer | Adam |
| Loss Function | CrossEntropyLoss |
| Image Size | 224 × 224 |
| Random State | 42 |
| Best Checkpoint | Lowest Validation Loss |

## 📈 Training Results

### Custom CNN

![Custom CNN Training History](results/plots/custom_cnn_history.png)

### EfficientNetB0

![EfficientNetB0 Training History](results/plots/efficientnet_b0_history.png)

Hasil training pada epoch ke-15:

| Metric | Custom CNN | EfficientNetB0 |
|---|---:|---:|
| Training Accuracy | 66.88% | 85.20% |
| Validation Accuracy | 73.17% | 87.75% |
| Training Loss | 0.6833 | 0.3795 |
| Validation Loss | 0.6245 | 0.3350 |

Checkpoint terbaik dipilih berdasarkan validation loss
terendah, bukan semata-mata epoch terakhir.

## 🏆 Model Evaluation

Evaluasi dilakukan menggunakan 1.200 gambar testing
yang terpisah dari data training dan validation.

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1-score |
|---|---:|---:|---:|---:|
| Custom CNN | 69.42% | 69.37% | 69.42% | 69.18% |
| **EfficientNetB0** | **85.42%** | **85.45%** | **85.42%** | **85.40%** |

![Model Comparison](results/plots/model_comparison.png)

### Prediction Summary

| Model | Correct | Incorrect |
|---|---:|---:|
| Custom CNN | 833 | 367 |
| EfficientNetB0 | 1025 | 175 |

EfficientNetB0 menghasilkan accuracy lebih tinggi
sebesar 16 poin persentase dibandingkan Custom CNN.

### Confusion Matrix - Custom CNN

![CNN Confusion Matrix](results/plots/custom_cnn_confusion_matrix.png)

### Confusion Matrix - EfficientNetB0

![EfficientNet Confusion Matrix](results/plots/efficientnet_b0_confusion_matrix.png)

### Detailed Evaluation Reports

- [Custom CNN Report](results/reports/custom_cnn_classification_report.txt)
- [EfficientNetB0 Report](results/reports/efficientnet_b0_classification_report.txt)
- [Model Comparison CSV](results/reports/model_comparison.csv)

## 💻 Web Application Features

- Animated Landing Page
- Endoscopy Image Classification
- Interactive Image Upload
- Dataset Image Carousel (when dataset is available)
- Dataset Explorer
- Top 3 Predictions
- Class Probability Visualization
- Inference Time Information
- Image Preprocessing Laboratory
- Model Methodology
- Download Prediction Results as CSV

Aplikasi menggunakan EfficientNetB0 sebagai model
inferensi utama.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| PyTorch | Deep Learning |
| Torchvision | Image Transformation |
| Streamlit | Web Application |
| Pillow | Image Processing |
| Pandas | Data Analysis |
| Matplotlib | Visualization |
| Seaborn | Statistical Visualization |
| Scikit-learn | Model Evaluation |
| GitHub | Version Control |

## 📁 Project Structure

```text
Klasifikasi-Endoskopi-124/
├── src/
│   ├── app.py
│   ├── train.py
│   ├── prepare_data.py
│   ├── evaluate.py
│   └── requirements.txt
├── models/
│   └── checkpoints/
│       ├── custom_cnn_best.pth
│       └── efficientnet_b0_best.pth
├── results/
│   ├── class_mapping.json
│   ├── custom_cnn_history.csv
│   ├── efficientnet_b0_history.csv
│   ├── plots/
│   └── reports/
├── .gitignore
└── README.md
```

## 🚀 Installation

### Clone Repository

```bash
git clone https://github.com/alfitXX/Klasifikasi-Endoskopi-124.git
cd Klasifikasi-Endoskopi-124
```

### Create Virtual Environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install Application Dependencies

Use Python 3.13.

```bash
python -m pip install -r src/requirements.txt
```

### Run Application

```bash
python -m streamlit run src/app.py
```

Access the application at:

http://localhost:8501

### Optional: Reproduce Training

Install additional training and evaluation dependencies:

```bash
python -m pip install pandas numpy scikit-learn matplotlib seaborn tqdm
```

Download Kvasir V2 and extract it into
`dataset/kvasir-dataset-v2/`.

```bash
python src/prepare_data.py
python src/train.py
python src/evaluate.py
```

The dataset and locally generated split file
are not included in the repository.

## 🌐 Live Demo

[Open EndoAI Live Demo](https://klasifikasi-endoskopi-124-csjipfymgikhzvp3vrpywm.streamlit.app/)

## 📝 Conclusion

Based on the testing results, EfficientNetB0 achieved
better performance than Custom CNN across all four
evaluation metrics.

EfficientNetB0 obtained an accuracy of 85.42%
and a macro F1-score of 85.40%.

Therefore, EfficientNetB0 was selected as the
primary inference model for EndoAI.

These experimental results do not establish clinical
safety or reliability.

## 📚 Dataset Reference

Pogorelov, K., et al. (2017).
Kvasir: A Multi-Class Image Dataset for Computer
Aided Gastrointestinal Disease Detection.
Proceedings of the 8th ACM Multimedia Systems Conference.

[Official Dataset](https://datasets.simula.no/kvasir/)

The Kvasir dataset is used for educational
and research purposes.

## 👨‍💻 Developer

<div align="center">

### Rizqullah Zuhayr Alfito Khan

**NIM: 202310370311124**

Informatika

Fakultas Teknik

Universitas Muhammadiyah Malang

2026

[![GitHub](https://img.shields.io/badge/GitHub-alfitXX-181717?style=for-the-badge&logo=github)](https://github.com/alfitXX)

---

**EndoAI — Final Exam Project Machine Learning 2026**

</div>
