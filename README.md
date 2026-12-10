# 🖼️ DUPLIX: Smart Duplicate Image Detection

[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-KNN-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Image%20Analysis-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)

An end-to-end Machine Learning and Image Analysis web application that identifies **Exact Duplicates**, **Near Duplicates**, and **Different Images** using optimized **K-Nearest Neighbors (KNN)**, perceptual hashing, SIFT, and multi-scale geometric verification. Built with **Scikit-Learn**, **OpenCV**, and **Streamlit**, DUPLIX features interactive image comparisons, automatic duplicate grouping, and benchmark evaluation through a modern animated dashboard.

*Different Pixels. Same Picture.*

🔗 **Live Demo:** https://duplix-smart-duplicate-image-detection-2u3dszmwmwmgzmuyj3sxgt.streamlit.app/

---

## ✨ Key Features

- **Smart Duplicate Detection:** Identifies exact copies and visually modified versions of the same source image.
- **Crop-Aware Image Matching:** Uses local feature matching and geometric verification to improve detection of cropped, resized, compressed, rotated, and brightness-adjusted images.
- **Batch Image Analysis:** Upload 2–40 images and compare every unique image pair automatically.
- **Visual Similarity Diagnostics:** Displays perceptual hash agreement and KNN duplicate votes separately, with side-by-side image previews.
- **Automatic Duplicate Grouping:** Organizes related images into groups for convenient inspection without deleting any files.
- **Benchmark Evaluation & Reports:** Includes bundled unseen-image and fresh-image benchmarks, prediction reports, and model evaluation metrics.
- **Interactive Dashboard UI:** Modern dark-mode interface with visual animations, interactive charts, prediction filters, and a clear-all upload control.

---

## 🧠 How It Works

1. **Dataset & Target Setup:**
   - Uses 70 training-dataset images derived from 10 original source images, including copies, crops, resizing, rotation, compression, and brightness variations.
   - Frames ML prediction as binary image-pair classification: **Duplicate** vs. **Different**.
   - Includes separate bundled and fresh benchmark collections containing 24 and 32 images respectively.
2. **Image Preprocessing & Feature Extraction:**
   - **Perceptual Hashing:** Compares compact visual fingerprints rather than relying only on filenames or raw file contents.
   - **SIFT (Scale-Invariant Feature Transform):** Extracts local image features to help identify shared visual content despite transformations.
   - **Pairwise Features:** Converts image comparisons into numerical features suitable for KNN classification.
3. **Model Training & Hyperparameter Optimization:**
   - **Model:** K-Nearest Neighbors classifier implemented using Scikit-Learn.
   - **Optimization:** Searches candidate neighbor counts, distance metrics, and weighting configurations using validation performance.
   - **Selected Configuration:** `n_neighbors=11`, `metric="cosine"` in the displayed DUPLIX 4.0 application.
   - **Model Export:** Saves the trained model as `models/duplix_knn_v3.joblib` for application inference.
4. **Prediction & Geometric Verification:**
   - Checks for exact duplicates and uses KNN to classify other image pairs.
   - Multi-scale geometric verification helps resolve difficult matches, particularly cropped and resized variants.
   - Displays the final classification as **Exact duplicate**, **Near duplicate**, or **Different**.
   - Perceptual hash agreement and KNN duplicate vote are independent diagnostic indicators, not calibrated prediction probabilities.

---

## 📊 Model Performance

| Metric | Score / Status | Details |
| :--- | :---: | :--- |
| **Selected K** | **11** | Number of nearest neighbors |
| **Distance Metric** | **Cosine** | Selected model configuration |
| **Test Accuracy** | See `metrics.json` | Latest held-out evaluation |
| **Precision, Recall & F1** | See `metrics.json` | Classification performance |
| **Bundled Benchmark** | 24 images | 276 possible unique image pairs |
| **Fresh Benchmark** | 32 images | 496 possible unique image pairs |
| **Geometric Verification** | See `verification.json` | Additional duplicate verification results |

The repository includes `grid_results.csv`, `test_predictions.csv`, `fresh_predictions.csv`, and `regression_predictions.csv` for detailed evaluation. Benchmark performance does not guarantee equivalent accuracy on arbitrary real-world images.

---

## 📂 Project Structure

```text
DUPLIX-Smart-Duplicate-Image-Detection/
├── app.py                       # Streamlit dashboard and inference
├── features.py                  # Image feature extraction
├── verify.py                    # Geometric verification
├── train.py                     # KNN training and optimization
├── fresh_test.py                # Fresh benchmark evaluation
├── DUPLIX_Training.ipynb         # Training notebook
├── requirements.txt             # Project dependencies
├── models/
│   └── duplix_knn_v3.joblib       # Serialized KNN model
├── dataset/
│   ├── images/                  # Training-dataset images
│   └── labels.csv                # Source image labels
├── unseen_test/
│   ├── images/                  # Bundled benchmark images
│   ├── image_labels.csv
│   ├── ground_truth_pairs.csv
│   └── README.txt
├── fresh_test/
│   ├── images/                  # Fresh benchmark images
│   └── image_labels.csv
├── metrics.json                 # Model evaluation metrics
├── verification.json            # Verification results
├── grid_results.csv              # Hyperparameter search results
├── test_predictions.csv         # Held-out predictions
├── fresh_predictions.csv        # Fresh benchmark predictions
├── regression_predictions.csv   # Regression test predictions
├── .gitignore                    # Git exclusions
└── README.md                    # Project documentation
```

---

## 🚀 Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Shashank12433/DUPLIX-Smart-Duplicate-Image-Detection.git
   cd DUPLIX-Smart-Duplicate-Image-Detection
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Start the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

---

## 🛠️ Tech Stack

- **Language:** Python
- **Machine Learning:** Scikit-Learn, K-Nearest Neighbors, hyperparameter optimization, Joblib
- **Image Analysis:** OpenCV, SIFT, perceptual hashing, multi-scale geometric verification
- **Data Processing & Evaluation:** NumPy, Pandas
- **Frontend & Deployment:** Streamlit, custom CSS3, visual animations, Streamlit Community Cloud (deployment target)
