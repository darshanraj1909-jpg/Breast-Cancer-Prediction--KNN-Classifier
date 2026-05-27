# Breast Cancer Prediction using K-Nearest Neighbors (KNN)

A complete machine learning pipeline built in Python to predict whether a breast cancer tumor is malignant or benign based on its features. This project demonstrates the end-to-end workflow of a classification problem, from data preprocessing to model evaluation.

## 🚀 Project Highlights
* **Data Preprocessing:** Handled missing values and dropped unnecessary identification columns to clean the dataset.
* **Outlier Removal (IQR):** Applied the Interquartile Range (IQR) method across numeric dimensions to remove severe outliers and improve model robustness.
* **Feature Scaling:** Implemented `StandardScaler` to normalize the data, a crucial step for distance-based algorithms like KNN.
* **Hyperparameter Tuning:** Evaluated multiple values of $k$ (3, 5, 7) to find the optimal number of neighbors for the highest accuracy.
* **Performance Evaluation:** Visualized model performance using a Confusion Matrix, Classification Report, and an ROC-AUC curve.

## 🛠️ Tech Stack
* **Language:** Python
* **Data Manipulation:** `pandas`, `numpy`
* **Machine Learning:** `scikit-learn`
* **Data Visualization:** `matplotlib`, `seaborn`

## ⚙️ How to Run Locally

### 1. Clone the Repository
```bash
git clone [https://github.com/darshanraj1909-jpg/Breast-Cancer-Prediction--KNN-Classifier.git]

