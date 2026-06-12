import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve

df = pd.read_csv('cancer.csv')

print("Initial Data Shape:", df.shape)

# Drop unnecessary columns (usually 'id' and empty columns like 'Unnamed: 32' in this dataset)
cols_to_drop = ['id', 'Unnamed: 32']
df.drop(columns=[col for col in cols_to_drop if col in df.columns], inplace=True)


numeric_cols = df.select_dtypes(include=[np.number]).columns

for col in numeric_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]

print("Data Shape after Outlier Removal:", df.shape)

encoder = LabelEncoder()
if 'diagnosis' in df.columns:
    df['diagnosis'] = encoder.fit_transform(df['diagnosis']) # M=1, B=0


X = df.drop('diagnosis', axis=1)
y = df['diagnosis']


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# 5. Build KNN model and compare test accuracies for k=3, 5, 7 [cite: 53]
k_values = [3, 5, 7]
best_k = 3
best_acc = 0
best_knn_model = None

print("\n--- KNN Accuracies ---")
for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    acc = knn.score(X_test, y_test)
    print(f"Accuracy for k={k}: {acc:.4f}")

    if acc > best_acc:
        best_acc = acc
        best_k = k
        best_knn_model = knn

print(f"\nBest KNN Model is with k={best_k}")

# 6. Plot confusion matrix with test dataset [cite: 53]
y_pred_knn = best_knn_model.predict(X_test)
cm_knn = confusion_matrix(y_test, y_pred_knn)

plt.figure(figsize=(6, 4))
sns.heatmap(cm_knn, annot=True, fmt='d', cmap='Blues',
            xticklabels=encoder.classes_, yticklabels=encoder.classes_)
plt.title(f'KNN Confusion Matrix (k={best_k})')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.show()

# 7. Generate detailed classification report with AUC ROC
print("\n--- KNN Classification Report ---")
print(classification_report(y_test, y_pred_knn, target_names=encoder.classes_))

# Get prediction probabilities for ROC curve
y_probs_knn = best_knn_model.predict_proba(X_test)[:, 1]
auc_knn = roc_auc_score(y_test, y_probs_knn)
print(f"KNN AUC-ROC Score: {auc_knn:.4f}")

# Plot ROC Curve
fpr_knn, tpr_knn, _ = roc_curve(y_test, y_probs_knn)
plt.figure(figsize=(7, 5))
plt.plot(fpr_knn, tpr_knn, color='blue', label=f'KNN (AUC = {auc_knn:.4f})')
plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
plt.title('Receiver Operating Characteristic (ROC) Curve - KNN')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend()
plt.show()
