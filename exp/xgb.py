import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt

from features import calculate_COP, COP_features_foot

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from xgboost import XGBClassifier

# ---------------- Paths ----------------
BASE_DIR = r"C:\Users\nimay\FSR_Gait_Analysis\sortedgaitdata"

# ---------------- Load Dataset ----------------
X = []
y = []
class_names = []
label = 0

for folder in sorted(os.listdir(BASE_DIR)):
    folder_path = os.path.join(BASE_DIR, folder)
    if os.path.isdir(folder_path):
        class_names.append(folder)
        for file in os.listdir(folder_path):
            if file.endswith(".txt"):
                file_path = os.path.join(folder_path, file)
                df, _ = calculate_COP(file_path)
                feats = COP_features_foot(df[23], df[24])
                X.append(feats)
                y.append(label)
        label += 1

X_df = pd.DataFrame(X)
y = np.array(y)

# ---------------- Feature Selection ----------------
features = [
    # Position - X
    "x_mean",
    "x_std",
    "x_max",

    # Position - Y
    "y_mean",
    "y_std",
    "y_min",
    "y_max",
    "y_range",
    "y_rms",

    # Velocity (magnitude)
    "velocity_mean",
    "velocity_std",
    "velocity_max",

    # Acceleration (magnitude)
    "acceleration_mean",
    "acceleration_std",
    "acceleration_min",
    "acceleration_max",

    # Jerk (magnitude)
    "jerk_std",
    "jerk_min",
    "jerk_max",
]

X_full = X_df[features].values

# ---------------- Model ----------------
clf = XGBClassifier(
    n_estimators=1000,
    max_depth=20,
    learning_rate=0.2,
    objective='multi:softmax',
    num_class=len(class_names),
    random_state=42,
    use_label_encoder=False,
    eval_metric='mlogloss'
)

# ---------------- Cross-Validation ----------------
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
y_preds = np.zeros(len(y), dtype=int)

for train_idx, test_idx in skf.split(X_full, y):
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_full[train_idx])
    X_test = scaler.transform(X_full[test_idx])

    clf.fit(X_train, y[train_idx])
    y_preds[test_idx] = clf.predict(X_test)

# ================= RESULTS =================

# ---- Classification Report ----
print("\n=== MULTI-CLASS PD CLASSIFIER ===\n")
print(classification_report(y, y_preds, target_names=class_names))

# ---- Confusion Matrix ----
cm = confusion_matrix(y, y_preds)
ConfusionMatrixDisplay(cm, display_labels=class_names).plot(cmap="Blues")
plt.title("Multi-Class PD Confusion Matrix")
plt.show()

# ---- Feature Importance ----
importances = clf.feature_importances_

plt.figure(figsize=(10,5))
plt.barh(features, importances, color='skyblue')
plt.xlabel("Feature Importance")
plt.title("XGBoost Feature Importance")
plt.tight_layout()
plt.show()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_full)

clf.fit(X_scaled, y)
"""
import joblib

joblib.dump(clf, "pd_multiclass_xgb.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(class_names, "class_namesxgb.pkl")
"""

