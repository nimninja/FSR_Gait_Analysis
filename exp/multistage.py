import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt

from features import calculate_COP, COP_features_foot

from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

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

# ---------------- Feature Sets ----------------
all_features = [
    "mean_y",
    "std_x",
    "std_y",
    "range_x",
    "range_y",
    "rms_x",
    "rms_y",
    "path_length",
    "mean_velocity",
    "std_velocity",
    "max_velocity",
    "jerk_mean",
    "jerk_std"
]

# Binary features (subset of all)
binary_features = [
    "mean_y",
    "std_x",
    "std_y",
    "range_x",
    "range_y",
    "rms_x",
    "rms_y",
    "path_length",
    "mean_velocity",
    "std_velocity",
    "max_velocity",
    "jerk_std"
]

# Severity features (subset of all)
severity_features = [
    "mean_y",
    "std_x",
    "std_y",
    "range_x",
    "rms_y",
    "path_length",
    "mean_velocity",
    "std_velocity",
    "max_velocity",
    "jerk_mean",
    "jerk_std"
]

X_bin = X_df[binary_features].values
X_sev = X_df[severity_features].values
y_binary = (y != 0).astype(int)  # 0 = control, 1 = PD

# ---------------- Models ----------------
binary_clf = ExtraTreesClassifier(
    n_estimators=200,
    max_depth=10,
    class_weight={0: 1.0, 1: 1.0},
    random_state=42
)

severity_clf = RandomForestClassifier(
    n_estimators=500,
    max_depth=10,
    class_weight='balanced',
    random_state=42
)

# ---------------- Cross-Validation ----------------
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
binary_preds = np.zeros(len(y))
final_preds = np.zeros(len(y), dtype=int)

all_pd_true = []
all_pd_pred = []

for train_idx, test_idx in skf.split(X_bin, y_binary):

    # ===== Binary Stage =====
    scaler_bin = StandardScaler()
    Xb_train = scaler_bin.fit_transform(X_bin[train_idx])
    Xb_test = scaler_bin.transform(X_bin[test_idx])

    binary_clf.fit(Xb_train, y_binary[train_idx])
    probs = binary_clf.predict_proba(Xb_test)[:, 1]
    bin_pred = (probs > 0.50).astype(int)

    binary_preds[test_idx] = bin_pred

    # ===== Severity Stage (PD only) =====
    pd_train_mask = y_binary[train_idx] == 1
    pd_test_mask = bin_pred == 1

    if np.any(pd_test_mask):
        pd_train_idx = train_idx[pd_train_mask]
        pd_test_idx = test_idx[pd_test_mask]

        scaler_sev = StandardScaler()
        Xs_train = scaler_sev.fit_transform(X_sev[pd_train_idx])
        Xs_test = scaler_sev.transform(X_sev[pd_test_idx])

        severity_clf.fit(Xs_train, y[pd_train_idx])
        sev_pred = severity_clf.predict(Xs_test)
        final_preds[pd_test_idx] = sev_pred

        # Collect for severity metrics
        all_pd_true.extend(y[pd_test_idx])
        all_pd_pred.extend(sev_pred)

    # Controls remain 0
    final_preds[test_idx[bin_pred == 0]] = 0

# ================= RESULTS =================

# ---- Binary Model ----
print("\n=== BINARY PD DETECTOR ===\n")
print(classification_report(
    y_binary,
    binary_preds,
    target_names=["Control", "PD"]
))

cm_bin = confusion_matrix(y_binary, binary_preds)
ConfusionMatrixDisplay(cm_bin, display_labels=["Control", "PD"]).plot(cmap="Blues")
plt.title("Binary PD Detection Confusion Matrix")
plt.show()

# ---- Severity Model (PD only) ----
all_pd_true = np.array(all_pd_true)
all_pd_pred = np.array(all_pd_pred)
pd_labels = sorted(np.unique(all_pd_true))

print("\n=== PD SEVERITY CLASSIFIER (PD ONLY) ===\n")
print(classification_report(
    all_pd_true,
    all_pd_pred,
    labels=pd_labels,
    target_names=[class_names[i] for i in pd_labels]
))

cm_sev = confusion_matrix(all_pd_true, all_pd_pred, labels=pd_labels)
ConfusionMatrixDisplay(
    cm_sev,
    display_labels=[class_names[i] for i in pd_labels]
).plot(cmap="Blues")
plt.title("PD Severity Confusion Matrix")
plt.show()

# ---- End-to-End System ----
print("\n=== END-TO-END TWO-STAGE SYSTEM ===\n")
print(classification_report(
    y,
    final_preds,
    target_names=class_names
))

cm_final = confusion_matrix(y, final_preds)
ConfusionMatrixDisplay(cm_final, display_labels=class_names).plot(cmap="Blues")
plt.title("End-to-End Confusion Matrix")
plt.show()

# ================= FEATURE IMPORTANCE =================
# Fit on full dataset for interpretability

# Binary model importance
scaler_bin = StandardScaler()
Xb_full = scaler_bin.fit_transform(X_bin)
binary_clf.fit(Xb_full, y_binary)
importances_bin = binary_clf.feature_importances_

plt.figure(figsize=(8,5))
plt.barh(binary_features, importances_bin, color='skyblue')
plt.xlabel("Feature Importance")
plt.title("Binary PD Detector Feature Importance")
plt.tight_layout()
plt.show()

# Severity model importance
scaler_sev = StandardScaler()
Xs_full = scaler_sev.fit_transform(X_sev[y_binary==1])
severity_clf.fit(Xs_full, y[y_binary==1])
importances_sev = severity_clf.feature_importances_

plt.figure(figsize=(8,5))
plt.barh(severity_features, importances_sev, color='salmon')
plt.xlabel("Feature Importance")
plt.title("PD Severity Classifier Feature Importance")
plt.tight_layout()
plt.show()
"""
import joblib

# ===== FINAL TRAINING FOR DEPLOYMENT =====
scaler_bin = StandardScaler()
Xb_full = scaler_bin.fit_transform(X_bin)
binary_clf.fit(Xb_full, y_binary)

scaler_sev = StandardScaler()
Xs_full = scaler_sev.fit_transform(X_sev[y_binary == 1])
severity_clf.fit(Xs_full, y[y_binary == 1])

# ===== SAVE =====
joblib.dump(binary_clf, "binary_pd_model.pkl")
joblib.dump(severity_clf, "severity_pd_model.pkl")
joblib.dump(scaler_bin, "scaler_binary.pkl")
joblib.dump(scaler_sev, "scaler_severity.pkl")
joblib.dump(class_names, "class_names.pkl")

print("✅ Models and scalers saved")
"""
