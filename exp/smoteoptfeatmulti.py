import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt

from features import calculate_COP, COP_features_foot

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from imblearn.over_sampling import SMOTE  # SMOTE for severity only
import joblib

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
                df, ds = calculate_COP(file_path)
                feats = COP_features_foot(df[23], df[24], ds)
                X.append(feats)
                y.append(label)
        label += 1

X_df = pd.DataFrame(X)
y = np.array(y)

# ---------------- Full Feature Set ----------------
all_features = list(X_df.columns)

# ---------------- Binary Features ----------------
X_bin = X_df[all_features].values
y_binary = (y != 0).astype(int)  # 0 = control, 1 = PD

# Show class distribution
print("=" * 60)
print("ORIGINAL CLASS DISTRIBUTION")
print("=" * 60)
unique_bin, counts_bin = np.unique(y_binary, return_counts=True)
print(f"\nBinary Stage:")
for u, c in zip(unique_bin, counts_bin):
    print(f"  Class {u}: {c} samples")

unique_y, counts_y = np.unique(y, return_counts=True)
print(f"\nAll Classes:")
for u, c, name in zip(unique_y, counts_y, class_names):
    print(f"  {name}: {c} samples")

# Show PD severity distribution
X_sev = X_df[all_features].values
y_sev = y[y_binary == 1]
unique_sev, counts_sev = np.unique(y_sev, return_counts=True)
print(f"\nPD Severity Classes (before SMOTE):")
for u, c in zip(unique_sev, counts_sev):
    print(f"  {class_names[u]}: {c} samples")

# ---------------- Feature Selection ----------------
print("\n" + "=" * 60)
print("SELECTING TOP FEATURES...")
print("=" * 60)

# Binary feature selection using ExtraTrees
binary_clf_fs = ExtraTreesClassifier(n_estimators=500, max_depth=10, random_state=42)
binary_clf_fs.fit(X_bin, y_binary)
importances_bin = binary_clf_fs.feature_importances_

top_n_bin = 10
binary_features = [all_features[i] for i in np.argsort(importances_bin)[-top_n_bin:][::-1]]
print("\nTop binary features:", binary_features)

# Severity feature selection (PD only) using ExtraTrees
Xs_sev = X_sev[y_binary == 1]
severity_clf_fs = ExtraTreesClassifier(n_estimators=500, max_depth=10, random_state=42)
severity_clf_fs.fit(Xs_sev, y_sev)
importances_sev = severity_clf_fs.feature_importances_

top_n_sev = 16
severity_features = [all_features[i] for i in np.argsort(importances_sev)[-top_n_sev:][::-1]]
print("Top severity features:", severity_features)

# ---------------- Two-Stage Models ----------------
binary_clf = ExtraTreesClassifier(n_estimators=200, max_depth=10, class_weight='balanced', random_state=42)
severity_clf = ExtraTreesClassifier(n_estimators=500, max_depth=10, class_weight='balanced', random_state=42)

X_bin_selected = X_df[binary_features].values
X_sev_selected = X_df[severity_features].values

# Initialize SMOTE for SEVERITY STAGE ONLY
smote_severity = SMOTE(random_state=42, k_neighbors=2)

# ---------------- Cross-Validation ----------------
print("\n" + "=" * 60)
print("CROSS-VALIDATION (SMOTE for SEVERITY ONLY)")
print("=" * 60)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
binary_preds = np.zeros(len(y))
final_preds = np.zeros(len(y), dtype=int)
all_pd_true = []
all_pd_pred = []

for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X_bin_selected, y_binary), 1):
    print(f"\nFold {fold_idx}/5...")

    # ----- Binary Stage (NO SMOTE) -----
    scaler_bin = StandardScaler()
    Xb_train = scaler_bin.fit_transform(X_bin_selected[train_idx])
    Xb_test = scaler_bin.transform(X_bin_selected[test_idx])

    binary_clf.fit(Xb_train, y_binary[train_idx])
    probs = binary_clf.predict_proba(Xb_test)[:, 1]
    bin_pred = (probs > 0.50).astype(int)
    binary_preds[test_idx] = bin_pred

    # ----- Severity Stage (WITH SMOTE) -----
    pd_train_mask = y_binary[train_idx] == 1
    pd_test_mask = bin_pred == 1

    if np.any(pd_test_mask):
        pd_train_idx = train_idx[pd_train_mask]
        pd_test_idx = test_idx[pd_test_mask]

        scaler_sev = StandardScaler()
        Xs_train = scaler_sev.fit_transform(X_sev_selected[pd_train_idx])
        Xs_test = scaler_sev.transform(X_sev_selected[pd_test_idx])

        # Apply SMOTE to training data only
        unique_train_classes = np.unique(y[pd_train_idx])
        if len(unique_train_classes) > 1 and len(Xs_train) > 2:
            try:
                Xs_train_smote, ys_train_smote = smote_severity.fit_resample(Xs_train, y[pd_train_idx])
                print(f"  Severity - Before SMOTE: {np.bincount(y[pd_train_idx])}")
                print(f"  Severity - After SMOTE:  {np.bincount(ys_train_smote)}")
                severity_clf.fit(Xs_train_smote, ys_train_smote)
            except ValueError as e:
                # Fallback if SMOTE fails (e.g., too few samples)
                print(f"  Severity - SMOTE skipped: {e}")
                severity_clf.fit(Xs_train, y[pd_train_idx])
        else:
            severity_clf.fit(Xs_train, y[pd_train_idx])

        sev_pred = severity_clf.predict(Xs_test)
        final_preds[pd_test_idx] = sev_pred

        all_pd_true.extend(y[pd_test_idx])
        all_pd_pred.extend(sev_pred)

    final_preds[test_idx[bin_pred == 0]] = 0

# ================= RESULTS =================
print("\n" + "=" * 60)
print("=== BINARY PD DETECTOR (WITHOUT SMOTE) ===")
print("=" * 60)
print(classification_report(y_binary, binary_preds, target_names=["Control", "PD"]))
ConfusionMatrixDisplay(confusion_matrix(y_binary, binary_preds),
                       display_labels=["Control", "PD"]).plot(cmap="Blues")
plt.title("Binary PD Detection Confusion Matrix")
plt.show()

print("\n" + "=" * 60)
print("=== PD SEVERITY CLASSIFIER (PD ONLY, WITH SMOTE) ===")
print("=" * 60)
all_pd_true = np.array(all_pd_true)
all_pd_pred = np.array(all_pd_pred)
pd_labels = sorted(np.unique(all_pd_true))
print(classification_report(all_pd_true, all_pd_pred, labels=pd_labels,
                            target_names=[class_names[i] for i in pd_labels],
                            zero_division=0))
ConfusionMatrixDisplay(confusion_matrix(all_pd_true, all_pd_pred, labels=pd_labels),
                       display_labels=[class_names[i] for i in pd_labels]).plot(cmap="Blues")
plt.title("PD Severity Confusion Matrix (with SMOTE)")
plt.show()

print("\n" + "=" * 60)
print("=== END-TO-END TWO-STAGE SYSTEM ===")
print("=" * 60)
print(classification_report(y, final_preds, target_names=class_names, zero_division=0))
ConfusionMatrixDisplay(confusion_matrix(y, final_preds), display_labels=class_names).plot(cmap="Blues")
plt.title("End-to-End Confusion Matrix (Severity with SMOTE)")
plt.show()

# ================= FEATURE IMPORTANCE =================
print("\n" + "=" * 60)
print("FEATURE IMPORTANCE ANALYSIS")
print("=" * 60)

# Binary (without SMOTE)
scaler_bin = StandardScaler()
Xb_full = scaler_bin.fit_transform(X_bin_selected)
binary_clf.fit(Xb_full, y_binary)
importances_bin = binary_clf.feature_importances_
plt.figure(figsize=(8,5))
plt.barh(binary_features, importances_bin, color='skyblue')
plt.xlabel("Feature Importance")
plt.title("Binary PD Detector Feature Importance")
plt.tight_layout()
plt.show()

# Severity (with SMOTE)
scaler_sev = StandardScaler()
Xs_full = scaler_sev.fit_transform(X_sev_selected[y_binary == 1])
Xs_full_smote, ys_full_smote = smote_severity.fit_resample(Xs_full, y[y_binary == 1])
severity_clf.fit(Xs_full_smote, ys_full_smote)
importances_sev = severity_clf.feature_importances_
plt.figure(figsize=(8,5))
plt.barh(severity_features, importances_sev, color='salmon')
plt.xlabel("Feature Importance")
plt.title("PD Severity Classifier Feature Importance (trained with SMOTE)")
plt.tight_layout()
plt.show()

# ================= FINAL TRAINING & SAVE =================
print("\nFinal model training on full dataset...")

scaler_bin = StandardScaler()
Xb_full = scaler_bin.fit_transform(X_bin_selected)
binary_clf.fit(Xb_full, y_binary)

scaler_sev = StandardScaler()
Xs_full = scaler_sev.fit_transform(X_sev_selected[y_binary == 1])
Xs_full_smote, ys_full_smote = smote_severity.fit_resample(Xs_full, y[y_binary == 1])
severity_clf.fit(Xs_full_smote, ys_full_smote)

joblib.dump(binary_clf, "ETFINbinary_pdsdf_model.pkl")
joblib.dump(severity_clf, "ETFINseveritysdf_pd_model_SMOTE.pkl")
joblib.dump(scaler_bin, "ETFINscaler_bisdfnary.pkl")
joblib.dump(scaler_sev, "ETFINscaler_sdfseverity_SMOTE.pkl")
joblib.dump(class_names, "ETFINclass_sdfnames.pkl")

print("✅ Models and scalers saved successfully!")
print("\n📌 Note: Binary classifier saved WITHOUT SMOTE")
print("📌 Note: Severity classifier saved WITH SMOTE")