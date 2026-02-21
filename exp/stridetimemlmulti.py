import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import joblib


# ================= STRIDE FEATURE EXTRACTION =================

DEFAULT_TIME_COL = 0
DEFAULT_SUM_LEFT_COL = 17
DEFAULT_SUM_RIGHT_COL = 18
DEFAULT_FS = 100
N_MID_CYCLES = 10


def _detect_heel_strikes(force, fs, min_cycle_samples):
    if min_cycle_samples is None:
        min_cycle_samples = int(0.35 * fs)

    if np.any(force > 0):
        threshold = np.percentile(force[force > 0], 10)
        threshold = max(threshold, 0.05 * np.max(force))
    else:
        threshold = 1.0

    stance = (force >= threshold).astype(float)
    diff = np.diff(stance, prepend=0)
    strikes = np.where(diff > 0.5)[0]

    if len(strikes) == 0:
        return strikes

    kept = [strikes[0]]
    for i in range(1, len(strikes)):
        if strikes[i] - kept[-1] >= min_cycle_samples:
            kept.append(strikes[i])

    return np.array(kept)


def get_stride_features(sensor_df, fs=DEFAULT_FS):

    df = sensor_df.copy()
    df = df.apply(pd.to_numeric, errors="coerce").fillna(0)

    t_arr = df[DEFAULT_TIME_COL].values
    sum_left = df[DEFAULT_SUM_LEFT_COL].values
    sum_right = df[DEFAULT_SUM_RIGHT_COL].values

    min_stride_samples = int(0.35 * fs)

    strikes_left = _detect_heel_strikes(sum_left, fs, min_stride_samples)
    strikes_right = _detect_heel_strikes(sum_right, fs, min_stride_samples)

    if len(strikes_left) < 2:
        strikes_left = _detect_heel_strikes(sum_left, fs, None)
    if len(strikes_right) < 2:
        strikes_right = _detect_heel_strikes(sum_right, fs, None)

    if len(strikes_left) < 2 or len(strikes_right) < 2:
        return None

    stride_times_right = np.diff(t_arr[strikes_right])
    stride_times_left = np.diff(t_arr[strikes_left])
    stride_times = np.concatenate([stride_times_right, stride_times_left])

    mean_stride_t = float(np.mean(stride_times))
    median_stride_t = float(np.median(stride_times))
    std_stride_t = float(np.std(stride_times))
    eps = 1e-6
    cv_stride_t = std_stride_t / (mean_stride_t + eps)
    cadence = 60.0 * 2.0 / (mean_stride_t + eps)

    n_cycles = len(stride_times)
    n_mid_cycles = min(N_MID_CYCLES, n_cycles)

    return {
        "mean_stride_t": mean_stride_t,
        "median_stride_t": median_stride_t,
        "std_stride_t": std_stride_t,
        "cv_stride_t": cv_stride_t,
        "cadence": cadence,
        "n_cycles": n_cycles,
        "n_mid_cycles": n_mid_cycles,
    }


# ================= LOAD DATA =================

BASE_DIR = r"C:\Users\nimay\FSR_Gait_Analysis\sortedgaitdata"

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

                try:
                    df = pd.read_csv(file_path, sep="\t", header=None)
                except:
                    df = pd.read_csv(file_path, sep=r"\s+", header=None)

                df = df.apply(pd.to_numeric, errors="coerce").fillna(0)

                feats = get_stride_features(df)

                if feats is None:
                    continue

                X.append(feats)
                y.append(label)

        label += 1


X_df = pd.DataFrame(X)
y = np.array(y)

# ================= FEATURE SET =================

all_features = [
    "mean_stride_t",
    "median_stride_t",
    "std_stride_t",
    "cv_stride_t",
    "cadence",
    "n_cycles",
    "n_mid_cycles",
]

binary_features = all_features
severity_features = all_features

X_bin = X_df[binary_features].values
X_sev = X_df[severity_features].values
y_binary = (y != 0).astype(int)


# ================= MODELS =================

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


# ================= CROSS VALIDATION =================

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

binary_preds = np.zeros(len(y))
final_preds = np.zeros(len(y), dtype=int)

all_pd_true = []
all_pd_pred = []

for train_idx, test_idx in skf.split(X_bin, y_binary):

    # ----- Binary Stage -----
    scaler_bin = StandardScaler()
    Xb_train = scaler_bin.fit_transform(X_bin[train_idx])
    Xb_test = scaler_bin.transform(X_bin[test_idx])

    binary_clf.fit(Xb_train, y_binary[train_idx])
    probs = binary_clf.predict_proba(Xb_test)[:, 1]
    bin_pred = (probs > 0.50).astype(int)

    binary_preds[test_idx] = bin_pred

    # ----- Severity Stage -----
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

        all_pd_true.extend(y[pd_test_idx])
        all_pd_pred.extend(sev_pred)

    final_preds[test_idx[bin_pred == 0]] = 0


# ================= RESULTS =================

print("\n=== BINARY PD DETECTOR ===\n")
print(classification_report(y_binary, binary_preds, target_names=["Control", "PD"]))

cm_bin = confusion_matrix(y_binary, binary_preds)
ConfusionMatrixDisplay(cm_bin, display_labels=["Control", "PD"]).plot(cmap="Blues")
plt.title("Binary PD Detection Confusion Matrix")
plt.show()

print("\n=== END-TO-END TWO-STAGE SYSTEM ===\n")
print(classification_report(y, final_preds, target_names=class_names))

cm_final = confusion_matrix(y, final_preds)
ConfusionMatrixDisplay(cm_final, display_labels=class_names).plot(cmap="Blues")
plt.title("End-to-End Confusion Matrix")
plt.show()


# ================= FEATURE IMPORTANCE =================

scaler_bin = StandardScaler()
Xb_full = scaler_bin.fit_transform(X_bin)
binary_clf.fit(Xb_full, y_binary)

plt.figure(figsize=(8,5))
plt.barh(binary_features, binary_clf.feature_importances_)
plt.title("Binary Feature Importance")
plt.tight_layout()
plt.show()


# ================= SAVE MODELS =================

scaler_bin = StandardScaler()
Xb_full = scaler_bin.fit_transform(X_bin)
binary_clf.fit(Xb_full, y_binary)

scaler_sev = StandardScaler()
Xs_full = scaler_sev.fit_transform(X_sev[y_binary == 1])
severity_clf.fit(Xs_full, y[y_binary == 1])

joblib.dump(binary_clf, "binary_pd_model.pkl")
joblib.dump(severity_clf, "severity_pd_model.pkl")
joblib.dump(scaler_bin, "scaler_binary.pkl")
joblib.dump(scaler_sev, "scaler_severity.pkl")
joblib.dump(class_names, "class_names.pkl")

print("✅ Models and scalers saved")