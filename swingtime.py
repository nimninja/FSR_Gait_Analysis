import pandas as pd
import numpy as np
from scipy.signal import find_peaks
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# -----------------------------
# Feature extraction function
# -----------------------------
def compute_features(file_path, min_delay=0):
    try:
        df = pd.read_csv(file_path, sep=r"\s+", header=None)
    except:
        return None

    time = df.iloc[:, 0] * 1.0
    sensors = df.iloc[:, 1:9]  # Assuming 8 FSR sensors

    left_peaks, _ = find_peaks(sensors.iloc[:, 0], height=100, distance=50)  # L Heel
    total_strides = len(left_peaks) - 1
    if total_strides < 2:
        return None

    # Lists to store stride-based features
    stride_times = []
    swing_times = []
    peak_means = []
    peak_stds = []

    for i in range(total_strides):
        start, end = left_peaks[i], left_peaks[i + 1]
        segment_time = time[start:end]
        stride_times.append(time[left_peaks[i + 1]] - time[left_peaks[i]])

        segment_sensors = sensors.iloc[start:end]

        # Swing time per stride
        zeros = segment_sensors == 0
        swing_time_stride = []
        for col in segment_sensors.columns:
            zero_idx = segment_sensors[col][zeros[col]].index
            if len(zero_idx) > 0:
                swing_time_stride.append(time[left_peaks[i + 1]] - time[zero_idx[0]])
            else:
                swing_time_stride.append(time[left_peaks[i + 1]] - time[start])
        swing_times.append(np.mean(swing_time_stride))

        # Peak statistics
        peak_means.append(segment_sensors.max().mean())
        peak_stds.append(segment_sensors.max().std())

    # Convert lists to arrays
    stride_times = np.array(stride_times)
    swing_times = np.array(swing_times)
    peak_means = np.array(peak_means)
    peak_stds = np.array(peak_stds)

    # Features
    features = {
        'mean_swing_pct': np.mean(swing_times / stride_times) * 100,
        'std_swing_pct': np.std(swing_times / stride_times) * 100,
        'stride_count': total_strides,
        'stride_time_mean': np.mean(stride_times),
        'stride_time_std': np.std(stride_times),
        'swing_time_mean': np.mean(swing_times),
        'swing_time_std': np.std(swing_times),
        'peak_mean_mean': np.mean(peak_means),
        'peak_mean_std': np.std(peak_means),
        'peak_std_mean': np.mean(peak_stds),
        'peak_std_std': np.std(peak_stds),
        'swing_stride_cv': np.std(swing_times / stride_times) / np.mean(swing_times / stride_times)
    }

    # Left-right asymmetry features
    left_swing = sensors.iloc[:, [0,1,2,3]].max(axis=1)
    right_swing = sensors.iloc[:, [4,5,6,7]].max(axis=1)
    features['lr_swing_diff_mean'] = np.mean(np.abs(left_swing - right_swing))
    features['lr_swing_diff_std'] = np.std(np.abs(left_swing - right_swing))

    return features

# -----------------------------
# Build dataset
# -----------------------------
base_dir = "sortedgaitdata"
data = []
count_PD = 0
count_Control = 0

for group in os.listdir(base_dir):
    group_path = os.path.join(base_dir, group)
    if not os.path.isdir(group_path):
        continue

    if group == "PD":
        for hy_sub in os.listdir(group_path):
            sub_path = os.path.join(group_path, hy_sub)
            for file in os.listdir(sub_path):
                if file.endswith(".txt"):
                    file_path = os.path.join(sub_path, file)
                    features = compute_features(file_path)
                    if features:
                        features['label'] = 1
                        data.append(features)
                        count_PD += 1
    else:
        for file in os.listdir(group_path):
            if file.endswith(".txt"):
                file_path = os.path.join(group_path, file)
                features = compute_features(file_path)
                if features:
                    features['label'] = 0
                    data.append(features)
                    count_Control += 1

print(f"Number of PD files: {count_PD}")
print(f"Number of Control files: {count_Control}")

df = pd.DataFrame(data)

# -----------------------------
# Split features and labels
# -----------------------------
feature_cols = [c for c in df.columns if c != 'label']
X = df[feature_cols]
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# -----------------------------
# Random Forest Classifier
# -----------------------------
clf = RandomForestClassifier(
    n_estimators=500,
    max_depth=None,
    min_samples_split=4,
    min_samples_leaf=2,
    max_features='sqrt',
    class_weight='balanced',  # handles imbalance
    random_state=42
)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

# -----------------------------
# Evaluation
# -----------------------------
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

# Feature importance
importances = pd.Series(clf.feature_importances_, index=feature_cols).sort_values(ascending=False)
print("\nTop 10 Important Features:")
print(importances.head(10))
