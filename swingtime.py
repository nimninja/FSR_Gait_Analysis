import pandas as pd
import numpy as np
from scipy.signal import find_peaks
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Feature extraction function
def compute_features(file_path, min_delay=0):
    try:
        df = pd.read_csv(file_path, sep=r"\s+", header=None)
    except:
        return None

    time = df.iloc[:, 0] * 1.0
    L1 = df.iloc[:, 1]  # Left Heel
    L8 = df.iloc[:, 8]  # Left Toe

    left_peaks, _ = find_peaks(L1, height=100, distance=50)
    total_strides = len(left_peaks) - 1
    if total_strides < 2:
        return None

    swing_time_pct_list = []

    for i in range(total_strides):
        start, end = left_peaks[i], left_peaks[i + 1]
        segment_time = time[start:end]
        segment_L8 = L8.iloc[start:end]
        stride_time = time[left_peaks[i + 1]] - time[left_peaks[i]]

        valid_mask = segment_time >= (time[left_peaks[i]] + min_delay)
        zeros = segment_L8[valid_mask & (segment_L8 == 0)].index.tolist()

        if zeros:
            zero_idx = zeros[0]
            swing_time = time[left_peaks[i + 1]] - time[zero_idx]
            swing_pct = swing_time / stride_time
            swing_time_pct_list.append(swing_pct)

    if len(swing_time_pct_list) == 0:
        return None

    features = {
        'mean_swing_pct': np.mean(swing_time_pct_list) * 100,
        'std_swing_pct': np.std(swing_time_pct_list) * 100,
        'stride_count': total_strides
    }
    return features


# Build dataset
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
                        features['label'] = 1  # PD
                        data.append(features)
                        count_PD += 1
    else:
        for file in os.listdir(group_path):
            if file.endswith(".txt"):
                file_path = os.path.join(group_path, file)
                features = compute_features(file_path)
                if features:
                    features['label'] = 0  # Control
                    data.append(features)
                    count_Control += 1

print(f"Number of PD files: {count_PD}")
print(f"Number of Control files: {count_Control}")

df = pd.DataFrame(data)

# Split features and labels
X = df[['mean_swing_pct', 'std_swing_pct', 'stride_count']]
y = df['label']

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Random Forest Classifier
clf = RandomForestClassifier(
    n_estimators=400,
    max_depth=None,
    min_samples_split=4,
    min_samples_leaf=2,
    max_features='sqrt',
    random_state=42
)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))
