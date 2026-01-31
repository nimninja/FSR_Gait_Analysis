import numpy as np
import os
import matplotlib.pyplot as plt
import pandas as pd
from copscratch import calculate_COP, COP_features_foot
from scipy.signal import savgol_filter, find_peaks

# ---------------- ML Imports ----------------
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict,cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay


# ---------------- Paths ----------------
BASE_DIR = r"C:\Users\nimay\FSR_Gait_Analysis\sortedgaitdata"

# ---------------- Collect Features ----------------
X = []
y = []
class_names = []
label = 0

for folder in os.listdir(BASE_DIR):
    folder_path = os.path.join(BASE_DIR, folder)
    if os.path.isdir(folder_path):
        class_names.append(folder)
        for file in os.listdir(folder_path):
            if file.endswith(".txt"):
                file_path = os.path.join(folder_path, file)
                df,_ = calculate_COP(file_path)
                cop_x = df[23]
                cop_y = df[24]
                cop_x = savgol_filter(cop_x, 11, 3)
                cop_y = savgol_filter(cop_y, 11, 3)

                fs = 100
                vx = np.diff(cop_x) * fs
                vy = np.diff(cop_y) * fs
                speed = np.sqrt(vx ** 2 + vy ** 2)
                print(speed)
                F_L = df[17]  # column 18
                F_R = df[18]  # column 19
                total_force = F_L + F_R

                peaks, _ = find_peaks(total_force, distance=0.8 * fs)

                #time = df[0]  # Column 1: time (seconds)

                """

                plt.figure(figsize=(12, 5))

                # Plot total force
                plt.plot(time, total_force, label="Total Vertical Force", color="black")

                # Plot detected peaks
                plt.plot(time[peaks], total_force[peaks],
                         "ro", label="Detected Peaks")

                plt.xlabel("Time (s)")
                plt.ylabel("Force (N)")
                plt.title(f"Stride Peak Detection: {file}")
                plt.legend()
                plt.grid(True)

                plt.show()
                """
                features = {}

                features["cop_x_std"] = np.std(cop_x)
                features["cop_y_std"] = np.std(cop_y)
                features["cop_path_per_sec"] = np.sum(
                    np.sqrt(np.diff(cop_x) ** 2 + np.diff(cop_y) ** 2)
                ) / (len(cop_x) / fs)

                features["cop_speed_mean"] = np.mean(speed)
                features["cop_speed_cv"] = np.std(speed) / np.mean(speed)

                stride_paths = []
                stride_speeds = []

                for i in range(len(peaks) - 1):
                    s, e = peaks[i], peaks[i + 1]
                    dx = np.diff(cop_x[s:e])
                    dy = np.diff(cop_y[s:e])
                    stride_paths.append(np.sum(np.sqrt(dx ** 2 + dy ** 2)))
                    stride_speeds.append(np.mean(speed[s:e - 1]))

                #features["stride_path_mean"] = np.mean(stride_paths)
                #features["stride_path_cv"] = np.std(stride_paths) / np.mean(stride_paths)
                #features["stride_speed_cv"] = np.std(stride_speeds) / np.mean(stride_speeds)

                threshold = 20

                double_support = (F_L > threshold) & (F_R > threshold)

                features["double_support_ratio"] = np.mean(double_support)
                features["cop_speed_double_support"] = np.mean(speed[double_support[:-1]])
                features["stride_time_cv"] = np.std(np.diff(peaks)) / np.mean(np.diff(peaks))

                X.append(list(features.values()))
                y.append(label)

        label += 1


X = np.array(X)
y = np.array(y)

print("Feature matrix shape:", X.shape)
print("Labels shape:", y.shape)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

clf = RandomForestClassifier(
    n_estimators=1000,
    max_depth=None,
    random_state=42,
    class_weight="balanced"
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

y_pred = cross_val_predict(clf, X_scaled, y, cv=cv)

print(classification_report(y, y_pred, target_names=class_names))

cm = confusion_matrix(y, y_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
disp.plot(cmap="Blues")
plt.title("Gait Classification Confusion Matrix")
plt.show()

clf.fit(X_scaled, y)
importances = clf.feature_importances_

for name, imp in zip(features.keys(), importances):
    print(f"{name}: {imp:.3f}")
