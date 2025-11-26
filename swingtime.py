import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
import os

def compute_swing_pct(file_path, min_delay=0):
    try:
        df = pd.read_csv(file_path, sep=r"\s+", header=None)
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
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
            swing_time_pct_list.append(swing_pct)  # No filter

    if len(swing_time_pct_list) == 0:
        return None

    mean_swing_pct = np.mean(swing_time_pct_list) * 100
    return mean_swing_pct


# Loop through all files
base_dir = "sortedgaitdata"
results = {}

for group in os.listdir(base_dir):
    group_path = os.path.join(base_dir, group)
    if not os.path.isdir(group_path):
        continue

    results[group] = []

    # For PD, loop through HY subfolders
    if group == "PD":
        for hy_sub in os.listdir(group_path):
            sub_path = os.path.join(group_path, hy_sub)
            for file in os.listdir(sub_path):
                if file.endswith(".txt"):
                    file_path = os.path.join(sub_path, file)
                    mean_swing = compute_swing_pct(file_path)
                    if mean_swing is not None:
                        results[group].append(mean_swing)
    else:
        # Control folder
        for file in os.listdir(group_path):
            if file.endswith(".txt"):
                file_path = os.path.join(group_path, file)
                mean_swing = compute_swing_pct(file_path)
                if mean_swing is not None:
                    results[group].append(mean_swing)

# Boxplot
plt.figure(figsize=(8, 6))
data_to_plot = [results[group] for group in results if results[group]]
labels = [group for group in results if results[group]]
plt.boxplot(data_to_plot, labels=labels)
plt.ylabel("Average Swing Time (%)")
plt.title("Swing Time % Distribution by Group (Boxplot)")
plt.show()

# Bar graph with mean ± std
means = [np.mean(results[group]) for group in results if results[group]]
stds = [np.std(results[group]) for group in results if results[group]]

plt.figure(figsize=(8, 6))
plt.bar(labels, means, yerr=stds, capsize=5, color=['skyblue', 'salmon'])
plt.ylabel("Average Swing Time (%)")
plt.title("Swing Time % per Group (Mean ± SD)")
plt.show()
