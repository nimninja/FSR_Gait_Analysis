import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks


def swing_time_pct(file_path, min_delay=0.5):
    try:
        df = pd.read_csv(file_path, sep=r"\s+", header=None)
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return None, None, None, None, None, None

    time = df.iloc[:, 0] * 1.0
    L1 = df.iloc[:, 1]  # Left Heel
    L8 = df.iloc[:, 8]  # Left Toe
    R1 = df.iloc[:, 9]  # Right Heel
    R8 = df.iloc[:, 16]  # Right Toe

    # Detect heel strikes
    left_peaks, _ = find_peaks(L1, height=100, distance=50)
    right_peaks, _ = find_peaks(R1, height=100, distance=50)

    total_strides = min(len(left_peaks), len(right_peaks)) - 1
    if total_strides < 2:
        return None, None, None, None, None, None

    swing_time_pct_list = []
    left_peak_forces = []
    right_peak_forces = []
    stride_times = []
    discarded_strides = 0

    for i in range(total_strides):
        # Left stride
        start, end = left_peaks[i], left_peaks[i + 1]
        segment_time = time[start:end]
        segment_L8 = L8.iloc[start:end]
        segment_L1 = L1.iloc[start:end]

        stride_time = time[left_peaks[i + 1]] - time[left_peaks[i]]
        stride_times.append(stride_time)

        valid_mask = segment_time >= (time[left_peaks[i]] + min_delay)
        valid_segment_indices = segment_time[valid_mask].index

        toe_off_candidates = []
        for idx in valid_segment_indices:
            if L8.iloc[idx] == 0:
                toe_off_candidates.append(idx)

        if toe_off_candidates:
            toe_off_idx = toe_off_candidates[0]
            swing_time = time[left_peaks[i + 1]] - time[toe_off_idx]
            swing_pct = swing_time / stride_time
            if 0.33 <= swing_pct <= 0.46:
                swing_time_pct_list.append(swing_pct)
            else:
                discarded_strides += 1
        else:
            discarded_strides += 1

        left_peak_forces.append(np.max(segment_L1))

        # Right stride
        start_r, end_r = right_peaks[i], right_peaks[i + 1]
        segment_R1 = R1.iloc[start_r:end_r]
        right_peak_forces.append(np.max(segment_R1))

    if len(swing_time_pct_list) < 3 or len(stride_times) < 3:
        return None, None, None, None, None, None

    swing_pct_array = np.array(swing_time_pct_list) * 100
    mean_swing = np.mean(swing_pct_array)
    cv_swing = (np.std(swing_pct_array) / mean_swing) * 100

    left_peak_forces = np.array(left_peak_forces)
    force_variability = (np.std(left_peak_forces) / np.mean(left_peak_forces)) * 100

    left_mean = np.mean(left_peak_forces)
    right_mean = np.mean(np.array(right_peak_forces))
    asymmetry_index = np.abs(left_mean - right_mean) / (0.5 * (left_mean + right_mean)) * 100

    mean_stride_time = np.mean(stride_times)

    return cv_swing, mean_swing, force_variability, asymmetry_index, mean_stride_time, discarded_strides


# === Loop through folder structure ===
base_path = r"C:\Users\nimay\FSR_Gait_Analysis\sortedgaitdata"
data = []

for label in ["Control", "PD"]:
    label_path = os.path.join(base_path, label)
    if label == "PD":
        for subfolder in os.listdir(label_path):
            sub_path = os.path.join(label_path, subfolder)
            if os.path.isdir(sub_path):
                for file in os.listdir(sub_path):
                    if file.endswith(".txt"):
                        file_path = os.path.join(sub_path, file)
                        cv, mean, fv, ai, stride, disc = swing_time_pct(file_path)
                        if cv is not None:
                            data.append([cv, mean, fv, ai, stride, disc, "PD"])
    else:
        for file in os.listdir(label_path):
            if file.endswith(".txt"):
                file_path = os.path.join(label_path, file)
                cv, mean, fv, ai, stride, disc = swing_time_pct(file_path)
                if cv is not None:
                    data.append([cv, mean, fv, ai, stride, disc, "Control"])

# === Convert to DataFrame ===
results = pd.DataFrame(data, columns=[
    "CVSwing%", "MeanSwing%", "ForceVariability%", "AsymmetryIndex%", "MeanStrideTime(s)", "DiscardedStrides", "Label"
])
print(results.head())

# === Visualization: X = Discarded Strides, Marker size = Mean Swing % ===
plt.figure(figsize=(10, 6))
for label in ["Control", "PD"]:
    subset = results[results["Label"] == label]
    plt.scatter(subset["DiscardedStrides"], subset["CVSwing%"],
                s=subset["MeanSwing%"] * 2,  # marker size now mean swing %
                alpha=0.7,
                label=label)

plt.xlabel("Number of Discarded Strides")
plt.ylabel("CV of Swing (%)")
plt.title("Gait Variability: Control vs PD (X = Discarded Strides, Marker size = Mean Swing %)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
