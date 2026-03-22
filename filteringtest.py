import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt

# -----------------------------
# FILE PATHS
# -----------------------------
INPUT  = r"C:\Users\nimay\FSR_Gait_Analysis\gait_raw_20260217_174716.txt"
INPUT2 = r"C:\Users\nimay\FSR_Gait_Analysis\sortedgaitdata\Control\JuCo01_01.txt"
OUTPUT = r"C:\Users\nimay\FSR_Gait_Analysis\gait_raw_20260217_174716Filtered.txt"

# -----------------------------
# FILTER PARAMETERS (UPDATED)
# -----------------------------
CUTOFF_HZ = 10.0   # 🔥 bumped from 8 → 10 (better for gait peaks)
SAMPLE_HZ = 100.0
FILTER_ORDER = 3   # 🔥 reduced from 6 → 3 (avoids over-smoothing)

# -----------------------------
# FILTER FUNCTION (NEW)
# -----------------------------
def lowpass_filter(data, cutoff=CUTOFF_HZ, fs=SAMPLE_HZ, order=FILTER_ORDER):
    sos = butter(order, cutoff, btype="low", fs=fs, output="sos")
    return sosfiltfilt(sos, data)

# -----------------------------
# LOAD FIRST FILE
# -----------------------------
data    = np.loadtxt(INPUT, delimiter="\t")
time    = data[:, 0]
sensors = data[:, 1:17]  # 16 sensors
original_sensors = sensors.copy()

# -----------------------------
# LOAD SECOND FILE (RAW, no filtering)
# -----------------------------
data2    = np.loadtxt(INPUT2, delimiter="\t")
time2    = data2[:, 0]
sensors2 = data2[:, 1:17]

# -----------------------------
# FILTER FIRST FILE (IMPROVED)
# -----------------------------
for ch in range(sensors.shape[1]):
    sensors[:, ch] = lowpass_filter(sensors[:, ch])

sensors = np.maximum(sensors, 0)

# -----------------------------
# RECALCULATE LEFT/RIGHT FOOT SUMS
# -----------------------------
left_sum  = np.sum(sensors[:, :8], axis=1)
right_sum = np.sum(sensors[:, 8:], axis=1)

# -----------------------------
# SAVE FILTERED DATA
# -----------------------------
np.savetxt(
    OUTPUT,
    np.column_stack([time, sensors, left_sum, right_sum]),
    delimiter="\t",
    fmt="%.6f"
)
print(f"done → {OUTPUT}")

# -----------------------------
# PLOTTING: SINGLE SENSOR
# -----------------------------
N = 1000
channel = 15

plt.figure(figsize=(16, 5))

plt.subplot(1, 3, 1)
plt.plot(time[:N], original_sensors[:N, channel])
plt.title("File 1 - Original")

plt.subplot(1, 3, 2)
plt.plot(time2[:N], sensors2[:N, channel])
plt.title("File 2 - Raw")

plt.subplot(1, 3, 3)
plt.plot(time[:N], sensors[:N, channel])
plt.title("File 1 - Filtered")

plt.tight_layout()
plt.show()

# -----------------------------
# ALL SENSORS
# -----------------------------
plt.figure(figsize=(15, 10))
for ch in range(16):
    plt.subplot(4, 4, ch + 1)
    plt.plot(time[:N], original_sensors[:N, ch], alpha=0.5)
    plt.plot(time[:N], sensors[:N, ch], linewidth=1.5)
    plt.title(f"Sensor {ch}")
    plt.xticks([])
    plt.yticks([])
plt.tight_layout()
plt.show()
# -----------------------------
# LEFT vs RIGHT (FILTERED vs ORIGINAL)
# -----------------------------
# Raw sums (original signals)
left_sum_raw  = np.sum(original_sensors[:, :8], axis=1)
right_sum_raw = np.sum(original_sensors[:, 8:], axis=1)

plt.figure(figsize=(12, 8))

# ---- Subplot 1: FILTERED ----
plt.subplot(2, 1, 1)
plt.plot(time[:N], left_sum[:N], label="Left (Filtered)")
plt.plot(time[:N], right_sum[:N], label="Right (Filtered)")
plt.title("Filtered Left vs Right Force")
plt.ylabel("Force")
plt.legend()

# ---- Subplot 2: ORIGINAL ----
plt.subplot(2, 1, 2)
plt.plot(time[:N], left_sum_raw[:N], label="Left (Raw)", alpha=0.7)
plt.plot(time[:N], right_sum_raw[:N], label="Right (Raw)", alpha=0.7)
plt.title("Original Left vs Right Force")
plt.xlabel("Time")
plt.ylabel("Force")
plt.legend()

plt.tight_layout()
plt.show()

left_sum_raw = np.sum(original_sensors[:, :8], axis=1)
left_sum_alt = lowpass_filter(left_sum_raw)

plt.plot(left_sum, label="Filter → Sum")
plt.plot(left_sum_alt, label="Sum → Filter")
plt.legend()
plt.show()