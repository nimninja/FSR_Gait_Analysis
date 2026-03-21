import numpy as np
from scipy.signal import butter, sosfiltfilt

INPUT  = r"C:\Users\nitya\Downloads\Control\JuCo14_01.txt"
OUTPUT = r"C:\Users\nitya\Downloads\Control\JuCo14_01__FILTERED.txt"

CUTOFF_HZ = 50.0
SAMPLE_HZ = 100.0

data    = np.loadtxt(INPUT, delimiter="\t")
time    = data[:, 0]
sensors = data[:, 1:]

sos = butter(4, CUTOFF_HZ, btype="low", fs=SAMPLE_HZ, output="sos")
for ch in range(sensors.shape[1]):
    sensors[:, ch] = sosfiltfilt(sos, sensors[:, ch])

np.savetxt(OUTPUT, np.column_stack([time, sensors]), delimiter="\t", fmt="%.6f")
print(f"done → {OUTPUT}")