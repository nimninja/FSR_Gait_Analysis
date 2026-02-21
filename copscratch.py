import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull
from matplotlib.animation import FuncAnimation
import streamlit as st

l = [
    (-500, -800), (-700, -400), (-300, -400), (-700, 0),
    (-300, 0), (-700, 400), (-300, 400), (-500, 800)
]

r = [
    (500, -800), (700, -400), (300, -400), (700, 0),
    (300, 0), (700, 400), (300, 400), (500, 800)
]

def COP_16(df):
    for i in range(8):
        df[23] += df[i + 1] * l[i][0]
        df[24] += df[i + 1] * l[i][1]
        df[23] += df[i + 9] * r[i][0]
        df[24] += df[i + 9] * r[i][1]

    df[23] /= (df[17] + df[18])
    df[24] /= (df[17] + df[18])

    return df, None


def calculate_COP(file_path):
    df = pd.read_csv(file_path, sep=r"\s+", header=None)

    # ---- DROP ROWS WHERE ALL 16 SENSORS ARE ZERO ----
    sensor_cols = list(range(1, 17))  # columns 1–16
    df = df.loc[(df[sensor_cols] != 0).any(axis=1)].reset_index(drop=True)



    for col in range(19, 26):
        df[col] = 0.0

    for i in range(8):
        df[19] += df[i + 1] * l[i][0]
        df[20] += df[i + 1] * l[i][1]
        df[21] += df[i + 9] * r[i][0]
        df[22] += df[i + 9] * r[i][1]

    df[19] /= df[17]
    df[20] /= df[17]
    df[21] /= df[18]
    df[22] /= df[18]

    df, _ = COP_16(df)

    dx = np.diff(df[23])
    dy = np.diff(df[24])
    df.loc[1:, 25] = np.sqrt(dx**2 + dy**2) / 0.01
    df.loc[0, 25] = 0
    #st.write(df)

    ds = double_support(df)

    return df, ds

def double_support(df):
    count = 0
    total = 0
    for index, row in df.iterrows():
        if row[17] > 20 and row[18] > 20:
            count += 1
        total += 1

    return count/total
def COP_features_foot(x, y, double_sup, dt=0.01):
    x = np.array(x)
    y = np.array(y)

    dx = np.diff(x)
    dy = np.diff(y)
    v = np.sqrt(dx**2 + dy**2) / dt

    ax = np.diff(dx)
    ay = np.diff(dy)
    jerk = np.sqrt(ax**2 + ay**2) / (dt**2)

    st.write(double_sup)

    return {
        "mean_x": np.mean(x),
        "mean_y": np.mean(y),
        "std_x": np.std(x),
        "std_y": np.std(y),
        "range_x": np.ptp(x),
        "range_y": np.ptp(y),
        "rms_x": np.sqrt(np.mean(x**2)),
        "rms_y": np.sqrt(np.mean(y**2)),
        "path_length": np.sum(v) * dt,
        "mean_velocity": np.mean(v),
        "std_velocity": np.std(v),
        "max_velocity": np.max(v),
        "jerk_mean": np.mean(jerk),
        "jerk_std": np.std(jerk),
        "double_support_pct": double_sup
    }


# ---------------- LOAD DATA ----------------
df1, _ = calculate_COP(
    r"C:\Users\nimay\FSR_Gait_Analysis\sortedgaitdata\Control\JuCo01_01.txt"
)
df2, _ = calculate_COP(
    r"C:\Users\nimay\FSR_Gait_Analysis\sortedgaitdata\HY_2.5\JuPt28_02.txt"
)
df3, _ = calculate_COP(
    r"C:\Users\nimay\FSR_Gait_Analysis\sortedgaitdata\HY_3.0\JuPt18_01.txt"
)
# ---------------- COP STATIC PLOT (3 GROUPS) ----------------
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))

for ax, df, title, color in [
    (ax1, df1, 'Control', 'steelblue'),
    (ax2, df2, 'HY 2.5', 'orange'),
    (ax3, df3, 'HY 3.0', 'green'),
]:
    # --- Sensor dots ---
    lxs = [p[0] for p in l]
    lys = [p[1] for p in l]
    rxs = [p[0] for p in r]
    rys = [p[1] for p in r]

    ax.scatter(lxs, lys, s=60, edgecolors='black', linewidths=0.8)
    ax.scatter(rxs, rys, s=60, edgecolors='black', linewidths=0.8)

    # --- COP Trajectory ---
    ax.plot(df[23], df[24], lw=2, color=color)

    ax.set_xlim(-820, 820)
    ax.set_ylim(-920, 920)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_xlabel('COP X (mm)')
    ax.set_ylabel('COP Y (mm)')
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.4)

plt.tight_layout()
plt.show()

# ---------------- VELOCITY PLOTS (STACKED) ----------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

ax1.plot(df1[25])
ax1.set_title('Control COP Velocity')
ax1.set_ylabel('Velocity')

ax2.plot(df2[25])
ax2.set_title('HY 3.0 COP Velocity')
ax2.set_xlabel('Time Index')
ax2.set_ylabel('Velocity')
ax1.set_xlim(0, 300)
ax2.set_xlim(0, 300)
plt.tight_layout()
plt.show()