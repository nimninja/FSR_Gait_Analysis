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
    st.write(df)

    return df, None

def compute_stats(signal, name):
    """Return standardized statistics for a signal."""
    signal = np.array(signal)

    return {
        f"{name}_mean": np.mean(signal),
        f"{name}_std": np.std(signal),
        f"{name}_min": np.min(signal),
        f"{name}_max": np.max(signal),
        f"{name}_range": np.ptp(signal),
        f"{name}_rms": np.sqrt(np.mean(signal ** 2)),
    }


def COP_features_foot(x, y, dt=0.01):
    x = np.array(x)
    y = np.array(y)

    features = {}

    # ---------------- POSITION ----------------
    features.update(compute_stats(x, "x"))
    features.update(compute_stats(y, "y"))

    # ---------------- VELOCITY ----------------
    dx = np.diff(x)
    dy = np.diff(y)
    vx = dx / dt
    vy = dy / dt
    v = np.sqrt(vx ** 2 + vy ** 2)

    features.update(compute_stats(v, "velocity"))

    # ---------------- ACCELERATION ----------------
    dvx = np.diff(vx)
    dvy = np.diff(vy)
    ax = dvx / dt
    ay = dvy / dt
    a = np.sqrt(ax ** 2 + ay ** 2)

    features.update(compute_stats(a, "acceleration"))

    # ---------------- JERK ----------------
    dax = np.diff(ax)
    day = np.diff(ay)
    jx = dax / dt
    jy = day / dt
    j = np.sqrt(jx ** 2 + jy ** 2)

    features.update(compute_stats(j, "jerk"))

    return features

# ---------------- LOAD DATA ----------------
# best control:
df1, _ = calculate_COP(
    r"C:\Users\nimay\FSR_Gait_Analysis\ANKITWALK1 (2).txt"
)
df2, _ = calculate_COP(
    r"C:\Users\nimay\FSR_Gait_Analysis\sortedgaitdata\HY_2.5\JuPt28_02.txt"
)
df3, _ = calculate_COP(
    r"C:\Users\nimay\FSR_Gait_Analysis\sortedgaitdata\HY_3.0\JuPt18_01.txt"
)

# ---------------- COP STATIC PLOT (3 GROUPS) ----------------
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))  # 3 plots side by side

# Group 1
ax1.plot(df1[23], df1[24], lw=2)
ax1.set_xlim(-700, 700)
ax1.set_ylim(-800, 800)
ax1.set_title('Control')
ax1.set_xlabel('COP X')
ax1.set_ylabel('COP Y')
ax1.set_aspect('equal')
ax1.grid(True)

# Group 2
ax2.plot(df2[23], df2[24], lw=2, color='orange')
ax2.set_xlim(-700, 700)
ax2.set_ylim(-800, 800)
ax2.set_title('HY 2.5')
ax2.set_xlabel('COP X')
ax2.set_ylabel('COP Y')
ax2.set_aspect('equal')
ax2.grid(True)

# Group 3
ax3.plot(df3[23], df3[24], lw=2, color='green')
ax3.set_xlim(-700, 700)
ax3.set_ylim(-800, 800)
ax3.set_title('HY 3.0')
ax3.set_xlabel('COP X')
ax3.set_ylabel('COP Y')
ax3.set_aspect('equal')
ax3.grid(True)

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

