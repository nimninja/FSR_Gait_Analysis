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
    try:
        dt = max(float(dt), 1e-9)
    except (TypeError, ValueError):
        dt = 0.01

    dx = np.diff(x)
    dy = np.diff(y)
    v = np.sqrt(dx**2 + dy**2) / dt

    ax = np.diff(dx)
    ay = np.diff(dy)
    jerk = np.sqrt(ax**2 + ay**2) / (dt**2)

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