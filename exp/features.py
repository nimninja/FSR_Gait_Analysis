import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle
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

    sensor_cols = list(range(1, 17))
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
    df.loc[1:, 25] = np.sqrt(dx ** 2 + dy ** 2) / 0.01
    df.loc[0, 25] = 0
    st.write(df)

    return df, None


def make_foot_polygon(cx, flip_x=False):
    """
    Returns a closed (N,2) array of vertices for a foot outline.
    cx       : horizontal centre of the foot
    flip_x   : True for left foot (mirror in x)

    Coordinate system matches your sensor data:
      y = -800  → heel
      y = +800  → toes
    The foot is modelled with five toe bumps, a wide metatarsal ball,
    a tapered midfoot/arch, and a rounded heel.
    """

    # ------------------------------------------------------------------ #
    # 1.  Lateral (outer) edge  — heel → little toe,  in order of y
    # ------------------------------------------------------------------ #
    lateral = [
        (-800, 0),  # heel centre-bottom (will be used for heel arc)
        (-790, 55),
        (-760, 80),
        (-720, 95),
        (-650, 105),
        (-500, 118),
        (-300, 108),  # arch — lateral side is fairly straight
        (-100, 130),
        (100, 175),  # ball — widest point (5th met head)
        (250, 170),
        (380, 148),
        (480, 122),  # little-toe knuckle
        (560, 95),
        (640, 70),
        (720, 52),
        (790, 38),
        (800, 20),
    ]

    # ------------------------------------------------------------------ #
    # 2.  Medial (inner) edge  — heel → big toe,  in order of y
    # ------------------------------------------------------------------ #
    medial = [
        (-800, 0),  # same heel start
        (-790, -55),
        (-760, -80),
        (-720, -95),
        (-650, -102),
        (-500, -105),
        (-300, -60),  # arch — medial concavity
        (-150, -75),
        (0, -110),
        (130, -145),
        (250, -160),  # ball — 1st met head
        (380, -155),
        (470, -140),
        (550, -115),
        (640, -85),
        (720, -52),
        (790, -22),
        (800, 20),  # join to lateral tip
    ]

    # ------------------------------------------------------------------ #
    # 3.  Toe bumps  (five arcs across the top, y ≈ 800)
    #     Toe centres (x relative to foot centre) and radii, big→little
    # ------------------------------------------------------------------ #
    toe_centres = [
        (-100, 820, 48),  # big toe    — widest
        (30, 810, 38),  # 2nd toe
        (120, 800, 34),  # 3rd toe
        (200, 790, 30),  # 4th toe
        (280, 775, 26),  # little toe — smallest
    ]

    toe_verts = []
    for (tx, ty, tr) in toe_centres:
        angles = np.linspace(0, np.pi, 12)  # semicircle facing up
        for a in angles:
            toe_verts.append((tx + tr * np.cos(a), ty + tr * np.sin(a)))

    # ------------------------------------------------------------------ #
    # 4.  Heel arc  (smooth round bottom)
    # ------------------------------------------------------------------ #
    heel_angles = np.linspace(np.pi, 2 * np.pi, 20)  # bottom semicircle
    heel_r = 95
    heel_cx, heel_cy = 0, -800
    heel_verts = [(heel_r * np.cos(a), heel_cy + heel_r * np.sin(a))
                  for a in heel_angles]

    # ------------------------------------------------------------------ #
    # 5.  Assemble:  lateral (bottom→top)  +  toes  +  medial (top→bottom)
    #                +  heel arc
    # ------------------------------------------------------------------ #
    def shift(pts, cx_):
        return [(cx_ + x, y) for (x, y) in pts]

    lat_pts = [(x, y) for (y, x) in lateral]  # swap to (x, y)
    med_pts = [(x, y) for (y, x) in reversed(medial)]  # reversed for winding

    verts = (shift(lat_pts, cx) +
             shift(toe_verts, cx) +
             shift(med_pts, cx) +
             shift(heel_verts, cx))

    verts = np.array(verts)

    if flip_x:
        verts[:, 0] = 2 * cx - verts[:, 0]  # mirror around cx

    return verts


def add_foot_outlines(ax):
    """Draw both feet and sensor location dots."""

    foot_kw = dict(facecolor='#c8a87a', edgecolor='#7a5230',
                   linewidth=1.8, alpha=0.30, zorder=0)

    # Right foot (cx = +500, no flip)
    r_verts = make_foot_polygon(cx=500, flip_x=False)
    ax.add_patch(Polygon(r_verts, closed=True, **foot_kw))

    # Left foot (cx = -500, mirrored)
    l_verts = make_foot_polygon(cx=-500, flip_x=True)
    ax.add_patch(Polygon(l_verts, closed=True, **foot_kw))

    # ---- sensor dots ----
    sensor_kw = dict(s=60, zorder=3, edgecolors='#3a2200', linewidths=0.8)

    # Left insole sensors (l list): stored as (x, y)
    lxs = [p[0] for p in l]
    lys = [p[1] for p in l]
    ax.scatter(lxs, lys, color='#e05a00', **sensor_kw)

    # Right insole sensors (r list)
    rxs = [p[0] for p in r]
    rys = [p[1] for p in r]
    ax.scatter(rxs, rys, color='#e05a00', **sensor_kw)

    # Sensor index labels (optional — comment out if too cluttered)
    for i, (x, y) in enumerate(l):
        ax.text(x, y + 35, str(i + 1), fontsize=6, ha='center',
                color='#3a2200', zorder=4)
    for i, (x, y) in enumerate(r):
        ax.text(x, y + 35, str(i + 9), fontsize=6, ha='center',
                color='#3a2200', zorder=4)


def compute_stats(signal, name):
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
    x = np.array(x);
    y = np.array(y)
    features = {}
    features.update(compute_stats(x, "x"))
    features.update(compute_stats(y, "y"))
    dx = np.diff(x);
    dy = np.diff(y)
    vx = dx / dt;
    vy = dy / dt
    v = np.sqrt(vx ** 2 + vy ** 2)
    features.update(compute_stats(v, "velocity"))
    dvx = np.diff(vx);
    dvy = np.diff(vy)
    ax_ = dvx / dt;
    ay_ = dvy / dt
    a = np.sqrt(ax_ ** 2 + ay_ ** 2)
    features.update(compute_stats(a, "acceleration"))
    dax = np.diff(ax_);
    day = np.diff(ay_)
    jx = dax / dt;
    jy = day / dt
    j = np.sqrt(jx ** 2 + jy ** 2)
    features.update(compute_stats(j, "jerk"))
    return features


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