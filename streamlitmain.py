"""
GaitSense — Streamlit app with integrated gait-cycle force plot.
Gait cycle visualisation is shown:
  • File upload  → alongside COP and velocity charts
  • Live collect → after the collection session finishes
"""
import argparse
import os
import glob
import streamlit as st

# Base directory for model files (so paths work regardless of cwd)
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _find_model(*candidates):
    """Return first path that exists under script dir or cwd. Raises FileNotFoundError if none found."""
    for name in candidates:
        for base in (_SCRIPT_DIR, os.getcwd()):
            p = os.path.normpath(os.path.join(base, name))
            if os.path.isfile(p):
                return p
    raise FileNotFoundError(
        f"Model file not found. Tried: {list(candidates)} under {_SCRIPT_DIR!r} and cwd. "
        "Put the .pkl files in the GaitSense folder or in GaitSense/exp/, or run the training scripts in exp/ to generate them."
    )
import pandas as pd
import numpy as np
import joblib
import time
import serial
import plotly.graph_objects as go
from io import StringIO
from scipy.interpolate import interp1d
from MONGODBGET import get_database
from copscratch import calculate_COP, COP_features_foot, double_support
import datetime

def compute_per_foot_cop(df):
    cop_l_x, cop_l_y = [], []
    cop_r_x, cop_r_y = [], []

    for _, row in df.iterrows():
        fl = row[1:9].values
        fr = row[9:17].values

        sum_l = np.sum(fl)
        sum_r = np.sum(fr)

        if sum_l > 0:
            lx = sum(fl[i] * l[i][0] for i in range(8)) / sum_l
            ly = sum(fl[i] * l[i][1] for i in range(8)) / sum_l
        else:
            lx, ly = np.nan, np.nan

        if sum_r > 0:
            rx = sum(fr[i] * r[i][0] for i in range(8)) / sum_r
            ry = sum(fr[i] * r[i][1] for i in range(8)) / sum_r
        else:
            rx, ry = np.nan, np.nan

        cop_l_x.append(lx)
        cop_l_y.append(ly)
        cop_r_x.append(rx)
        cop_r_y.append(ry)

    return cop_l_x, cop_l_y, cop_r_x, cop_r_y
# ======================================================
# ================== STREAMLIT SETUP ===================
# ======================================================
st.set_page_config(
    page_title="GaitSense",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ======================================================
# ================== CUSTOM CSS ========================
# ======================================================
st.markdown("""
    <style>
    /* ── Global dark background ── */
    html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {
        background-color: #0e0e0e !important;
    }
    .main, section.main > div {
        background-color: #0e0e0e !important;
        padding: 2rem;
        min-height: 100vh;
    }
    [data-testid="block-container"] {
        background-color: #0e0e0e !important;
    }

    /* ── Header ── */
    .main-title {
        font-size: 3.8rem;
        font-weight: 900;
        text-align: center;
        color: #7eb8f7;
        letter-spacing: -1px;
        text-shadow: 0 0 40px rgba(96,165,250,0.35);
        margin-bottom: 0.3rem;
    }
    .subtitle {
        text-align: center;
        color: rgba(200,200,220,0.75);
        font-size: 1.1rem;
        letter-spacing: 3px;
        text-transform: uppercase;
        margin-bottom: 2.5rem;
    }

    /* ── Section headers ── */
    .section-header {
        font-size: 1.4rem;
        font-weight: 700;
        color: #60a5fa;
        margin: 1.5rem 0 1rem 0;
        border-bottom: 2px solid #1e3a5f;
        padding-bottom: 0.4rem;
    }

    /* ── Metric cards ── */
    div[data-testid="stMetric"] {
        background: #0f1b2d !important;
        border-radius: 16px;
        padding: 1.2rem 1.5rem !important;
        box-shadow: 0 4px 20px rgba(0,0,0,0.5);
        border-top: 3px solid #1d4ed8;
        transition: transform 0.2s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 28px rgba(29,78,216,0.3);
    }
    div[data-testid="stMetricValue"] {
        font-size: 2rem !important;
        font-weight: 800 !important;
        color: #60a5fa !important;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.82rem !important;
        font-weight: 600 !important;
        color: #9ca3af !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    div[data-testid="stMetricDelta"] svg { display: none; }
    div[data-testid="stMetricDelta"] { font-size: 0.8rem !important; }

    /* ── Buttons ── */
    .stButton > button {
        background: linear-gradient(135deg, #1d4ed8 0%, #1e40af 100%);
        color: white;
        font-weight: 700;
        border-radius: 12px;
        padding: 0.75rem 2.5rem;
        border: none;
        box-shadow: 0 4px 18px rgba(29,78,216,0.5);
        transition: all 0.25s ease;
        font-size: 1.05rem;
    }
    .stButton > button:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 24px rgba(29,78,216,0.65);
    }
    .stButton > button:active { transform: translateY(0px); }

    /* ── Radio ── */
    .stRadio > label, .stRadio > label p {
        color: #e2e8f0 !important;
        font-weight: 700 !important;
        font-size: 1.1rem !important;
    }
    div[role="radiogroup"] {
        background: #0f1b2d !important;
        padding: 0.9rem 1.4rem;
        border-radius: 14px;
        border: 1px solid #1e3a5f;
        box-shadow: 0 3px 12px rgba(0,0,0,0.4);
        gap: 0.5rem;
    }
    div[role="radiogroup"] label,
    div[role="radiogroup"] label p,
    div[role="radiogroup"] label span {
        color: #93c5fd !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
    }

    /* ── File uploader ── */
    .stFileUploader, [data-testid="stFileUploader"] {
        background: #0f1b2d !important;
        padding: 1.5rem;
        border-radius: 14px;
        border: 1px dashed #1e3a5f !important;
    }
    [data-testid="stFileUploader"] label,
    [data-testid="stFileUploader"] p,
    [data-testid="stFileUploader"] span {
        color: #93c5fd !important;
    }

    /* ── Slider ── */
    .stSlider > label, .stSlider > label p { color: #e2e8f0 !important; }
    .stSlider [data-testid="stTickBarMin"],
    .stSlider [data-testid="stTickBarMax"] { color: #9ca3af !important; }

    /* ── Form card ── */
    div[data-testid="stForm"] {
        background: #0f1b2d !important;
        border-radius: 18px;
        padding: 2rem !important;
        box-shadow: 0 6px 30px rgba(0,0,0,0.5);
        border: 1px solid #1e3a5f;
    }
    div[data-testid="stForm"] label,
    div[data-testid="stForm"] label p { color: #93c5fd !important; font-weight: 600 !important; }
    .stTextInput input, .stNumberInput input {
        background: #0e0e0e !important;
        color: #e2e8f0 !important;
        border: 1.5px solid #1e3a5f !important;
        border-radius: 10px !important;
    }
    .stTextInput input:focus, .stNumberInput input:focus {
        border-color: #1d4ed8 !important;
        box-shadow: 0 0 0 3px rgba(29,78,216,0.25) !important;
    }
    .stSelectbox > div > div {
        background: #0e0e0e !important;
        color: #e2e8f0 !important;
        border: 1.5px solid #1e3a5f !important;
        border-radius: 10px !important;
    }

    /* ── Chart containers ── */
    div[data-testid="stPlotlyChart"] {
        background: #0f1b2d;
        border-radius: 16px;
        padding: 0.5rem;
        box-shadow: 0 4px 20px rgba(0,0,0,0.4);
        border: 1px solid #1e3a5f;
    }

    /* ── Alerts / info ── */
    .stAlert {
        border-radius: 12px !important;
        border: none !important;
        background: #0f1b2d !important;
    }
    .stAlert p { color: #e2e8f0 !important; }

    /* ── Tabs ── */
    [data-testid="stTabs"] > div:first-child {
        background: transparent !important;
        border-bottom: 1px solid #1e3a5f !important;
    }
    button[data-baseweb="tab"] {
        font-weight: 700 !important;
        font-size: 1rem !important;
        color: #9ca3af !important;
        background: transparent !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #60a5fa !important;
        border-bottom: 3px solid #1d4ed8 !important;
    }

    /* ── Dividers ── */
    hr { border-color: #1e3a5f !important; }

    /* ── Dataframe ── */
    div[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }

    /* ── Hide streamlit chrome ── */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

# ======================================================
# ================== HEADER ===========================
# ======================================================
st.markdown('<h1 class="main-title">GaitSense</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">AI-Powered Gait Analysis & Parkinson\'s Detection</p>', unsafe_allow_html=True)

# ======================================================
# ================== CONSTANTS =========================
# ======================================================
V_IN = 3.3
R_FIXED = 10000.0
# Match ESP32: Serial.begin(115200) and SerialBT
BAUD_RATE = 115200
# Timeout so readline() doesn't block forever if ESP32 disconnects
SERIAL_TIMEOUT = 1.0
# Live recording: sample at 100 Hz (one sample every 10 ms)
LIVE_SAMPLE_RATE_HZ = 100
SAMPLE_INTERVAL = 1.0 / LIVE_SAMPLE_RATE_HZ  # 0.01 s
# On macOS, paired BT devices appear as /dev/tty.<Name>
SERIAL_PORT_LEFT = "/dev/tty.GaitSenseESP322"
SERIAL_PORT_RIGHT = "/dev/tty.GaitSenseESP324"
NUM_SENSORS = 8
ADC_MAX = 4095
SORT_ORDER_LEFT = [4, 7, 5, 6, 2, 1, 3, 0]
SORT_ORDER_RIGHT = [4, 5, 7, 2, 6, 3, 1, 0]
UI_FORCE_DT = 0.10
UI_COP_DT = 0.35
UI_TABLE_DT = 0.35

l = [(-500, -800), (-700, -400), (-300, -400), (-700, 0), (-300, 0), (-700, 400), (-300, 400), (-500, 800)]
r = [(500, -800), (700, -400), (300, -400), (700, 0), (300, 0), (700, 400), (300, 400), (500, 800)]

# Gait cycle column indices (matches raw file layout)
_COL_TIME      = 0
_COL_SUM_LEFT  = 17
_COL_SUM_RIGHT = 18
_FS            = 100        # expected sample rate (Hz)
_N_PHASE       = 101        # 0 % → 100 % in 1 % steps

# ======================================================
# ================== SHARED CHART HELPERS ==============
# ======================================================
_DARK_BG    = '#0e0e0e'
_CARD_BG    = '#0f1b2d'
_GRID_COLOR = 'rgba(96,165,250,0.1)'
_ZERO_COLOR = 'rgba(96,165,250,0.2)'
_AXIS_COLOR = '#94a3b8'
_TITLE_COLOR = '#93c5fd'


def _dark_layout(**extra):
    base = dict(
        paper_bgcolor=_CARD_BG,
        plot_bgcolor=_CARD_BG,
        font=dict(color=_AXIS_COLOR),
        margin=dict(t=50, b=60, l=50, r=20),
    )
    base.update(extra)
    return base


# ======================================================
# ======== GAIT CYCLE FORCE — HELPER FUNCTIONS =========
# ======================================================

def _detect_heel_strikes(force, min_cycle_samples=None):
    """Return indices where stance phase begins (force crosses threshold)."""
    if min_cycle_samples is None:
        min_cycle_samples = int(0.35 * _FS)
    if not np.any(force > 0):
        return np.array([], dtype=int)
    threshold = max(
        np.percentile(force[force > 0], 10),
        0.05 * np.max(force)
    )
    stance = (force >= threshold).astype(float)
    diff   = np.diff(stance, prepend=0)
    raw    = np.where(diff > 0.5)[0]
    if len(raw) == 0:
        return raw
    kept = [raw[0]]
    for idx in raw[1:]:
        if idx - kept[-1] >= min_cycle_samples:
            kept.append(idx)
    return np.array(kept)


def _zero_baseline(y):
    """Subtract linear baseline so the curve starts and ends at zero."""
    y = np.asarray(y, dtype=float)
    baseline = np.linspace(y[0], y[-1], len(y))
    return y - baseline


def _to_positive(y):
    """Shift so the minimum value is 0."""
    y = np.asarray(y, dtype=float)
    return y - np.min(y)


def _cycles_to_phase_force(df_raw, strike_indices, col, n_phase=_N_PHASE,
                            max_cycle_duration=None):
    """
    Slice each gait cycle, normalise to 0–100 % and interpolate to n_phase
    points.  Returns (phase_array, matrix[n_cycles, n_phase]).
    """
    phase  = np.linspace(0, 100, n_phase)
    t_arr  = df_raw[_COL_TIME].values
    f_arr  = df_raw[col].values
    cycles = []

    for k in range(len(strike_indices) - 1):
        i0, i1 = strike_indices[k], strike_indices[k + 1]
        if i1 - i0 < 10:
            continue
        t_seg = t_arr[i0:i1]
        duration = t_seg[-1] - t_seg[0]
        if duration <= 0:
            continue
        if max_cycle_duration is not None and duration > max_cycle_duration:
            continue
        t_norm = (t_seg - t_seg[0]) / duration * 100
        fi = interp1d(t_norm, f_arr[i0:i1], kind="linear",
                      bounds_error=False,
                      fill_value=(f_arr[i0], f_arr[i1 - 1]))
        cycles.append(fi(phase))

    if not cycles:
        return phase, np.zeros((0, n_phase))
    return phase, np.vstack(cycles)


def _compute_gait_cycle_stats(df_raw):
    """
    Run the full gait-cycle pipeline on a raw gait DataFrame.
    Returns a dict with phase, mean/std arrays, and cycle counts, or None.
    The DataFrame must have columns 0 (time), 17 (sum left), 18 (sum right).
    """
    if df_raw.shape[1] < 19:
        return None

    sum_left  = df_raw[_COL_SUM_LEFT].values
    sum_right = df_raw[_COL_SUM_RIGHT].values
    t_arr     = df_raw[_COL_TIME].values

    strikes_l = _detect_heel_strikes(sum_left)
    strikes_r = _detect_heel_strikes(sum_right)

    if len(strikes_l) < 2 or len(strikes_r) < 2:
        return None

    # Determine max cycle duration from data (median + 2σ)
    stride_t = np.concatenate([
        np.diff(t_arr[strikes_l]),
        np.diff(t_arr[strikes_r])
    ])
    med_stride = np.median(stride_t)
    std_stride = np.std(stride_t)
    max_dur = med_stride + 2.0 * std_stride if std_stride > 0 else None

    phase, left_mat  = _cycles_to_phase_force(df_raw, strikes_l,
                                               _COL_SUM_LEFT,  max_cycle_duration=max_dur)
    _,     right_mat = _cycles_to_phase_force(df_raw, strikes_r,
                                               _COL_SUM_RIGHT, max_cycle_duration=max_dur)

    if left_mat.shape[0] == 0 or right_mat.shape[0] == 0:
        return None

    def norm_rows(mat):
        return np.array([_to_positive(_zero_baseline(row)) for row in mat])

    left_norm  = norm_rows(left_mat)
    right_norm = norm_rows(right_mat)

    mean_left  = left_norm.mean(axis=0)
    mean_right = right_norm.mean(axis=0)
    std_left   = left_norm.std(axis=0)
    std_right  = right_norm.std(axis=0)
    mean_total = mean_left + mean_right
    std_total  = np.sqrt(std_left ** 2 + std_right ** 2)

    return {
        "phase":      phase,
        "mean_left":  mean_left,
        "mean_right": mean_right,
        "mean_total": mean_total,
        "std_left":   std_left,
        "std_right":  std_right,
        "std_total":  std_total,
        "n_left":     left_norm.shape[0],
        "n_right":    right_norm.shape[0],
        "mean_stride_t": float(np.mean(stride_t)),
    }


# ======================================================
# ======= GAIT CYCLE FORCE — PLOTLY FIGURE =============
# ======================================================

def make_gait_cycle_figure(df_raw):
    """
    Build and return a dark-themed Plotly figure showing mean force (± std)
    vs gait cycle percentage for left foot, right foot, and total.

    Parameters
    ----------
    df_raw : pd.DataFrame
        Raw gait data with integer column indices; must have cols 0, 17, 18.

    Returns
    -------
    plotly.graph_objects.Figure  or  None if data are insufficient.
    """
    stats = _compute_gait_cycle_stats(df_raw)
    if stats is None:
        return None

    phase      = stats["phase"]
    n_left     = stats["n_left"]
    n_right    = stats["n_right"]
    stride_str = f"{stats['mean_stride_t']:.3f} s"

    fig = go.Figure()

    # ── Total: shaded std band + mean line ────────────────────────────────
    upper = stats["mean_total"] + stats["std_total"]
    lower = np.maximum(0, stats["mean_total"] - stats["std_total"])

    fig.add_trace(go.Scatter(
        x=np.concatenate([phase, phase[::-1]]),
        y=np.concatenate([upper, lower[::-1]]),
        fill="toself",
        fillcolor="rgba(96,165,250,0.12)",
        line=dict(color="rgba(0,0,0,0)"),
        hoverinfo="skip",
        showlegend=False,
        name="Total ± 1 SD"
    ))
    fig.add_trace(go.Scatter(
        x=phase,
        y=stats["mean_total"],
        mode="lines",
        line=dict(color="#60a5fa", width=2.5),
        name=f"Total (n≈{max(n_left, n_right)} cycles)"
    ))

    # ── Left foot ─────────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=phase,
        y=stats["mean_left"],
        mode="lines",
        line=dict(color="#34d399", width=1.8, dash="dot"),
        name=f"Left  (n={n_left})"
    ))

    # ── Right foot ────────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=phase,
        y=stats["mean_right"],
        mode="lines",
        line=dict(color="#fb923c", width=1.8, dash="dot"),
        name=f"Right (n={n_right})"
    ))

    # ── Gait-phase reference lines (toe-off ≈ 60 %) ───────────────────────
    fig.add_vline(
        x=60,
        line=dict(color="rgba(148,163,184,0.35)", width=1, dash="dash"),
        annotation_text="Toe-off ~60%",
        annotation_font=dict(color="#94a3b8", size=10),
        annotation_position="top right"
    )

    fig.update_layout(
        title=dict(
            text=f"Average Force vs Gait Cycle  ·  mean stride {stride_str}",
            font=dict(size=15, color=_TITLE_COLOR),
            x=0.5
        ),
        xaxis=dict(
            title="Gait Cycle (%)",
            range=[0, 100],
            showgrid=True,
            gridcolor=_GRID_COLOR,
            color=_AXIS_COLOR,
            zeroline=False,
        ),
        yaxis=dict(
            title="Force (N)",
            rangemode="tozero",
            showgrid=True,
            gridcolor=_GRID_COLOR,
            color=_AXIS_COLOR,
        ),
        legend=dict(
            orientation="h",
            y=-0.22,
            font=dict(color=_AXIS_COLOR, size=11)
        ),
        height=420,
        **_dark_layout()
    )
    return fig


# ======================================================
# ================== CONVERSIONS =======================
# ======================================================
def analog_to_resistance(val):
    if val <= 0: return float("inf")
    v_out = val * V_IN / 4095.0
    return R_FIXED * (V_IN / v_out - 1)


def resistance_to_force(res):
    if res <= 0 or res == float("inf"): return 0.0
    conductance = 1.0 / (res / 1000.0)
    slope = (50 - 10) / (0.25 - 0.05)
    intercept = 10 - slope * 0.05
    return max(0, slope * conductance + intercept) * 9.81


def _read_latest_line(ser):
    latest = b""
    while ser.in_waiting > 0:
        pkt = ser.readline()
        if not pkt:
            break
        latest = pkt
    if latest:
        return latest.decode("utf-8", errors="replace").strip()
    pkt = ser.readline()
    return pkt.decode("utf-8", errors="replace").strip() if pkt else ""


def _parse_sensor_line(line):
    vals = np.fromstring(line, sep=",", dtype=np.int32)
    if vals.size != NUM_SENSORS:
        return None
    if np.any(vals < 0):
        return None
    return np.clip(vals, 0, ADC_MAX)


# ======================================================
# ================== LIVE DATA =========================
# ======================================================
def collect_live_gait_data(duration=20, ser_left=None, ser_right=None):
    """
    Collect live gait data for `duration` seconds.
    If ser_left/ser_right are provided and open, they are reused and not closed (for back-to-back collections).
    Otherwise ports are opened and closed at the end.
    """
    own_ports = False
    if ser_left is None or ser_right is None or not getattr(ser_left, "is_open", True) or not getattr(ser_right, "is_open", True):
        ser_left = serial.Serial(SERIAL_PORT_LEFT,  BAUD_RATE, timeout=SERIAL_TIMEOUT)
        ser_right = serial.Serial(SERIAL_PORT_RIGHT, BAUD_RATE, timeout=SERIAL_TIMEOUT)
        own_ports = True
        time.sleep(1.0)
    ser_left.reset_input_buffer()
    ser_right.reset_input_buffer()
    data, cop_x, cop_y, velocities = [], [], [], [0]
    start, t0 = time.perf_counter(), time.perf_counter()
    last_sample_time = None  # 100 Hz: only record when elapsed >= SAMPLE_INTERVAL
    last_force_update = 0.0
    last_cop_update = 0.0
    last_table_update = 0.0

    while time.perf_counter() - start < duration:
        try:
            line_left = _read_latest_line(ser_left)
            line_right = _read_latest_line(ser_right)
            if not line_left or not line_right:
                continue

            vl = _parse_sensor_line(line_left)
            vr = _parse_sensor_line(line_right)
            if vl is None or vr is None:
                continue

            fl = [resistance_to_force(analog_to_resistance(int(v))) for v in vl]
            fr = [resistance_to_force(analog_to_resistance(int(v))) for v in vr]
            fl = [fl[i] for i in SORT_ORDER_LEFT]
            fr = [fr[i] for i in SORT_ORDER_RIGHT]

            t = time.perf_counter() - t0
            # 100 Hz sampling: only record when at least SAMPLE_INTERVAL has elapsed
            if last_sample_time is not None and (t - last_sample_time) < SAMPLE_INTERVAL:
                continue
            last_sample_time = t

            # CSV timestamps exactly 0.01 s apart (0, 0.01, 0.02, ...)
            t_csv = len(data) * SAMPLE_INTERVAL

            sum_left, sum_right = sum(fl), sum(fr)
            total_force = sum_left + sum_right
            if total_force > 0:
                cop_x_val = sum(fl[i] * l[i][0] for i in range(8)) + sum(fr[i] * r[i][0] for i in range(8))
                cop_y_val = sum(fl[i] * l[i][1] for i in range(8)) + sum(fr[i] * r[i][1] for i in range(8))
                cop_x_val /= total_force
                cop_y_val /= total_force
                cop_x.append(cop_x_val)
                cop_y.append(cop_y_val)
                if len(cop_x) > 1:
                    dx, dy = cop_x[-1] - cop_x[-2], cop_y[-1] - cop_y[-2]
                    velocities.append(np.sqrt(dx**2 + dy**2) / SAMPLE_INTERVAL)
                else:
                    velocities.append(0)
            data.append([t_csv] + fl + fr + [sum_left, sum_right])

            if t - last_force_update >= UI_FORCE_DT:
                progress = min(1.0, t / duration)
                live_progress.progress(progress)
                live_time.markdown(f"### ⏱ **{t:.1f}s** / {duration}s")

                new_entry = pd.DataFrame({
                    "Time": [t_csv],
                    "Sum Left": [sum_left],
                    "Sum Right": [sum_right]
                }).set_index("Time")
                live_chart.add_rows(new_entry)
                last_force_update = t

            if len(cop_x) > 0 and t - last_cop_update >= UI_COP_DT:
                display_points = min(120, len(cop_x))
                fig_cop = go.Figure()
                fig_cop.add_trace(go.Scatter(
                    x=cop_x[-display_points:],
                    y=cop_y[-display_points:],
                    mode="lines",
                    line=dict(color="#f87171", width=2),
                    name="COP Path"
                ))
                fig_cop.update_layout(
                    xaxis_title="COP X",
                    yaxis_title="COP Y",
                    height=300,
                    showlegend=False,
                    yaxis=dict(scaleanchor="x", scaleratio=1),
                    **_dark_layout(margin=dict(t=20, b=40, l=40, r=20))
                )
                fig_cop.update_xaxes(showgrid=True, gridcolor=_GRID_COLOR,
                                     zeroline=True, zerolinecolor=_ZERO_COLOR,
                                     color=_AXIS_COLOR)
                fig_cop.update_yaxes(showgrid=True, gridcolor=_GRID_COLOR,
                                     zeroline=True, zerolinecolor=_ZERO_COLOR,
                                     color=_AXIS_COLOR)
                live_cop_chart.plotly_chart(fig_cop, use_container_width=True)
                last_cop_update = t

            if t - last_table_update >= UI_TABLE_DT:
                left_data = [[f"L{i+1}", f"{fl[i]:.1f}"] for i in range(8)]
                left_data.append(["**Sum Left**", f"**{sum_left:.1f}**"])
                live_left.dataframe(
                    pd.DataFrame(left_data, columns=["Sensor", "Force (N)"]),
                    use_container_width=True, hide_index=True)

                right_data = [[f"R{i+1}", f"{fr[i]:.1f}"] for i in range(8)]
                right_data.append(["**Sum Right**", f"**{sum_right:.1f}**"])
                live_right.dataframe(
                    pd.DataFrame(right_data, columns=["Sensor", "Force (N)"]),
                    use_container_width=True, hide_index=True)
                last_table_update = t
        except Exception:
            # Skip malformed lines or transient read errors
            continue

    if own_ports:
        ser_left.close()
        ser_right.close()
    return pd.DataFrame(data), cop_x, cop_y, velocities


# ======================================================
# ================== MODEL ACCURACIES ==================
# ======================================================
BINARY_MODEL_ACCURACY = 0.93
XGB_MODEL_ACCURACY    = 0.88


def run_pd_inference(df, dt=0.01):
    ds = double_support(df)  # fraction of time both feet on ground (cols 17, 18 > 20)
    feats = COP_features_foot(df[23], df[24], ds, dt)
    feats_df = pd.DataFrame([feats])
    st.write(ds)
    binary_clf      = joblib.load(_find_model("exp/ETFINJbinary_pdsdf_model.pkl", "ETFINJbinary_pdsdf_model.pkl", "exp/binary_pd_model.pkl", "binary_pd_model.pkl"))
    severity_clf    = joblib.load(_find_model("exp/ETFINseveritysdf_pd_model.pkl", "ETFINseveritysdf_pd_model.pkl", "exp/severity_pd_model.pkl", "severity_pd_model.pkl"))
    scaler_bin      = joblib.load(_find_model("exp/ETFINscaler_bisdfnary.pkl", "ETFINscaler_bisdfnary.pkl", "exp/scaler_binary.pkl", "scaler_binary.pkl"))
    scaler_sev      = joblib.load(_find_model("exp/ETFINscaler_sdfseverity.pkl", "ETFINscaler_sdfseverity.pkl", "exp/scaler_severity.pkl", "scaler_severity.pkl"))
    class_names_sev = joblib.load(_find_model("exp/ETFINclass_sdfnames.pkl", "ETFINclass_sdfnames.pkl", "exp/class_names.pkl", "class_names.pkl"))
    clf_xgb         = joblib.load(_find_model("pd_multiclass_xgb.pkl", "exp/pd_multiclass_xgb.pkl"))
    scaler_xgb      = joblib.load(_find_model("scaler.pkl", "exp/scaler.pkl"))
    class_names_xgb = joblib.load(_find_model("class_namesxgb.pkl", "exp/class_namesxgb.pkl"))

    binary_features  = ['mean_y', 'double_support_pct', 'std_y', 'rms_y', 'range_y', 'range_x', 'rms_x', 'std_x', 'path_length', 'jerk_std']
    severity_features = ['max_velocity', 'jerk_std', 'path_length', 'std_velocity', 'std_x', 'rms_x', 'mean_y', 'mean_velocity', 'mean_x', 'jerk_mean', 'rms_y', 'double_support_pct', 'std_y', 'range_x', 'range_y']
    features_xgb     = ["std_x", "std_y", "path_length", "mean_velocity", "std_velocity",
                         "jerk_std", "mean_y", "range_y", "rms_x", "max_velocity"]

    Xb       = scaler_bin.transform(feats_df[binary_features])
    pd_prob  = binary_clf.predict_proba(Xb)[0, 1]

    Xx        = scaler_xgb.transform(feats_df[features_xgb])
    probs     = clf_xgb.predict_proba(Xx)[0]
    pred_idx  = probs.argmax()
    xgb_label = class_names_xgb[pred_idx]
    xgb_conf  = probs[pred_idx]
    xgb_pd_prob = float(xgb_conf) if xgb_label != "Control" else float(1.0 - xgb_conf)

    M1_w = BINARY_MODEL_ACCURACY + float(pd_prob)
    M2_w = XGB_MODEL_ACCURACY    + float(xgb_conf)
    blended_prob  = (M1_w * pd_prob + M2_w * xgb_pd_prob) / (M1_w + M2_w)
    blended_label = "PD" if blended_prob >= 0.5 else "Control"

    severity = None
    if blended_label == "PD":
        Xs        = scaler_sev.transform(feats_df[severity_features])
        sev_idx   = severity_clf.predict(Xs)[0]
        severity  = class_names_sev[sev_idx]

    return {
        "pd_prob": pd_prob,
        "binary_label": "Control" if pd_prob < 0.5 else "PD",
        "severity": severity,
        "xgb_label": xgb_label,
        "xgb_conf": xgb_conf,
        "xgb_pd_prob": xgb_pd_prob,
        "blended_prob": blended_prob,
        "blended_label": blended_label,
        "M1_weight": M1_w,
        "M2_weight": M2_w,
        **feats
    }


# ======================================================
# ================== HELPER FUNCTION ==================
# ======================================================
def save_patient_session(patient_info, results, mode):
    dbname          = get_database()
    collection_name = dbname["patients"]
    patient_doc     = collection_name.find_one({"patient_name": patient_info["patient_name"]})
    session_record  = {"timestamp": datetime.datetime.now(), "test_type": mode,
                       **results, **patient_info}

    def convert_numpy(obj):
        if isinstance(obj, dict):   return {k: convert_numpy(v) for k, v in obj.items()}
        if isinstance(obj, list):   return [convert_numpy(v) for v in obj]
        if isinstance(obj, np.generic): return obj.item()
        return obj

    session_record = convert_numpy(session_record)

    if patient_doc is None:
        collection_name.insert_one({**patient_info, "sessions": [session_record]})
        st.success("New patient added and session recorded.")
    else:
        collection_name.update_one({"_id": patient_doc["_id"]},
                                   {"$push": {"sessions": session_record}})
        st.success("Session recorded for existing patient.")


# ======================================================
# ================== SHARED CHART HELPERS ==============
# ======================================================
def make_cop_figure(df):

    cop_l_x, cop_l_y, cop_r_x, cop_r_y = compute_per_foot_cop(df)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=cop_l_x,
        y=cop_l_y,
        mode="lines",
        name="Left COP",
        line=dict(color="#34d399", width=2)
    ))

    fig.add_trace(go.Scatter(
        x=cop_r_x,
        y=cop_r_y,
        mode="lines",
        name="Right COP",
        line=dict(color="#fb923c", width=2)
    ))

    fig.update_layout(
        title="Per-Foot COP Trajectories",
        xaxis_title="COP X (mm)",
        yaxis_title="COP Y (mm)",
        yaxis=dict(scaleanchor="x", scaleratio=1),
        height=420
    )

    return fig


def make_velocity_figure(velocities):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        y=velocities,
        mode="lines",
        fill="tozeroy",
        fillcolor="rgba(29,78,216,0.18)",
        line=dict(color="#60a5fa", width=2),
        name="Velocity"
    ))
    fig.update_layout(
        title=dict(text="COP Velocity Over Time", font=dict(size=15, color=_TITLE_COLOR), x=0.5),
        xaxis_title="Sample",
        yaxis_title="Velocity (mm/s)",
        height=420,
        showlegend=False,
        **_dark_layout()
    )
    fig.update_xaxes(showgrid=True, gridcolor=_GRID_COLOR, color=_AXIS_COLOR)
    fig.update_yaxes(showgrid=True, gridcolor=_GRID_COLOR, color=_AXIS_COLOR)
    return fig
def render_results_section(results):
    st.markdown('<p class="section-header">ML Inference Results</p>', unsafe_allow_html=True)

    blended_pct = results["blended_prob"] * 100
    is_pd       = results["blended_label"] == "PD"
    severity    = results["severity"] if results["severity"] else "N/A"

    # ── Ensemble Prediction box with background color ──
    box_color = "#ff9999" if is_pd else "#99ff99"  # red-ish or green-ish
    st.markdown(
        f"""
        <div style='
            background-color:{box_color};
            padding: 20px;
            border-radius: 10px;
            text-align:center;
            font-weight:bold;
            font-size:24px;
        '>
            Ensemble Prediction: {results['blended_label']}
        </div>
        """,
        unsafe_allow_html=True
    )

    # ── Blended PD probability box (normal metric) ──
    st.metric(
        "Blended PD Probability",
        f"{blended_pct:.1f}%",
        delta="High risk" if is_pd else "Low risk",
        delta_color="inverse" if is_pd else "normal"
    )

    # ── Severity
    st.metric("Severity", severity)

    # ── Other details in an expander ──
    with st.expander("Show individual model results", expanded=False):
        m1w = results["M1_weight"]; m2w = results["M2_weight"]; total_w = m1w + m2w
        st.markdown(
            f"""
            ### Ensemble Weight Breakdown
            | | Binary Model | XGBoost |
            |---|---|---|
            | **PD Probability** | {results["pd_prob"]*100:.1f}% | {results["xgb_pd_prob"]*100:.1f}% |
            | **Accuracy (fixed)** | {BINARY_MODEL_ACCURACY*100:.0f}% | {XGB_MODEL_ACCURACY*100:.0f}% |
            | **Confidence (this sample)** | {results["pd_prob"]*100:.1f}% | {results["xgb_conf"]*100:.1f}% |
            | **Total weight** | {m1w:.3f} ({m1w/total_w*100:.1f}%) | {m2w:.3f} ({m2w/total_w*100:.1f}%) |

            **Blended formula:** `({m1w:.3f} × {results["pd_prob"]*100:.1f}% + {m2w:.3f} × {results["xgb_pd_prob"]*100:.1f}%) / {total_w:.3f} = {blended_pct:.1f}%`
            """
        )

        st.markdown("### Individual Model Outputs")
        col1, col2, col3 = st.columns(3)
        col1.metric("Binary Model", f"{results['pd_prob']*100:.1f}%", delta=results["binary_label"])
        col2.metric("XGBoost Label", results["xgb_label"],
                    delta=f"{results['xgb_conf']*100:.1f}% confidence")
        col3.metric("XGBoost PD Prob", f"{results['xgb_pd_prob']*100:.1f}%")

def render_patient_form(form_key):
    st.markdown('<p class="section-header">Patient Information</p>', unsafe_allow_html=True)
    with st.form(form_key):
        col_a, col_b = st.columns(2)
        with col_a:
            name   = st.text_input("Patient Name", placeholder="Doe, John")
            age    = st.number_input("Age", min_value=0, max_value=120, step=1)
            gender = st.selectbox("Gender", ["Male", "Female", "Other"])
        with col_b:
            ethnicity  = st.selectbox("Ethnicity",
                ["African American", "Asian", "Caucasian", "Native American",
                 "Hispanic", "White", "Other"])
            weight     = st.number_input("Weight (kg)", min_value=0.0, step=0.1)
            medication = st.selectbox("Medication State", ["ON", "OFF"], index=0)

        submitted = st.form_submit_button("Save Session", use_container_width=True)

    patient_info = {
        "patient_name": name.strip(), "age": age, "gender": gender,
        "ethnicity": ethnicity, "weight_kg": weight, "medication_state": medication
    }
    return submitted, patient_info


# ======================================================
# ================== TABS =============================
# ======================================================
tab1, tab2 = st.tabs(["Gait Analysis", "Patient Tracking"])

# ──────────────────────────────────────────────────────
# TAB 1 — GAIT ANALYSIS
# ──────────────────────────────────────────────────────
with tab1:
    mode = st.radio("**Choose Input Method:**",
                    ["Upload gait file", "Live sensor collection"], horizontal=True)

    # ── UPLOAD MODE ───────────────────────────────────────────────────────
    if mode == "Upload gait file":
        uploaded_file = st.file_uploader("Upload gait .txt file", type=["txt"])

        if uploaded_file:
            with st.spinner("Analysing gait data..."):
                df, ds = calculate_COP(uploaded_file)
                results = run_pd_inference(df)

                # Build gait cycle figure from the raw (pre-COP) data.
                # calculate_COP returns a df with COP columns appended;
                # columns 0–18 still hold the original sensor layout.
                gait_fig = make_gait_cycle_figure(df)

            # ── Row 1: COP + Velocity ─────────────────────────────────────
            st.markdown('<p class="section-header">Gait Visualisation</p>',
                        unsafe_allow_html=True)
            col1, col2 = st.columns(2, gap="large")
            with col1:
                fig = make_cop_figure(df)
                st.plotly_chart(fig, use_container_width=True)
            with col2:
                fig = make_velocity_figure(df[25].values.tolist())
                st.plotly_chart(fig, use_container_width=True)

            # ── Row 2: Gait cycle force plot (full width) ─────────────────
            if gait_fig is not None:
                st.plotly_chart(gait_fig, use_container_width=True)
            else:
                st.info("Not enough gait cycles detected to plot force vs cycle phase.")

            st.markdown("---")
            render_results_section(results)
            st.markdown("---")
            submitted, patient_info = render_patient_form("patient_form_file")
            if submitted and patient_info["patient_name"]:
                save_patient_session(patient_info, results, mode)

    # ── LIVE MODE ──────────────────────────────────────────────────────────
    if mode == "Live sensor collection":
        if "live_ser_left" not in st.session_state:
            st.session_state.live_ser_left = None
        if "live_ser_right" not in st.session_state:
            st.session_state.live_ser_right = None

        duration = st.slider("Collection duration (seconds)", 5, 180, 30)

        col_btn, col_disc, _ = st.columns([1, 1, 2])
        with col_btn:
            start_live = st.button("Start Live Collection", type="primary",
                                   use_container_width=True)
        with col_disc:
            disconnect_live = st.button("Disconnect devices", use_container_width=True,
                                        help="Close Bluetooth connections so you can start fresh or reconnect later.")
        st.caption("Connection is kept open between collections so you can run multiple recordings without re-pairing. Use **Disconnect devices** when finished.")

        if disconnect_live and (st.session_state.live_ser_left is not None or st.session_state.live_ser_right is not None):
            try:
                if st.session_state.live_ser_left is not None and getattr(st.session_state.live_ser_left, "is_open", False):
                    st.session_state.live_ser_left.close()
                if st.session_state.live_ser_right is not None and getattr(st.session_state.live_ser_right, "is_open", False):
                    st.session_state.live_ser_right.close()
            except Exception:
                pass
            st.session_state.live_ser_left = None
            st.session_state.live_ser_right = None
            st.info("Devices disconnected. Reconnect in system Bluetooth settings if you want to run another collection.")

        if start_live:
            st.markdown("---")
            st.markdown('<p class="section-header">Live Data Collection</p>',
                        unsafe_allow_html=True)

            live_container = st.container()
            live_progress  = live_container.progress(0)
            live_time      = live_container.empty()

            st.markdown("")

            chart_col1, chart_col2 = live_container.columns([1, 1])
            with chart_col1:
                st.markdown("**Force Sum**")
                live_chart = st.line_chart(pd.DataFrame(columns=["Sum Left", "Sum Right"]))
            with chart_col2:
                st.markdown("**COP Trajectory**")
                live_cop_chart = st.empty()

            st.markdown("")

            table_col1, table_col2 = live_container.columns(2)
            with table_col1:
                st.markdown("**Left Foot Forces**")
                live_left = st.empty()
            with table_col2:
                st.markdown("**Right Foot Forces**")
                live_right = st.empty()

            # ── Get or open serial ports (keep open between collections to avoid re-pairing) ──
            need_open = (
                st.session_state.live_ser_left is None or st.session_state.live_ser_right is None
                or not getattr(st.session_state.live_ser_left, "is_open", True)
                or not getattr(st.session_state.live_ser_right, "is_open", True)
            )
            if need_open:
                try:
                    if st.session_state.live_ser_left is not None:
                        try:
                            st.session_state.live_ser_left.close()
                        except Exception:
                            pass
                    if st.session_state.live_ser_right is not None:
                        try:
                            st.session_state.live_ser_right.close()
                        except Exception:
                            pass
                    st.session_state.live_ser_left = serial.Serial(SERIAL_PORT_LEFT,  BAUD_RATE, timeout=SERIAL_TIMEOUT)
                    st.session_state.live_ser_right = serial.Serial(SERIAL_PORT_RIGHT, BAUD_RATE, timeout=SERIAL_TIMEOUT)
                    time.sleep(1.0)
                except serial.SerialException as e:
                    st.session_state.live_ser_left = None
                    st.session_state.live_ser_right = None
                    st.error(f"Cannot open serial ports: {e}. Check that both devices are paired and connected (e.g. in Bluetooth settings).")
                    st.stop()

            # ── Collect ───────────────────────────────────────────────────
            raw_df, cop_x, cop_y, velocities = collect_live_gait_data(
                duration,
                ser_left=st.session_state.live_ser_left,
                ser_right=st.session_state.live_ser_right,
            )
            live_progress.empty()
            st.success("Collection complete!")

            # ── Save raw data ─────────────────────────────────────────────
            col_names = (
                ["timestamp"]
                + [f"L{i}" for i in range(8)]
                + [f"R{i}" for i in range(8)]
                + ["sum_left", "sum_right"]
            )
            raw_df.columns = col_names
            txt_bytes = raw_df.to_csv(sep="\t", index=False, header=False).encode("utf-8")
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            st.download_button(
                label="Download raw sensor data (.txt)",
                data=txt_bytes,
                file_name=f"gait_raw_{ts}.txt",
                mime="text/plain",
            )

            # ── Compute COP dataframe first ───────────────────────────────
            with st.spinner("Processing gait data…"):
                csv_string = raw_df.to_csv(sep="\t", index=False, header=False)
                file_like = StringIO(csv_string)
                df_cop, ds = calculate_COP(file_like)

            # ── Complete visualisation: COP + velocity ────────────────────
            st.markdown("---")
            st.markdown('<p class="section-header">Complete Gait Visualisation</p>',
                        unsafe_allow_html=True)

            col1, col2 = st.columns(2, gap="large")
            with col1:
                fig = make_cop_figure(df_cop)
                st.plotly_chart(fig, use_container_width=True)
            with col2:
                fig = make_velocity_figure(velocities)
                st.plotly_chart(fig, use_container_width=True)

            # ── Gait cycle force plot ─────────────────────────────────────
            df_raw_indexed = pd.read_csv(
                StringIO(raw_df.to_csv(sep="\t", index=False, header=False)),
                sep="\t", header=None
            ).apply(pd.to_numeric, errors="coerce").fillna(0)

            gait_fig = make_gait_cycle_figure(df_raw_indexed)

            # Rebuild integer-indexed df for gait cycle analysis
            df_raw_indexed = pd.read_csv(
                StringIO(raw_df.to_csv(sep="\t", index=False, header=False)),
                sep="\t", header=None
            ).apply(pd.to_numeric, errors="coerce").fillna(0)

            gait_fig = make_gait_cycle_figure(df_raw_indexed)

            if gait_fig is not None:
                st.plotly_chart(gait_fig, use_container_width=True)
            else:
                st.info("Not enough gait cycles detected to plot force vs cycle phase.")

            # ── ML Inference ──────────────────────────────────────────────
            with st.spinner("Running ML inference..."):
                results = run_pd_inference(df_cop)

            st.markdown("---")
            render_results_section(results)
            st.markdown("---")
            submitted, patient_info = render_patient_form("patient_form_live")
            if submitted and patient_info["patient_name"]:
                save_patient_session(patient_info, results, mode)


# ──────────────────────────────────────────────────────
# TAB 2 — PATIENT TRACKING
# ──────────────────────────────────────────────────────
with tab2:
    st.markdown('<p class="section-header">Track Patient Longitudinal Data</p>',
                unsafe_allow_html=True)
    patient_name = st.text_input("Patient Name (Tab2)", placeholder="Doe, John")

    if patient_name.strip():
        dbname          = get_database()
        collection_name = dbname["patients"]
        patient_doc     = collection_name.find_one({"patient_name": patient_name.strip()})

        if patient_doc is None:
            st.warning("Patient not found.")
        else:
            all_sessions = patient_doc.get("sessions", [])
            if all_sessions:
                all_sessions.sort(key=lambda s: s["timestamp"])

                df_long = pd.DataFrame(all_sessions)
                df_long["Timestamp"] = pd.to_datetime(df_long["timestamp"])
                df_long = df_long.set_index("Timestamp").sort_index()

                med_states = df_long["medication_state"].tolist()
                timestamps = df_long.index.tolist()

                def add_med_shading(fig, timestamps, med_states):
                    if len(timestamps) < 2:
                        return fig
                    for i in range(len(timestamps)):
                        t = timestamps[i]
                        x0 = t - (timestamps[1] - timestamps[0]) / 2 if i == 0 \
                             else t - (t - timestamps[i - 1]) / 2
                        x1 = t + (timestamps[-1] - timestamps[-2]) / 2 if i == len(timestamps) - 1 \
                             else t + (timestamps[i + 1] - t) / 2
                        fig.add_vrect(
                            x0=x0, x1=x1,
                            fillcolor="green" if med_states[i] == "ON" else "red",
                            opacity=0.12, layer="below", line_width=0
                        )
                    return fig

                def make_feature_chart(feature_col, label, color, y_format=None):
                    if feature_col not in df_long.columns:
                        return None
                    vals = pd.to_numeric(df_long[feature_col], errors="coerce")
                    fig  = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=timestamps, y=vals,
                        mode="lines+markers", name=label,
                        line=dict(color=color, width=2), marker=dict(size=7)
                    ))
                    add_med_shading(fig, timestamps, med_states)
                    fig.update_layout(
                        yaxis_title=label, xaxis_title="Session",
                        template="plotly_white", height=280,
                        margin=dict(t=30, b=30, l=40, r=20), showlegend=False
                    )
                    if y_format:
                        fig.update_yaxes(tickformat=y_format)
                    return fig

                # ── PD Classification ─────────────────────────────────────
                st.markdown('<p class="section-header">PD Classification</p>',
                            unsafe_allow_html=True)
                fig = make_feature_chart("blended_prob", "Blended Ensemble Probability",
                                         "#60a5fa", ".0%")
                if fig:
                    fig.add_hline(y=0.5, line_dash="dash", line_color="#f87171",
                                  annotation_text="Decision threshold (0.5)",
                                  annotation_position="top left",
                                  annotation_font_color="#f87171")
                    st.plotly_chart(fig, use_container_width=True)

                if "pd_prob" in df_long.columns and "xgb_pd_prob" in df_long.columns:
                    fig = go.Figure()
                    for col_name, label, color, dash in [
                        ("pd_prob",      "Binary Model",      "#34d399", "dot"),
                        ("xgb_pd_prob",  "XGBoost",           "#fb923c", "dot"),
                        ("blended_prob", "Ensemble (blended)","#60a5fa", "solid"),
                    ]:
                        fig.add_trace(go.Scatter(
                            x=timestamps,
                            y=pd.to_numeric(df_long[col_name], errors="coerce"),
                            mode="lines+markers", name=label,
                            line=dict(color=color, width=3 if dash == "solid" else 2, dash=dash),
                            marker=dict(size=8 if dash == "solid" else 6)
                        ))
                    fig.add_hline(y=0.5, line_dash="dash", line_color="#f87171", opacity=0.6)
                    add_med_shading(fig, timestamps, med_states)
                    fig.update_layout(
                        yaxis_title="PD Probability", xaxis_title="Session",
                        height=320, margin=dict(t=30, b=30, l=40, r=20),
                        legend=dict(orientation="h", y=-0.25, font=dict(color=_AXIS_COLOR)),
                        paper_bgcolor=_CARD_BG, plot_bgcolor=_CARD_BG,
                        font=dict(color=_AXIS_COLOR),
                    )
                    fig.update_yaxes(tickformat=".0%", gridcolor=_GRID_COLOR, color=_AXIS_COLOR)
                    fig.update_xaxes(gridcolor=_GRID_COLOR, color=_AXIS_COLOR)
                    st.plotly_chart(fig, use_container_width=True)

                if "xgb_label" in df_long.columns:
                    label_map = {lbl: i for i, lbl in enumerate(df_long["xgb_label"].unique())}
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=timestamps,
                        y=df_long["xgb_label"].map(label_map),
                        mode="lines+markers",
                        text=df_long["xgb_label"],
                        hovertemplate="%{text}<extra></extra>",
                        line=dict(color="#60a5fa", width=2), marker=dict(size=8)
                    ))
                    add_med_shading(fig, timestamps, med_states)
                    fig.update_layout(
                        yaxis=dict(tickvals=list(label_map.values()),
                                   ticktext=list(label_map.keys()),
                                   title="XGBoost Label"),
                        xaxis_title="Session",
                        paper_bgcolor=_CARD_BG, plot_bgcolor=_CARD_BG,
                        font=dict(color=_AXIS_COLOR),
                        height=280, margin=dict(t=30, b=30, l=80, r=20),
                        showlegend=False
                    )
                    fig.update_xaxes(gridcolor=_GRID_COLOR, color=_AXIS_COLOR)
                    fig.update_yaxes(gridcolor=_GRID_COLOR, color=_AXIS_COLOR)
                    st.plotly_chart(fig, use_container_width=True)

                # ── COP Spatial Features ──────────────────────────────────
                st.markdown('<p class="section-header">Centre of Pressure — Spatial</p>',
                            unsafe_allow_html=True)
                col1, col2, col3 = st.columns(3)
                for idx, (feat, label, color) in enumerate([
                    ("std_x",        "COP Std X (mm)",    "#1f77b4"),
                    ("std_y",        "COP Std Y (mm)",    "#ff7f0e"),
                    ("rms_x",        "COP RMS X (mm)",    "#2ca02c"),
                    ("mean_y",       "COP Mean Y (mm)",   "#d62728"),
                    ("range_y",      "COP Range Y (mm)",  "#9467bd"),
                    ("path_length",  "Path Length (mm)",  "#8c564b"),
                ]):
                    with [col1, col2, col3][idx % 3]:
                        f = make_feature_chart(feat, label, color)
                        if f:
                            st.plotly_chart(f, use_container_width=True)

                st.markdown("---")

                # ── Gait Dynamics ─────────────────────────────────────────
                st.markdown('<p class="section-header">Gait Dynamics</p>',
                            unsafe_allow_html=True)
                col1, col2, col3 = st.columns(3)
                for idx, (feat, label, color) in enumerate([
                    ("mean_velocity", "Mean COP Velocity (mm/s)", "#17becf"),
                    ("max_velocity",  "Max COP Velocity (mm/s)",  "#bcbd22"),
                    ("std_velocity",  "Velocity Std Dev (mm/s)",  "#e377c2"),
                ]):
                    with [col1, col2, col3][idx]:
                        f = make_feature_chart(feat, label, color)
                        if f:
                            st.plotly_chart(f, use_container_width=True)

                st.markdown("---")

                # ── Movement Complexity ───────────────────────────────────
                st.markdown('<p class="section-header">Movement Complexity</p>',
                            unsafe_allow_html=True)
                col1, col2 = st.columns(2)
                with col1:
                    f = make_feature_chart("jerk_std", "Jerk Std Dev", "#FF4B4B")
                    if f:
                        st.plotly_chart(f, use_container_width=True)
                with col2:
                    f = make_feature_chart("weight_kg", "Body Weight (kg)", "#667eea")
                    if f:
                        st.plotly_chart(f, use_container_width=True)

                st.info("Green shading = medication ON  |  Red shading = medication OFF")

                with st.expander("View All Sessions (raw data)"):
                    display_cols = [c for c in df_long.reset_index().columns
                                    if c not in ("_id", "sessions")]
                    st.dataframe(df_long.reset_index()[display_cols], use_container_width=True)

            else:
                st.info("No sessions recorded for this patient yet.")
