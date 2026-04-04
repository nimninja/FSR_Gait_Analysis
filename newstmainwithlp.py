#IMPORT VARIOUS REQUIREMENTS
import argparse
import csv
import os
import glob
import threading
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import time
import serial
from serial.tools import list_ports as _list_ports_mod
import plotly.graph_objects as go
from io import StringIO
from scipy.interpolate import interp1d
from scipy.signal import butter, sosfiltfilt
from MONGODBGET import get_database
from copscratch import calculate_COP, COP_features_foot, double_support #copscratch file with COP and double support functions, saved in dir
import datetime

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

#ACQUISITION MODES
ACQ_HIGH = "High power: continuous 100Hz stream"
ACQ_LOW  = "Low power: 1min @100Hz sample + 50s Bluetooth burst"

#LOAD ML MODEL
def _find_model(*candidates):
    for name in candidates:
        for base in (_SCRIPT_DIR, os.getcwd()):
            p = os.path.normpath(os.path.join(base, name))
            if os.path.isfile(p):
                return p
    raise FileNotFoundError(
        f"Model file not found. Tried: {list(candidates)} under {_SCRIPT_DIR!r} and cwd."
    )


#PER FOOT COP COMPUTATION
def compute_per_foot_cop(df):
    cop_l_x, cop_l_y = [], []
    cop_r_x, cop_r_y = [], []

    for _, row in df.iterrows():
        fl = row[1:9].values
        fr = row[9:17].values

        sum_l = np.sum(fl) #sum of left forces
        sum_r = np.sum(fr) #sum of right forces

        if sum_l > 0:
            #COP Calculation
            lx = sum(fl[i] * l[i][0] for i in range(8)) / sum_l
            ly = sum(fl[i] * l[i][1] for i in range(8)) / sum_l
        else:
            lx, ly = np.nan, np.nan

        if sum_r > 0:
            #COP Calculation
            rx = sum(fr[i] * r[i][0] for i in range(8)) / sum_r
            ry = sum(fr[i] * r[i][1] for i in range(8)) / sum_r
        else:
            rx, ry = np.nan, np.nan
        cop_l_x.append(lx)
        cop_l_y.append(ly)
        cop_r_x.append(rx)
        cop_r_y.append(ry)

    return cop_l_x, cop_l_y, cop_r_x, cop_r_y

#BUTTERWORTH LOW PASS FILTER
FILTER_CUTOFF_HZ = 10.0
FILTER_ORDER     = 3

def lowpass_filter(signal, cutoff=FILTER_CUTOFF_HZ, fs=None, order=FILTER_ORDER):
    if fs is None:
        fs = LIVE_SAMPLE_RATE_HZ 
    sos = butter(order, cutoff, btype="low", fs=fs, output="sos")
    return sosfiltfilt(sos, signal)


def filter_raw_df(df):
    df = df.copy()
    """
    sensor_cols = [f"L{i}" for i in range(8)] + [f"R{i}" for i in range(8)]
    for col in sensor_cols:
        df[col] = np.maximum(lowpass_filter(df[col].values), 0.0)
    df["sum_left"]  = df[[f"L{i}" for i in range(8)]].sum(axis=1)
    df["sum_right"] = df[[f"R{i}" for i in range(8)]].sum(axis=1)
    """
    return df

#STREAMLIT STYLE AND FORMATTING
st.set_page_config(page_title="GaitSense", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
    <style>
    html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] { background-color: #0e0e0e !important; }
    .main, section.main > div { background-color: #0e0e0e !important; padding: 2rem; min-height: 100vh; }
    [data-testid="block-container"] { background-color: #0e0e0e !important; }
    .main-title { font-size: 3.8rem; font-weight: 900; text-align: center; color: #7eb8f7; letter-spacing: -1px; text-shadow: 0 0 40px rgba(96,165,250,0.35); margin-bottom: 0.3rem; }
    .subtitle { text-align: center; color: rgba(200,200,220,0.75); font-size: 1.1rem; letter-spacing: 3px; text-transform: uppercase; margin-bottom: 2.5rem; }
    .section-header { font-size: 1.4rem; font-weight: 700; color: #60a5fa; margin: 1.5rem 0 1rem 0; border-bottom: 2px solid #1e3a5f; padding-bottom: 0.4rem; }
    div[data-testid="stMetric"] { background: #0f1b2d !important; border-radius: 16px; padding: 1.2rem 1.5rem !important; box-shadow: 0 4px 20px rgba(0,0,0,0.5); border-top: 3px solid #1d4ed8; transition: transform 0.2s ease; }
    div[data-testid="stMetric"]:hover { transform: translateY(-3px); box-shadow: 0 8px 28px rgba(29,78,216,0.3); }
    div[data-testid="stMetricValue"] { font-size: 2rem !important; font-weight: 800 !important; color: #60a5fa !important; }
    div[data-testid="stMetricLabel"] { font-size: 0.82rem !important; font-weight: 600 !important; color: #9ca3af !important; text-transform: uppercase; letter-spacing: 0.5px; }
    div[data-testid="stMetricDelta"] svg { display: none; }
    div[data-testid="stMetricDelta"] { font-size: 0.8rem !important; }
    .stButton > button { background: linear-gradient(135deg, #1d4ed8 0%, #1e40af 100%); color: white; font-weight: 700; border-radius: 12px; padding: 0.75rem 2.5rem; border: none; box-shadow: 0 4px 18px rgba(29,78,216,0.5); transition: all 0.25s ease; font-size: 1.05rem; }
    .stButton > button:hover { transform: translateY(-3px); box-shadow: 0 8px 24px rgba(29,78,216,0.65); }
    .stButton > button:active { transform: translateY(0px); }
    .stRadio > label, .stRadio > label p { color: #e2e8f0 !important; font-weight: 700 !important; font-size: 1.1rem !important; }
    div[role="radiogroup"] { background: #0f1b2d !important; padding: 0.9rem 1.4rem; border-radius: 14px; border: 1px solid #1e3a5f; box-shadow: 0 3px 12px rgba(0,0,0,0.4); gap: 0.5rem; }
    div[role="radiogroup"] label, div[role="radiogroup"] label p, div[role="radiogroup"] label span { color: #93c5fd !important; font-weight: 600 !important; font-size: 1rem !important; }
    .stFileUploader, [data-testid="stFileUploader"] { background: #0f1b2d !important; padding: 1.5rem; border-radius: 14px; border: 1px dashed #1e3a5f !important; }
    [data-testid="stFileUploader"] label, [data-testid="stFileUploader"] p, [data-testid="stFileUploader"] span { color: #93c5fd !important; }
    .stSlider > label, .stSlider > label p { color: #e2e8f0 !important; }
    .stSlider [data-testid="stTickBarMin"], .stSlider [data-testid="stTickBarMax"] { color: #9ca3af !important; }
    div[data-testid="stForm"] { background: #0f1b2d !important; border-radius: 18px; padding: 2rem !important; box-shadow: 0 6px 30px rgba(0,0,0,0.5); border: 1px solid #1e3a5f; }
    div[data-testid="stForm"] label, div[data-testid="stForm"] label p { color: #93c5fd !important; font-weight: 600 !important; }
    .stTextInput input, .stNumberInput input { background: #0e0e0e !important; color: #e2e8f0 !important; border: 1.5px solid #1e3a5f !important; border-radius: 10px !important; }
    .stTextInput input:focus, .stNumberInput input:focus { border-color: #1d4ed8 !important; box-shadow: 0 0 0 3px rgba(29,78,216,0.25) !important; }
    .stSelectbox > div > div { background: #0e0e0e !important; color: #e2e8f0 !important; border: 1.5px solid #1e3a5f !important; border-radius: 10px !important; }
    div[data-testid="stPlotlyChart"] { background: #0f1b2d; border-radius: 16px; padding: 0.5rem; box-shadow: 0 4px 20px rgba(0,0,0,0.4); border: 1px solid #1e3a5f; }
    .stAlert { border-radius: 12px !important; border: none !important; background: #0f1b2d !important; }
    .stAlert p { color: #e2e8f0 !important; }
    [data-testid="stTabs"] > div:first-child { background: transparent !important; border-bottom: 1px solid #1e3a5f !important; }
    button[data-baseweb="tab"] { font-weight: 700 !important; font-size: 1rem !important; color: #9ca3af !important; background: transparent !important; }
    button[data-baseweb="tab"][aria-selected="true"] { color: #60a5fa !important; border-bottom: 3px solid #1d4ed8 !important; }
    hr { border-color: #1e3a5f !important; }
    div[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="main-title">GaitSense</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">AI-Powered Gait Analysis & Parkinson\'s Detection</p>', unsafe_allow_html=True)

#LIVE COLLECTION CONSTANTS
V_IN = 3.3
R_FIXED = 10000.0
BAUD_RATE = 115200
SERIAL_TIMEOUT = 1
LIVE_SAMPLE_RATE_HZ = 100
SAMPLE_INTERVAL = 1.0 / LIVE_SAMPLE_RATE_HZ
SERIAL_PORT_LEFT = "/dev/tty.GaitSenseESP3214"
SERIAL_PORT_RIGHT = "/dev/tty.GaitSenseESP3215"
SERIAL_OPEN_STAGGER_SEC = 1
NUM_SENSORS = 8
ADC_MAX = 4095
SORT_ORDER_LEFT = [5,4,6,3,7,2,0,1]
SORT_ORDER_RIGHT = [5,6,4,7,3,0,2,1]
LIVE_UI_UPDATE_INTERVAL_DEFAULT = 0.25
FORCE_LASER_THRESHOLD = 150.0


def _enumerate_serial_ports():
    """Return list of ListPortInfo (may be empty if no adapters or scan fails)."""
    try:
        return list(_list_ports_mod.comports())
    except Exception:
        return []


def _serial_port_dropdown_label(info):
    d = info.device
    desc = (info.description or "").strip() or "Serial device"
    return f"{desc} — {d}"

#DEFINE FSR LOCATIONS ON THE FOOT
l = [(-500, -800), (-700, -400), (-300, -400), (-700, 0), (-300, 0), (-700, 400), (-300, 400), (-500, 800)]
r = [(500, -800), (700, -400), (300, -400), (700, 0), (300, 0), (700, 400), (300, 400), (500, 800)]


def _foot_buffer_to_csv_bytes(buf):
    bio = StringIO()
    w = csv.writer(bio)
    w.writerow(["timestamp_unix"] + [f"s{i}" for i in range(NUM_SENSORS)])
    for t, v in sorted(buf, key=lambda x: x[0]):
        w.writerow([float(t)] + [float(v[i]) for i in range(NUM_SENSORS)])
    return bio.getvalue().encode("utf-8")


_COL_TIME      = 0
_COL_SUM_LEFT  = 17
_COL_SUM_RIGHT = 18
_FS            = 100
_N_PHASE       = 101

_DARK_BG    = '#0e0e0e'
_CARD_BG    = '#0f1b2d'
_GRID_COLOR = 'rgba(96,165,250,0.1)'
_ZERO_COLOR = 'rgba(96,165,250,0.2)'
_AXIS_COLOR = '#94a3b8'
_TITLE_COLOR = '#93c5fd'


def _dark_layout(**extra):
    base = dict(paper_bgcolor=_CARD_BG, plot_bgcolor=_CARD_BG,
                font=dict(color=_AXIS_COLOR), margin=dict(t=50, b=60, l=50, r=20))
    base.update(extra)
    return base

#HEEL STRIKE DETECTION FOR GAIT CYCLE
def _detect_heel_strikes(force, min_cycle_samples=None):
    if min_cycle_samples is None:
        min_cycle_samples = int(0.35 * _FS)
    if not np.any(force > 0):
        return np.array([], dtype=int)
    threshold = max(np.percentile(force[force > 0], 10), 0.05 * np.max(force))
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

#REMOVE BASELINE DRIFT
def _zero_baseline(y):
    y = np.asarray(y, dtype=float)
    return y - np.linspace(y[0], y[-1], len(y))

#ENSURE ALL VALUES ARE POSITIVE
def _to_positive(y):
    y = np.asarray(y, dtype=float)
    return y - np.min(y)

#CONVERT GAIT CYCLES TO % GAIT CYCLE
def _cycles_to_phase_force(df_raw, strike_indices, col, n_phase=_N_PHASE, max_cycle_duration=None):
    phase  = np.linspace(0, 100, n_phase)
    t_arr  = df_raw[_COL_TIME].values
    f_arr  = df_raw[col].values
    cycles = []
    for k in range(len(strike_indices) - 1):
        i0, i1 = strike_indices[k], strike_indices[k + 1]
        if i1 - i0 < 10:
            continue
        t_seg    = t_arr[i0:i1]
        duration = t_seg[-1] - t_seg[0]
        if duration <= 0:
            continue
        if max_cycle_duration is not None and duration > max_cycle_duration:
            continue
        t_norm = (t_seg - t_seg[0]) / duration * 100
        fi = interp1d(t_norm, f_arr[i0:i1], kind="linear",
                      bounds_error=False, fill_value=(f_arr[i0], f_arr[i1 - 1]))
        cycles.append(fi(phase))
    if not cycles:
        return phase, np.zeros((0, n_phase))
    return phase, np.vstack(cycles)


def _compute_gait_cycle_stats(df_raw):
    if df_raw.shape[1] < 19:
        return None
    sum_left  = df_raw[_COL_SUM_LEFT].values
    sum_right = df_raw[_COL_SUM_RIGHT].values
    t_arr     = df_raw[_COL_TIME].values
    strikes_l = _detect_heel_strikes(sum_left)
    strikes_r = _detect_heel_strikes(sum_right)
    if len(strikes_l) < 2 or len(strikes_r) < 2:
        return None
    stride_t    = np.concatenate([np.diff(t_arr[strikes_l]), np.diff(t_arr[strikes_r])])
    med_stride  = np.median(stride_t)
    std_stride  = np.std(stride_t)
    max_dur     = med_stride + 2.0 * std_stride if std_stride > 0 else None
    phase, left_mat  = _cycles_to_phase_force(df_raw, strikes_l, _COL_SUM_LEFT,  max_cycle_duration=max_dur)
    _,     right_mat = _cycles_to_phase_force(df_raw, strikes_r, _COL_SUM_RIGHT, max_cycle_duration=max_dur)
    if left_mat.shape[0] == 0 or right_mat.shape[0] == 0:
        return None
    def norm_rows(mat):
        return np.array([_to_positive(_zero_baseline(row)) for row in mat])
    left_norm  = norm_rows(left_mat)
    right_norm = norm_rows(right_mat)
    mean_left  = left_norm.mean(axis=0);  mean_right = right_norm.mean(axis=0)
    std_left   = left_norm.std(axis=0);   std_right  = right_norm.std(axis=0)
    mean_total = mean_left + mean_right
    std_total  = np.sqrt(std_left ** 2 + std_right ** 2)
    return {
        "phase": phase, "mean_left": mean_left, "mean_right": mean_right,
        "mean_total": mean_total, "std_left": std_left, "std_right": std_right,
        "std_total": std_total, "n_left": left_norm.shape[0], "n_right": right_norm.shape[0],
        "mean_stride_t": float(np.mean(stride_t)),
    }

#PLOT GAIT CYCLE GRAPH
def make_gait_cycle_figure(df_raw):
    stats = _compute_gait_cycle_stats(df_raw)
    if stats is None:
        return None
    phase      = stats["phase"]
    n_left     = stats["n_left"];  n_right = stats["n_right"]
    stride_str = f"{stats['mean_stride_t']:.3f} s"
    fig = go.Figure()
    upper = stats["mean_total"] + stats["std_total"]
    lower = np.maximum(0, stats["mean_total"] - stats["std_total"])
    fig.add_trace(go.Scatter(x=np.concatenate([phase, phase[::-1]]),
                             y=np.concatenate([upper, lower[::-1]]),
                             fill="toself", fillcolor="rgba(96,165,250,0.12)",
                             line=dict(color="rgba(0,0,0,0)"), hoverinfo="skip",
                             showlegend=False, name="Total ± 1 SD"))
    fig.add_trace(go.Scatter(x=phase, y=stats["mean_total"], mode="lines",
                             line=dict(color="#60a5fa", width=2.5),
                             name=f"Total (n≈{max(n_left, n_right)} cycles)"))
    fig.add_trace(go.Scatter(x=phase, y=stats["mean_left"], mode="lines",
                             line=dict(color="#34d399", width=1.8, dash="dot"),
                             name=f"Left  (n={n_left})"))
    fig.add_trace(go.Scatter(x=phase, y=stats["mean_right"], mode="lines",
                             line=dict(color="#fb923c", width=1.8, dash="dot"),
                             name=f"Right (n={n_right})"))
    fig.add_vline(x=60, line=dict(color="rgba(148,163,184,0.35)", width=1, dash="dash"),
                  annotation_text="Toe-off ~60%",
                  annotation_font=dict(color="#94a3b8", size=10),
                  annotation_position="top right")
    fig.update_layout(
        title=dict(text=f"Average Force vs Gait Cycle  ·  mean stride {stride_str}",
                   font=dict(size=15, color=_TITLE_COLOR), x=0.5),
        xaxis=dict(title="Gait Cycle (%)", range=[0, 100], showgrid=True,
                   gridcolor=_GRID_COLOR, color=_AXIS_COLOR, zeroline=False),
        yaxis=dict(title="Force (N)", rangemode="tozero", showgrid=True,
                   gridcolor=_GRID_COLOR, color=_AXIS_COLOR),
        legend=dict(orientation="h", y=-0.22, font=dict(color=_AXIS_COLOR, size=11)),
        height=420, **_dark_layout())
    return fig

#ANALOG TO VGRF CONVERSIONS
def analog_to_resistance(val):
    if val <= 0: return float("inf")
    v_out = val * V_IN / 4095.0
    return R_FIXED * (V_IN / v_out - 1)


def resistance_to_force(res):
    if res <= 0 or res == float("inf"): return 0.0
    conductance = 1.0 / (res / 1000.0)
    slope = (50 - 10) / (0.25 - 0.05)
    intercept = 10 - slope * 0.05
    return max(0, 681 * conductance)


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
    if vals.size == NUM_SENSORS:
        return None, np.clip(vals, 0, ADC_MAX)          # HP mode: 8 values
    if vals.size == NUM_SENSORS + 1:
        seq = int(vals[0])
        sensors = vals[1:]
        if np.any(sensors < 0):
            return None, None
        return seq, np.clip(sensors, 0, ADC_MAX)        # LP mode: seq + 8 values
    return None, None

#MULTITHREADING PER ESP32
class _SerialBag:
    def __init__(self):
        self._lock = threading.Lock()
        self._ports = []

    def add(self, ser):
        with self._lock:
            self._ports.append(ser)

    def close_all(self):
        with self._lock:
            for s in self._ports:
                try:
                    if s.is_open:
                        s.close()
                except Exception:
                    pass


def _buffer_to_time_series(buf):
    """List of (t, vec8) -> (t_arr (n,), V (n,8)) with duplicate times averaged."""
    if not buf:
        return None, None
    buf = sorted(buf, key=lambda x: x[0])
    times = []
    verts = []
    t_cur = buf[0][0]
    v_sum = buf[0][1].copy()
    cnt = 1
    for t, v in buf[1:]:
        if abs(t - t_cur) < 1e-12:
            v_sum += v
            cnt += 1
        else:
            times.append(t_cur)
            verts.append(v_sum / cnt)
            t_cur, v_sum, cnt = t, v.copy(), 1
    times.append(t_cur)
    verts.append(v_sum / cnt)
    return np.array(times, dtype=np.float64), np.vstack(verts)

#INTERPOLATE VALUES TO ENSURE 100 HZ SAMPLING
def _interp_channels(t_src, v_src, t_grid):
    out = np.empty((len(t_grid), v_src.shape[1]), dtype=np.float64)
    for c in range(v_src.shape[1]):
        out[:, c] = np.interp(t_grid, t_src, v_src[:, c])
    return out

#MERGE BOTH LEFT AND RIGHT ESP32 DATA
def _merge_lr_buffers_to_dataframe(left_buf, right_buf, wall_t0, dt=SAMPLE_INTERVAL):
    """100 Hz grid; time column = seconds since wall_t0; forces in N; sums in cols 17–18."""
    tl, Vl = _buffer_to_time_series(left_buf)
    tr, Vr = _buffer_to_time_series(right_buf)
    if tl is None or tr is None:
        raise ValueError("Left or right buffer is empty — check serial connections.")
    t0 = min(float(tl[0]), float(tr[0]))
    t1 = max(float(tl[-1]), float(tr[-1]))
    span = t1 - t0
    if span < 0:
        raise ValueError("Invalid time span in merged buffers.")
    n = max(1, int(round(span / dt)))
    t_grid = t0 + dt * np.arange(n, dtype=np.float64)
    left_i = _interp_channels(tl, Vl, t_grid)
    right_i = _interp_channels(tr, Vr, t_grid)
    rows = []
    for i in range(n):
        li = left_i[i]
        ri = right_i[i]
        sl = float(np.sum(li))
        sr = float(np.sum(ri))
        rows.append([float(t_grid[i] - wall_t0)] + li.tolist() + ri.tolist() + [sl, sr])
    return pd.DataFrame(rows)


def _live_foot_worker(
    ser,
    sort_order,
    stop_event,
    buffer,
    buf_lock,
    state_lock,
    last_sample,
    label,
    serial_bag,
):
    if serial_bag is not None:
        serial_bag.add(ser)
    burst_base = None
    last_seq   = None

    while not stop_event.is_set():
        if not getattr(ser, "is_open", False):
            try:
                ser.open()
                with state_lock:
                    last_sample[label + "_status"] = "Connected! BT Active."
            except Exception:
                time.sleep(1.0)
                continue

        try:
            if getattr(ser, "in_waiting", 0) == 0:
                time.sleep(0.01)
                continue
            raw = ser.readline()
        except Exception:
            try: ser.close()
            except: pass
            with state_lock:
                last_sample[label + "_status"] = "Disconnected (Waiting...)"
            time.sleep(1.0)
            continue

        if stop_event.is_set():
            break
        line = raw.decode("utf-8", errors="replace").strip()
        if not line:
            continue
            
        if line.startswith("STATUS:"):
            msg = line.replace("STATUS:", "")
            with state_lock:
                last_sample[label + "_status"] = msg
            if msg == "RECORDING_START":
                with state_lock:
                    last_sample[label + "_status"] = "Recording 50s locally (BT Idle)..."
            elif msg == "RADIO_OFF_UNTIL_WALK":
                # ESP32 is explicitly tearing down radio to save maximum power.
                try: ser.close()
                except: pass
                with state_lock:
                    last_sample[label + "_status"] = "Asleep (Waiting for walk trigger)"
                # Sleep a bit to prevent Windows zombie connection on immediate reopen
                time.sleep(2.0)
            continue
        if line == "---END---":
            with state_lock:
                last_sample[label + "_end"] = True
            continue

        seq, vl = _parse_sensor_line(line)
        if vl is None:
            continue
        fl = [resistance_to_force(analog_to_resistance(int(v))) for v in vl]
        fl = [fl[i] for i in sort_order]
        fl_arr = np.array(fl, dtype=np.float64)

        t_wall = time.time()

        # LP mode: reconstruct 100Hz sample time from seq
        if seq is not None:
            if last_seq is None or seq < last_seq or seq == 0:
                burst_base = t_wall - (seq * SAMPLE_INTERVAL)
            if burst_base is not None:
                t = burst_base + seq * SAMPLE_INTERVAL
            else:
                t = t_wall
            last_seq = seq
        else:
            t = t_wall
            last_seq   = None
            burst_base = None

        with buf_lock:
            buffer.append((t, fl_arr.copy()))
        with state_lock:
            last_sample[label] = (t, tuple(fl))


def collect_live_gait_data(
    duration=20,
    ser_left=None,
    ser_right=None,
    *,
    sample_interval=None,
    live_progress=None,
    live_time=None,
    live_chart=None,
    live_left=None,
    live_right=None,
    ui_update_interval=LIVE_UI_UPDATE_INTERVAL_DEFAULT,
    hide_all_live_ui=False,
    is_low_power=False,
):
    
    merge_dt = SAMPLE_INTERVAL if sample_interval is None else float(sample_interval)
    own_ports = False
    if ser_left is None or ser_right is None or not getattr(ser_left, "is_open", True) or not getattr(ser_right, "is_open", True):
        ser_left = serial.Serial(SERIAL_PORT_LEFT, BAUD_RATE, timeout=SERIAL_TIMEOUT)
        time.sleep(SERIAL_OPEN_STAGGER_SEC)
        ser_right = serial.Serial(SERIAL_PORT_RIGHT, BAUD_RATE, timeout=SERIAL_TIMEOUT)
        own_ports = True
        time.sleep(1.0)

    ser_left.reset_input_buffer()
    ser_right.reset_input_buffer()
    wall_t0 = time.time()
    start = time.perf_counter()
    t0 = start

    left_buf, right_buf = [], []
    buf_lock = threading.Lock()
    state_lock = threading.Lock()
    last_sample = {"L": None, "R": None}
    stop_event = threading.Event()
    bag = _SerialBag() if own_ports else None

    t_left = threading.Thread(
        target=_live_foot_worker,
        args=(
            ser_left,
            SORT_ORDER_LEFT,
            stop_event,
            left_buf,
            buf_lock,
            state_lock,
            last_sample,
            "L",
            bag,
        ),
        daemon=True,
    )
    t_right = threading.Thread(
        target=_live_foot_worker,
        args=(
            ser_right,
            SORT_ORDER_RIGHT,
            stop_event,
            right_buf,
            buf_lock,
            state_lock,
            last_sample,
            "R",
            bag,
        ),
        daemon=True,
    )
    t_left.start()
    t_right.start()

    cop_x, cop_y, velocities = [], [], [0]
    prev_cop_wall_t = None
    last_ui_refresh = 0.0
    ui_dt = max(float(ui_update_interval), 0.05)
    last_laser_left = None
    last_laser_right = None

    first_end_time = None
    try:
        while True:
            t = time.perf_counter() - t0
            t_wall = time.time() - wall_t0

            if not is_low_power and t >= duration:
                break

            with state_lock:
                Ls = last_sample.get("L")
                Rs = last_sample.get("R")
                L_stat = last_sample.get("L_status", "Waiting...")
                R_stat = last_sample.get("R_status", "Waiting...")
                L_end = last_sample.get("L_end", False)
                R_end = last_sample.get("R_end", False)

            if is_low_power:
                if L_end and R_end:
                    break
                    
                # To handle single-foot testing (e.g. at desk): 
                # If one foot finished but the other didn't, give it only 15s more.
                if L_end or R_end:
                    if first_end_time is None:
                        first_end_time = t_wall
                    elif t_wall - first_end_time > 15.0:
                        break  # Fallback: force exit to process whatever we have
                        break  # Fallback: force exit to process whatever we have

                if t >= 300: # 5 min safety timeout
                    break
                if live_time is not None:
                    # Render statuses from ESP32s
                    live_time.markdown(f"### Low Power Mode Data Collection\n"
                                       f"**Left Foot:** {L_stat}  \n\n"
                                       f"**Right Foot:** {R_stat}")
                time.sleep(0.1)
                continue

            fl = fr = None
            sum_left = sum_right = 0.0
            if Ls is not None and Rs is not None:
                fl = np.asarray(Ls[1], dtype=float)
                fr = np.asarray(Rs[1], dtype=float)
                sum_left, sum_right = float(fl.sum()), float(fr.sum())

                desired_right = b"R1\n" if sum_right > FORCE_LASER_THRESHOLD else b"R0\n"
                desired_left = b"L1\n" if sum_left > FORCE_LASER_THRESHOLD else b"L0\n"
                if desired_right != last_laser_right:
                    try:
                        ser_right.write(desired_right)
                    except Exception:
                        pass
                    last_laser_right = desired_right
                if desired_left != last_laser_left:
                    try:
                        ser_left.write(desired_left)
                    except Exception:
                        pass
                    last_laser_left = desired_left

                total_force = sum_left + sum_right
                if total_force > 0:
                    cop_x_val = sum(fl[i] * l[i][0] for i in range(8)) + sum(fr[i] * r[i][0] for i in range(8))
                    cop_y_val = sum(fl[i] * l[i][1] for i in range(8)) + sum(fr[i] * r[i][1] for i in range(8))
                    cop_x_val /= total_force
                    cop_y_val /= total_force
                    cop_x.append(cop_x_val)
                    cop_y.append(cop_y_val)
                    if len(cop_x) > 1 and prev_cop_wall_t is not None:
                        dtw = t_wall - prev_cop_wall_t
                        dx, dy = cop_x[-1] - cop_x[-2], cop_y[-1] - cop_y[-2]
                        velocities.append(
                            np.sqrt(dx**2 + dy**2) / dtw if dtw > 1e-9 else 0.0
                        )
                    else:
                        velocities.append(0.0)
                    prev_cop_wall_t = t_wall

            if hide_all_live_ui:
                time.sleep(min(0.05, max(0.0, duration - (time.perf_counter() - start))))
                continue

            if t - last_ui_refresh < ui_dt:
                time.sleep(min(0.05, max(0.0, duration - (time.perf_counter() - start))))
                continue

            last_ui_refresh = t
            progress = min(1.0, (time.perf_counter() - start) / duration)
            time_md = f"### ⏱ **{t_wall:.3f}s** wall · {duration}s target"

            if fl is None or fr is None:
                if live_progress is not None:
                    live_progress.progress(progress)
                if live_time is not None:
                    live_time.markdown(time_md + "\n\n*Waiting for both feet…*")
                time.sleep(min(0.05, max(0.0, duration - (time.perf_counter() - start))))
                continue

            t_csv = t_wall
            if live_progress is not None:
                live_progress.progress(progress)
            if live_time is not None:
                live_time.markdown(time_md)

            if live_chart is not None:
                new_entry = pd.DataFrame(
                    {"Time": [t_csv], "Sum Left": [sum_left], "Sum Right": [sum_right]}
                ).set_index("Time")
                live_chart.add_rows(new_entry)

            if live_left is not None and live_right is not None:
                left_data = [[f"L{i+1}", f"{fl[i]:.1f}"] for i in range(8)]
                left_data.append(["**Sum Left**", f"**{sum_left:.1f}**"])
                live_left.dataframe(
                    pd.DataFrame(left_data, columns=["Sensor", "Force (N)"]),
                    use_container_width=True,
                    hide_index=True,
                )
                right_data = [[f"R{i+1}", f"{fr[i]:.1f}"] for i in range(8)]
                right_data.append(["**Sum Right**", f"**{sum_right:.1f}**"])
                live_right.dataframe(
                    pd.DataFrame(right_data, columns=["Sensor", "Force (N)"]),
                    use_container_width=True,
                    hide_index=True,
                )

            time.sleep(min(0.05, max(0.0, duration - (time.perf_counter() - start))))
    finally:
        stop_event.set()
        if bag is not None:
            bag.close_all()
        t_left.join(timeout=5.0)
        t_right.join(timeout=5.0)

    try:
        ser_right.write(b"R0\n")
    except Exception:
        pass
    try:
        ser_left.write(b"L0\n")
    except Exception:
        pass

    try:
        raw_df = _merge_lr_buffers_to_dataframe(left_buf, right_buf, wall_t0, dt=merge_dt)
    except ValueError:
        raw_df = pd.DataFrame()

    left_csv_bytes = _foot_buffer_to_csv_bytes(left_buf)
    right_csv_bytes = _foot_buffer_to_csv_bytes(right_buf)

    if own_ports:
        try:
            ser_left.close()
        except Exception:
            pass
        try:
            ser_right.close()
        except Exception:
            pass

    return raw_df, cop_x, cop_y, velocities, left_csv_bytes, right_csv_bytes


def _session_label(s):
    return s.get("label") or s.get("blended_label") or s.get("binary_label") or "N/A"


def _session_prob(s):
    v = s.get("pd_prob")
    if v is not None:
        return v
    return s.get("blended_prob")


def run_pd_inference(df, dt=0.01):
    ds = double_support(df)
    feats = COP_features_foot(df[23], df[24], ds, dt)
    feats_df = pd.DataFrame([feats])
    st.write(ds)

    # ── Load multistage Extra Trees models ───────────────────────────────────
    binary_clf   = joblib.load(_find_model("exp/ETFINJbinary_pdsdf_model.pkl", "ETFINJbinary_pdsdf_model.pkl"))
    severity_clf = joblib.load(_find_model("exp/ETFINseveritysdf_pd_model.pkl", "ETFINseveritysdf_pd_model.pkl"))
    scaler_bin   = joblib.load(_find_model("exp/ETFINscaler_bisdfnary.pkl", "ETFINscaler_bisdfnary.pkl"))
    scaler_sev   = joblib.load(_find_model("exp/ETFINscaler_sdfseverity.pkl", "ETFINscaler_sdfseverity.pkl"))
    class_names_sev = joblib.load(_find_model("exp/ETFINclass_sdfnames.pkl", "ETFINclass_sdfnames.pkl"))

    binary_features   = ['mean_y', 'double_support_pct', 'std_y', 'rms_y', 'range_y', 'range_x', 'rms_x', 'std_x', 'path_length', 'jerk_std']
    severity_features = ['max_velocity', 'jerk_std', 'path_length', 'std_velocity', 'std_x', 'rms_x', 'mean_y', 'mean_velocity', 'mean_x', 'jerk_mean', 'rms_y', 'double_support_pct', 'std_y', 'range_x', 'range_y']

    # ── Stage 1: Binary PD vs Control ────────────────────────────────────────
    Xb      = scaler_bin.transform(feats_df[binary_features])
    pd_prob = binary_clf.predict_proba(Xb)[0, 1]
    label   = "PD" if pd_prob >= 0.5 else "Control"

    # ── Stage 2: Severity (only when PD) ─────────────────────────────────────
    severity = None
    if label == "PD":
        Xs       = scaler_sev.transform(feats_df[severity_features])
        sev_idx  = severity_clf.predict(Xs)[0]
        severity = class_names_sev[sev_idx]

    return {
        "pd_prob": pd_prob,
        "label": label,
        "severity": severity,
        **feats,
    }


def save_patient_session(patient_info, results, mode):
    dbname          = get_database()
    collection_name = dbname["patients"]
    patient_doc     = collection_name.find_one({"patient_name": patient_info["patient_name"]})
    session_record  = {"timestamp": datetime.datetime.now(), "test_type": mode, **results, **patient_info}

    def convert_numpy(obj):
        if isinstance(obj, dict):        return {k: convert_numpy(v) for k, v in obj.items()}
        if isinstance(obj, list):        return [convert_numpy(v) for v in obj]
        if isinstance(obj, np.generic):  return obj.item()
        return obj

    session_record = convert_numpy(session_record)
    if patient_doc is None:
        collection_name.insert_one({**patient_info, "sessions": [session_record]})
        st.success("New patient added and session recorded.")
    else:
        collection_name.update_one({"_id": patient_doc["_id"]}, {"$push": {"sessions": session_record}})
        st.success("Session recorded for existing patient.")


def make_cop_figure(df):
    cop_l_x, cop_l_y, cop_r_x, cop_r_y = compute_per_foot_cop(df)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cop_l_x, y=cop_l_y, mode="lines", name="Left COP",  line=dict(color="#34d399", width=2)))
    fig.add_trace(go.Scatter(x=cop_r_x, y=cop_r_y, mode="lines", name="Right COP", line=dict(color="#fb923c", width=2)))
    fig.update_layout(title="Per-Foot COP Trajectories", xaxis_title="COP X (mm)", yaxis_title="COP Y (mm)",
                      yaxis=dict(scaleanchor="x", scaleratio=1), height=420)
    return fig


def make_velocity_figure(velocities):
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=velocities, mode="lines", fill="tozeroy",
                             fillcolor="rgba(29,78,216,0.18)", line=dict(color="#60a5fa", width=2),
                             name="Velocity"))
    fig.update_layout(title=dict(text="COP Velocity Over Time", font=dict(size=15, color=_TITLE_COLOR), x=0.5),
                      xaxis_title="Sample", yaxis_title="Velocity (mm/s)",
                      height=420, showlegend=False, **_dark_layout())
    fig.update_xaxes(showgrid=True, gridcolor=_GRID_COLOR, color=_AXIS_COLOR)
    fig.update_yaxes(showgrid=True, gridcolor=_GRID_COLOR, color=_AXIS_COLOR)
    return fig


def render_results_section(results):
    st.markdown('<p class="section-header">ML Inference Results</p>', unsafe_allow_html=True)
    pd_pct   = results["pd_prob"] * 100
    is_pd    = results["label"] == "PD"
    severity = results["severity"] if results["severity"] else "N/A"
    box_color = "#ff9999" if is_pd else "#99ff99"

    st.markdown(f"""
        <div style='background-color:{box_color};padding:20px;border-radius:10px;
                    text-align:center;font-weight:bold;font-size:24px;'>
            Prediction: {results['label']}
        </div>""", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    col1.metric("PD Probability", f"{pd_pct:.1f}%",
                delta="High risk" if is_pd else "Low risk",
                delta_color="inverse" if is_pd else "normal")
    col2.metric("Severity", severity)


def render_patient_form(form_key):
    st.markdown('<p class="section-header">Patient Information</p>', unsafe_allow_html=True)
    with st.form(form_key):
        col_a, col_b = st.columns(2)
        with col_a:
            name   = st.text_input("Patient Name", placeholder="Doe, John")
            age    = st.number_input("Age", min_value=0, max_value=120, step=1)
            gender = st.selectbox("Gender", ["Male", "Female", "Other"])
        with col_b:
            ethnicity  = st.selectbox("Ethnicity", ["African American", "Asian", "Caucasian",
                                                    "Native American", "Hispanic", "White", "Other"])
            weight     = st.number_input("Weight (kg)", min_value=0.0, step=0.1)
            medication = st.selectbox("Medication State", ["ON", "OFF"], index=0)
        submitted = st.form_submit_button("Save Session", use_container_width=True)
    patient_info = {"patient_name": name.strip(), "age": age, "gender": gender,
                    "ethnicity": ethnicity, "weight_kg": weight, "medication_state": medication}
    return submitted, patient_info


def generate_day_pdf(patient_doc, sessions_on_date, date):
    """
    Build a clinical PDF summary for one day's walks and return the raw bytes.
    Uses reportlab Platypus for a clean, structured layout.
    """
    import io
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable, KeepTogether
    )

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        leftMargin=20*mm, rightMargin=20*mm,
        topMargin=20*mm, bottomMargin=20*mm,
    )

    W = A4[0] - 40*mm

    NAVY      = colors.HexColor("#0f1b2d")
    BLUE      = colors.HexColor("#1d4ed8")
    LIGHT_BLUE= colors.HexColor("#60a5fa")
    MID_GREY  = colors.HexColor("#4b5563")
    LIGHT_GREY= colors.HexColor("#9ca3af")
    RED       = colors.HexColor("#ef4444")
    GREEN     = colors.HexColor("#22c55e")
    WHITE     = colors.white
    ROW_ALT   = colors.HexColor("#f0f4ff")

    styles = getSampleStyleSheet()

    def sty(name, **kw):
        base = styles[name]
        return ParagraphStyle(name + "_custom", parent=base, **kw)

    title_sty   = sty("Title",   fontSize=22, textColor=NAVY,   spaceAfter=2)
    sub_sty     = sty("Normal",  fontSize=9,  textColor=LIGHT_GREY, spaceAfter=0)
    heading_sty = sty("Heading2",fontSize=11, textColor=BLUE,   spaceBefore=10, spaceAfter=4)
    label_sty   = sty("Normal",  fontSize=8,  textColor=MID_GREY)
    value_sty   = sty("Normal",  fontSize=9,  textColor=NAVY,   fontName="Helvetica-Bold")
    small_sty   = sty("Normal",  fontSize=7.5,textColor=LIGHT_GREY)
    pd_sty      = sty("Normal",  fontSize=10, textColor=RED,    fontName="Helvetica-Bold")
    ctrl_sty    = sty("Normal",  fontSize=10, textColor=GREEN,  fontName="Helvetica-Bold")

    def _v(session, key, decimals=2):
        v = session.get(key)
        try:    return f"{float(v):.{decimals}f}"
        except: return "N/A"

    story = []

    patient_name = patient_doc.get("patient_name", "Unknown")
    age          = patient_doc.get("age", "N/A")
    gender       = patient_doc.get("gender", "N/A")
    weight       = patient_doc.get("weight_kg", "N/A")
    generated_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    story.append(Paragraph("GaitSense Clinical Report", title_sty))
    story.append(Paragraph(
        f"Patient: <b>{patient_name}</b> &nbsp;|&nbsp; "
        f"Age: <b>{age}</b> &nbsp;|&nbsp; "
        f"Gender: <b>{gender}</b> &nbsp;|&nbsp; "
        f"Weight: <b>{weight} kg</b>",
        sub_sty,
    ))
    story.append(Paragraph(
        f"Date: <b>{date.strftime('%B %d, %Y')}</b> &nbsp;|&nbsp; Generated: {generated_at}",
        sub_sty,
    ))
    story.append(Spacer(1, 4*mm))
    story.append(HRFlowable(width="100%", thickness=1.5, color=BLUE, spaceAfter=4*mm))

    n         = len(sessions_on_date)
    pd_count  = sum(1 for s in sessions_on_date if _session_label(s) == "PD")
    ctl_count = n - pd_count
    avg_prob  = None
    probs = [_session_prob(s) for s in sessions_on_date if _session_prob(s) is not None]
    if probs:
        avg_prob = sum(probs) / len(probs)

    summary_data = [
        [Paragraph("Total Walks", label_sty), Paragraph("PD Walks", label_sty),
         Paragraph("Control Walks", label_sty), Paragraph("Avg PD Probability", label_sty)],
        [Paragraph(str(n), value_sty),
         Paragraph(str(pd_count), pd_sty if pd_count else value_sty),
         Paragraph(str(ctl_count), ctrl_sty if ctl_count else value_sty),
         Paragraph(f"{avg_prob*100:.1f}%" if avg_prob is not None else "N/A", value_sty)],
    ]
    summary_table = Table(summary_data, colWidths=[W/4]*4)
    summary_table.setStyle(TableStyle([
        ("BACKGROUND",  (0,0), (-1,0), colors.HexColor("#e8f0fe")),
        ("BACKGROUND",  (0,1), (-1,1), WHITE),
        ("BOX",         (0,0), (-1,-1), 0.5, colors.HexColor("#c7d2fe")),
        ("INNERGRID",   (0,0), (-1,-1), 0.3, colors.HexColor("#c7d2fe")),
        ("ALIGN",       (0,0), (-1,-1), "CENTER"),
        ("VALIGN",      (0,0), (-1,-1), "MIDDLE"),
        ("TOPPADDING",  (0,0), (-1,-1), 5),
        ("BOTTOMPADDING",(0,0),(-1,-1), 5),
        ("ROUNDEDCORNERS", [3]),
    ]))
    story.append(summary_table)
    story.append(Spacer(1, 5*mm))

    for idx, session in enumerate(sessions_on_date):
        ts        = session["timestamp"]
        label     = _session_label(session)
        is_pd     = label == "PD"
        prob      = _session_prob(session)
        prob_str  = f"{prob*100:.1f}%" if prob is not None else "N/A"
        severity  = session.get("severity") or "N/A"
        med_state = session.get("medication_state", "N/A")
        test_type = session.get("test_type", "N/A")

        walk_elems = []

        walk_title_data = [[
            Paragraph(f"Walk {idx+1}  —  {ts.strftime('%H:%M:%S')}", sty("Normal", fontSize=10, textColor=WHITE, fontName="Helvetica-Bold")),
            Paragraph(label, sty("Normal", fontSize=10, textColor=RED if is_pd else GREEN, fontName="Helvetica-Bold", alignment=2)),
        ]]
        walk_title_table = Table(walk_title_data, colWidths=[W*0.75, W*0.25])
        walk_title_table.setStyle(TableStyle([
            ("BACKGROUND",   (0,0), (-1,-1), NAVY),
            ("TOPPADDING",   (0,0), (-1,-1), 5),
            ("BOTTOMPADDING",(0,0), (-1,-1), 5),
            ("LEFTPADDING",  (0,0), (-1,-1), 8),
            ("RIGHTPADDING", (0,0), (-1,-1), 8),
            ("VALIGN",       (0,0), (-1,-1), "MIDDLE"),
        ]))
        walk_elems.append(walk_title_table)
        walk_elems.append(Spacer(1, 2*mm))

        overview_data = [
            [Paragraph("PD Probability", label_sty), Paragraph("Severity", label_sty),
             Paragraph("Medication", label_sty),      Paragraph("Source", label_sty)],
            [Paragraph(prob_str, pd_sty if is_pd else ctrl_sty), Paragraph(severity, value_sty),
             Paragraph(med_state, value_sty),          Paragraph(test_type, value_sty)],
        ]
        ov_table = Table(overview_data, colWidths=[W/4]*4)
        ov_table.setStyle(TableStyle([
            ("BACKGROUND",   (0,0), (-1,0), ROW_ALT),
            ("ALIGN",        (0,0), (-1,-1), "CENTER"),
            ("VALIGN",       (0,0), (-1,-1), "MIDDLE"),
            ("TOPPADDING",   (0,0), (-1,-1), 4),
            ("BOTTOMPADDING",(0,0), (-1,-1), 4),
            ("BOX",          (0,0), (-1,-1), 0.4, LIGHT_GREY),
            ("INNERGRID",    (0,0), (-1,-1), 0.3, colors.HexColor("#e5e7eb")),
        ]))
        walk_elems.append(ov_table)
        walk_elems.append(Spacer(1, 2*mm))

        metrics_headers = [
            Paragraph("Std X", label_sty), Paragraph("Std Y", label_sty),
            Paragraph("RMS X", label_sty), Paragraph("Mean Y", label_sty),
            Paragraph("Range Y", label_sty), Paragraph("Path Len", label_sty),
            Paragraph("Mean Vel", label_sty), Paragraph("Max Vel", label_sty),
            Paragraph("Vel Std", label_sty), Paragraph("Jerk Std", label_sty),
        ]
        metrics_values = [
            Paragraph(_v(session,"std_x"),        value_sty),
            Paragraph(_v(session,"std_y"),        value_sty),
            Paragraph(_v(session,"rms_x"),        value_sty),
            Paragraph(_v(session,"mean_y"),       value_sty),
            Paragraph(_v(session,"range_y"),      value_sty),
            Paragraph(_v(session,"path_length"),  value_sty),
            Paragraph(_v(session,"mean_velocity"),value_sty),
            Paragraph(_v(session,"max_velocity"), value_sty),
            Paragraph(_v(session,"std_velocity"), value_sty),
            Paragraph(_v(session,"jerk_std"),     value_sty),
        ]
        metrics_units = [
            Paragraph("mm",   small_sty), Paragraph("mm",   small_sty),
            Paragraph("mm",   small_sty), Paragraph("mm",   small_sty),
            Paragraph("mm",   small_sty), Paragraph("mm",   small_sty),
            Paragraph("mm/s", small_sty), Paragraph("mm/s", small_sty),
            Paragraph("mm/s", small_sty), Paragraph("",     small_sty),
        ]
        col_w = W / 10
        metrics_table = Table(
            [metrics_headers, metrics_values, metrics_units],
            colWidths=[col_w]*10,
        )
        metrics_table.setStyle(TableStyle([
            ("BACKGROUND",   (0,0), (-1,0), ROW_ALT),
            ("ALIGN",        (0,0), (-1,-1), "CENTER"),
            ("VALIGN",       (0,0), (-1,-1), "MIDDLE"),
            ("TOPPADDING",   (0,0), (-1,-1), 3),
            ("BOTTOMPADDING",(0,0), (-1,-1), 2),
            ("BOX",          (0,0), (-1,-1), 0.4, LIGHT_GREY),
            ("INNERGRID",    (0,0), (-1,-1), 0.3, colors.HexColor("#e5e7eb")),
            ("LINEBELOW",    (0,0), (-1,0),  0.4, LIGHT_GREY),
        ]))
        walk_elems.append(metrics_table)
        walk_elems.append(Spacer(1, 5*mm))

        story.append(KeepTogether(walk_elems))

    story.append(HRFlowable(width="100%", thickness=0.5, color=LIGHT_GREY, spaceBefore=4*mm))
    story.append(Paragraph(
        f"Generated by GaitSense  ·  {generated_at}  ·  For clinical use only",
        sty("Normal", fontSize=7, textColor=LIGHT_GREY, alignment=1),
    ))

    doc.build(story)
    buf.seek(0)
    return buf.read()

#WEBSITE FUNCTIONALITY (CORE STREAMLIT INTERFACE CODING)
tab0, tab1, tab2, tab3, tab4 = st.tabs(
    ["Dashboard", "File Analysis", "Live Continuous Collection", "Patient Tracking", "Power Modes"])

with tab0:
    dash_name = st.text_input("Patient Name", placeholder="Doe, John", key="dash_patient_name")

    def _fmt(v, decimals=2):
        try:    return f"{float(v):.{decimals}f}"
        except: return "N/A"

    if dash_name.strip():
        dbname          = get_database()
        collection_name = dbname["patients"]
        patient_doc     = collection_name.find_one({"patient_name": dash_name.strip()})

        if patient_doc is None:
            st.warning("Patient not found.")
        else:
            all_sessions = patient_doc.get("sessions", [])
            valid_sessions = [
                s for s in all_sessions
                if isinstance(s.get("timestamp"), datetime.datetime)
            ]

            if not valid_sessions:
                st.info(f"No walks recorded for **{dash_name.strip()}**.")
            else:
                from collections import defaultdict
                by_date = defaultdict(list)
                for s in valid_sessions:
                    by_date[s["timestamp"].date()].append(s)
                sorted_dates = sorted(by_date.keys(), reverse=True)

                today       = datetime.date.today()
                total_walks = len(valid_sessions)
                st.markdown(
                    f"<p style='color:#9ca3af;font-size:0.95rem;margin-bottom:1.5rem;'>"
                    f"<strong style='color:#60a5fa'>{total_walks}</strong> "
                    f"walk{'s' if total_walks != 1 else ''} across "
                    f"<strong style='color:#60a5fa'>{len(sorted_dates)}</strong> "
                    f"day{'s' if len(sorted_dates) != 1 else ''} on record</p>",
                    unsafe_allow_html=True,
                )

                st.markdown(
                    '<p class="section-header">Walk Activity Calendar</p>',
                    unsafe_allow_html=True,
                )

                date_walk_count = {d: len(sess_d) for d, sess_d in by_date.items()}
                max_walks = max(date_walk_count.values()) if date_walk_count else 1

                all_dates_sorted = sorted(by_date.keys())
                first_date = all_dates_sorted[0]
                last_date  = max(all_dates_sorted[-1], today)

                start_monday = first_date - datetime.timedelta(days=first_date.weekday())
                end_sunday   = last_date + datetime.timedelta(days=(6 - last_date.weekday()))
                num_weeks    = ((end_sunday - start_monday).days + 1) // 7

                y_labels   = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
                z          = np.full((7, num_weeks), np.nan)
                hover_text = [["" for _ in range(num_weeks)] for _ in range(7)]

                cur = start_monday
                while cur <= end_sunday:
                    w = (cur - start_monday).days // 7
                    d = cur.weekday()
                    if cur in date_walk_count:
                        z[d][w] = date_walk_count[cur]
                        nw = date_walk_count[cur]
                        hover_text[d][w] = (
                            f"{cur.strftime('%b %d, %Y')}<br>"
                            f"{nw} walk{'s' if nw != 1 else ''}"
                        )
                    elif cur <= today:
                        z[d][w] = 0
                        hover_text[d][w] = f"{cur.strftime('%b %d, %Y')}<br>No walks"
                    cur += datetime.timedelta(days=1)

                x_labels = [""] * num_weeks
                for w in range(num_weeks):
                    ws = start_monday + datetime.timedelta(weeks=w)
                    for dd in range(7):
                        day = ws + datetime.timedelta(days=dd)
                        if day.day <= 7:
                            x_labels[w] = (
                                day.strftime("%b '%y") if (day.month == 1 or w == 0)
                                else day.strftime("%b")
                            )
                            break

                fig_cal = go.Figure(data=go.Heatmap(
                    z=z,
                    x=list(range(num_weeks)),
                    y=y_labels,
                    text=hover_text,
                    hovertemplate="%{text}<extra></extra>",
                    colorscale=[
                        [0.0, "#1a1a2e"],
                        [0.01, "#1a1a2e"],
                        [0.02, "#1e3a5f"],
                        [0.5,  "#3b82f6"],
                        [1.0,  "#60a5fa"],
                    ],
                    zmin=0,
                    zmax=max(max_walks, 1),
                    xgap=3,
                    ygap=3,
                    showscale=False,
                    hoverongaps=False,
                ))
                fig_cal.update_layout(
                    xaxis=dict(
                        tickvals=[i for i in range(num_weeks) if x_labels[i]],
                        ticktext=[x_labels[i] for i in range(num_weeks) if x_labels[i]],
                        side="top",
                        showgrid=False,
                        color=_AXIS_COLOR,
                    ),
                    yaxis=dict(
                        autorange="reversed",
                        showgrid=False,
                        color=_AXIS_COLOR,
                    ),
                    height=200,
                    **_dark_layout(margin=dict(t=40, b=10, l=50, r=20)),
                )
                st.plotly_chart(
                    fig_cal, use_container_width=True, key="tab0_dash_walk_calendar"
                )

                st.markdown(
                    "<p style='text-align:center;color:#9ca3af;font-size:0.8rem;"
                    "margin-top:-0.5rem'>"
                    "Darker = no walks  ·  Brighter = more walks that day</p>",
                    unsafe_allow_html=True,
                )


                st.markdown(
                    '<p class="section-header">Walk Session History</p>',
                    unsafe_allow_html=True,
                )

                for date in sorted_dates:
                    sessions_on_date = sorted(
                        by_date[date], key=lambda s: s["timestamp"]
                    )
                    n        = len(sessions_on_date)
                    is_today = date == today

                    date_label = (
                        f"Today — {date.strftime('%B %d, %Y')}"
                        if is_today
                        else f"{date.strftime('%B %d, %Y')}"
                    )

                    pd_count  = sum(
                        1 for s in sessions_on_date
                        if _session_label(s) == "PD"
                    )
                    ctl_count = n - pd_count
                    day_badge = ""
                    if pd_count > 0:
                        day_badge += f"  🔴 {pd_count} PD"
                    if ctl_count > 0:
                        day_badge += f"  🟢 {ctl_count} Control"

                    st.markdown(
                        f"<div style='background:#0f1b2d;border:1px solid #1e3a5f;"
                        f"border-radius:12px;padding:0.8rem 1.2rem;"
                        f"margin:1rem 0 0.4rem 0;'>"
                        f"<span style='color:#93c5fd;font-weight:700;"
                        f"font-size:1.05rem'>{date_label}</span>"
                        f"<span style='color:#9ca3af;font-size:0.88rem;"
                        f"margin-left:1rem'>"
                        f"{n} walk{'s' if n != 1 else ''}{day_badge}</span>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

                    pdf_bytes = generate_day_pdf(
                        patient_doc, sessions_on_date, date
                    )
                    st.download_button(
                        label=f"Export {date.strftime('%b %d')} as PDF",
                        data=pdf_bytes,
                        file_name=(
                            f"GaitSense_"
                            f"{dash_name.strip().replace(' ', '_')}_"
                            f"{date.strftime('%Y%m%d')}.pdf"
                        ),
                        mime="application/pdf",
                        key=f"pdf_{date.isoformat()}",
                    )

                    for idx, session in enumerate(sessions_on_date):
                        ts        = session["timestamp"]
                        label     = _session_label(session)
                        prob      = _session_prob(session)
                        severity  = session.get("severity") or "N/A"
                        med_state = session.get("medication_state", "N/A")
                        test_type = session.get("test_type", "N/A")
                        is_pd     = label == "PD"

                        prob_str = (
                            f"{prob*100:.1f}%"
                            if prob is not None else "N/A"
                        )
                        header_str = (
                            f"{ts.strftime('%H:%M:%S')}  ·  "
                            f"{'🔴' if is_pd else '🟢'} {label}  ·  "
                            f"PD Prob: {prob_str}  ·  "
                            f"Med: {med_state}"
                        )

                        with st.expander(
                            f"Walk {idx + 1}  —  {header_str}",
                            expanded=False,
                        ):
                            m1, m2, m3, m4 = st.columns(4)
                            m1.metric(
                                "Prediction", label,
                                delta=f"{prob_str} probability",
                            )
                            m2.metric("Severity",   severity)
                            m3.metric("Medication", med_state)
                            m4.metric("Test Type",  test_type)

                            st.markdown("---")

                            st.markdown(
                                "<p style='color:#60a5fa;font-weight:700;"
                                "font-size:0.95rem;text-transform:uppercase;"
                                "letter-spacing:1px;margin-bottom:0.5rem'>"
                                "Center of Pressure — Spatial</p>",
                                unsafe_allow_html=True,
                            )
                            c1, c2, c3, c4, c5, c6 = st.columns(6)
                            c1.metric("Std X (mm)",
                                      _fmt(session.get("std_x")))
                            c2.metric("Std Y (mm)",
                                      _fmt(session.get("std_y")))
                            c3.metric("RMS X (mm)",
                                      _fmt(session.get("rms_x")))
                            c4.metric("Mean Y (mm)",
                                      _fmt(session.get("mean_y")))
                            c5.metric("Range Y (mm)",
                                      _fmt(session.get("range_y")))
                            c6.metric("Path Length (mm)",
                                      _fmt(session.get("path_length")))

                            st.markdown("&nbsp;", unsafe_allow_html=True)

                            st.markdown(
                                "<p style='color:#60a5fa;font-weight:700;"
                                "font-size:0.95rem;text-transform:uppercase;"
                                "letter-spacing:1px;margin-bottom:0.5rem'>"
                                "Gait Dynamics</p>",
                                unsafe_allow_html=True,
                            )
                            d1, d2, d3, d4 = st.columns(4)
                            d1.metric("Mean Velocity (mm/s)",
                                      _fmt(session.get("mean_velocity")))
                            d2.metric("Max Velocity (mm/s)",
                                      _fmt(session.get("max_velocity")))
                            d3.metric("Velocity Std (mm/s)",
                                      _fmt(session.get("std_velocity")))
                            d4.metric("Jerk Std",
                                      _fmt(session.get("jerk_std")))

                            st.caption(
                                f"Recorded at "
                                f"{ts.strftime('%Y-%m-%d %H:%M:%S')}  ·  "
                                f"Source: {test_type}"
                            )


                if len(valid_sessions) >= 2:
                    st.markdown("---")
                    st.markdown(
                        '<p class="section-header">'
                        'Session Comparison</p>',
                        unsafe_allow_html=True,
                    )
                    st.caption(
                        "Select any two walks to compare metrics side "
                        "by side. Delta shows change from A → B."
                    )

                    sorted_sessions = sorted(
                        valid_sessions, key=lambda s: s["timestamp"]
                    )

                    session_labels = []
                    for i, s in enumerate(sorted_sessions):
                        ts  = s["timestamp"]
                        lbl = _session_label(s)
                        p   = _session_prob(s)
                        ps  = f"{p*100:.0f}%" if p is not None else "N/A"
                        session_labels.append(
                            f"Walk {i+1} — "
                            f"{ts.strftime('%Y-%m-%d %H:%M')} — "
                            f"{lbl} ({ps})"
                        )

                    col_sa, col_sb = st.columns(2)
                    with col_sa:
                        sel_a = st.selectbox(
                            "Session A", session_labels,
                            index=0, key="cmp_sel_a",
                        )
                    with col_sb:
                        sel_b = st.selectbox(
                            "Session B", session_labels,
                            index=min(len(session_labels) - 1, 1),
                            key="cmp_sel_b",
                        )

                    idx_a = session_labels.index(sel_a)
                    idx_b = session_labels.index(sel_b)
                    s_a   = sorted_sessions[idx_a]
                    s_b   = sorted_sessions[idx_b]

                    if idx_a == idx_b:
                        st.warning(
                            "You selected the same session for both A and B. "
                            "Pick two different walks to compare."
                        )
                    else:

                        def _card_html(session, tag, accent):
                            ts   = session["timestamp"]
                            lbl  = _session_label(session)
                            prob = _session_prob(session)
                            sev  = session.get("severity") or "N/A"
                            med  = session.get("medication_state", "N/A")
                            ps   = (f"{prob*100:.1f}%"
                                    if prob is not None else "N/A")
                            lbl_color = (
                                "#ef4444" if lbl == "PD" else "#22c55e"
                            )
                            return (
                                f"<div style='background:#0f1b2d;"
                                f"border:2px solid {accent};"
                                f"border-radius:14px;padding:1.2rem;"
                                f"text-align:center;"
                                f"box-shadow:0 4px 18px rgba(0,0,0,0.4)'>"
                                f"<span style='color:{accent};"
                                f"font-size:0.82rem;letter-spacing:1.5px;"
                                f"text-transform:uppercase;"
                                f"font-weight:700'>{tag}</span><br>"
                                f"<span style='color:#60a5fa;"
                                f"font-weight:700;font-size:1.05rem'>"
                                f"{ts.strftime('%b %d, %Y  %H:%M')}"
                                f"</span><br>"
                                f"<span style='color:{lbl_color};"
                                f"font-weight:800;font-size:1.4rem'>"
                                f"{lbl}</span>"
                                f"<span style='color:#9ca3af;"
                                f"font-size:0.95rem'> · {ps}</span><br>"
                                f"<span style='color:#9ca3af;"
                                f"font-size:0.82rem'>"
                                f"Severity: {sev} · Med: {med}</span>"
                                f"</div>"
                            )

                        card_a, card_b = st.columns(2)
                        with card_a:
                            st.markdown(
                                _card_html(s_a, "Session A", "#60a5fa"),
                                unsafe_allow_html=True,
                            )
                        with card_b:
                            st.markdown(
                                _card_html(s_b, "Session B", "#fb923c"),
                                unsafe_allow_html=True,
                            )

                        st.markdown("&nbsp;", unsafe_allow_html=True)

                        COMPARE_METRICS = [
                            ("PD Probability",    "pd_prob",
                             True,  True,  "%"),
                            ("Severity",          "severity",
                             None,  False, ""),
                            ("Std X",             "std_x",
                             True,  False, "mm"),
                            ("Std Y",             "std_y",
                             True,  False, "mm"),
                            ("RMS X",             "rms_x",
                             True,  False, "mm"),
                            ("Mean Y",            "mean_y",
                             None,  False, "mm"),
                            ("Range Y",           "range_y",
                             True,  False, "mm"),
                            ("Path Length",       "path_length",
                             True,  False, "mm"),
                            ("Mean Velocity",     "mean_velocity",
                             True,  False, "mm/s"),
                            ("Max Velocity",      "max_velocity",
                             True,  False, "mm/s"),
                            ("Velocity Std",      "std_velocity",
                             True,  False, "mm/s"),
                            ("Jerk Std",          "jerk_std",
                             True,  False, ""),
                            ("Double Support %",  "double_support_pct",
                             None,  True,  "%"),
                        ]

                        rows_html = ""
                        for i, (label, key, higher_is_worse,
                                is_pct, unit) in enumerate(COMPARE_METRICS):
                            va = s_a.get(key)
                            vb = s_b.get(key)
                            bg = (
                                "rgba(30,58,95,0.35)"
                                if i % 2 == 0 else "transparent"
                            )

                            if higher_is_worse is None and not is_pct:
                                va_s = str(va) if va else "N/A"
                                vb_s = str(vb) if vb else "N/A"
                                if va_s == vb_s:
                                    delta_html = (
                                        "<span style='color:#9ca3af'>—"
                                        "</span>"
                                    )
                                else:
                                    delta_html = (
                                        f"<span style='color:#eab308'>"
                                        f"Changed</span>"
                                    )
                                rows_html += (
                                    f"<tr style='background:{bg}'>"
                                    f"<td style='padding:8px 12px;"
                                    f"color:#e2e8f0;font-weight:600'>"
                                    f"{label}</td>"
                                    f"<td style='padding:8px 12px;"
                                    f"color:#60a5fa;text-align:center;"
                                    f"font-weight:600'>{va_s}</td>"
                                    f"<td style='padding:8px 12px;"
                                    f"color:#fb923c;text-align:center;"
                                    f"font-weight:600'>{vb_s}</td>"
                                    f"<td style='padding:8px 12px;"
                                    f"text-align:center'>{delta_html}</td>"
                                    f"</tr>"
                                )
                                continue

                            try:
                                va_f = float(va)
                                vb_f = float(vb)
                            except (TypeError, ValueError):
                                va_s = "N/A"
                                vb_s = "N/A"
                                delta_html = (
                                    "<span style='color:#9ca3af'>—</span>"
                                )
                                rows_html += (
                                    f"<tr style='background:{bg}'>"
                                    f"<td style='padding:8px 12px;"
                                    f"color:#e2e8f0;font-weight:600'>"
                                    f"{label}"
                                    f"<span style='color:#4b5563;"
                                    f"font-size:0.75rem;margin-left:4px'>"
                                    f"{unit}</span></td>"
                                    f"<td style='padding:8px 12px;"
                                    f"color:#60a5fa;text-align:center;"
                                    f"font-weight:600'>{va_s}</td>"
                                    f"<td style='padding:8px 12px;"
                                    f"color:#fb923c;text-align:center;"
                                    f"font-weight:600'>{vb_s}</td>"
                                    f"<td style='padding:8px 12px;"
                                    f"text-align:center'>{delta_html}</td>"
                                    f"</tr>"
                                )
                                continue

                            if is_pct:
                                va_s = f"{va_f*100:.1f}%"
                                vb_s = f"{vb_f*100:.1f}%"
                            else:
                                va_s = f"{va_f:.2f}"
                                vb_s = f"{vb_f:.2f}"

                            diff = vb_f - va_f
                            if abs(diff) < 1e-9:
                                arrow = "—"
                                d_color = "#9ca3af"
                            else:
                                arrow = "▲" if diff > 0 else "▼"
                                if higher_is_worse is not None:
                                    bad = (
                                        (diff > 0 and higher_is_worse) or
                                        (diff < 0 and not higher_is_worse)
                                    )
                                    d_color = (
                                        "#ef4444" if bad else "#22c55e"
                                    )
                                else:
                                    d_color = "#9ca3af"

                            pct_chg = (
                                abs(diff / va_f * 100)
                                if va_f != 0 else 0
                            )
                            if is_pct:
                                delta_text = (
                                    f"{arrow} {abs(diff)*100:.1f}pp "
                                    f"({pct_chg:.0f}%)"
                                )
                            else:
                                delta_text = (
                                    f"{arrow} {abs(diff):.2f} "
                                    f"({pct_chg:.0f}%)"
                                )

                            delta_html = (
                                f"<span style='color:{d_color};"
                                f"font-weight:700'>{delta_text}</span>"
                            )

                            rows_html += (
                                f"<tr style='background:{bg}'>"
                                f"<td style='padding:8px 12px;"
                                f"color:#e2e8f0;font-weight:600'>"
                                f"{label}"
                                f"<span style='color:#4b5563;"
                                f"font-size:0.75rem;margin-left:4px'>"
                                f"{unit}</span></td>"
                                f"<td style='padding:8px 12px;"
                                f"color:#60a5fa;text-align:center;"
                                f"font-weight:600'>{va_s}</td>"
                                f"<td style='padding:8px 12px;"
                                f"color:#fb923c;text-align:center;"
                                f"font-weight:600'>{vb_s}</td>"
                                f"<td style='padding:8px 12px;"
                                f"text-align:center'>{delta_html}</td>"
                                f"</tr>"
                            )

                        st.markdown(
                            f"""
                            <div style='border-radius:14px;overflow:hidden;
                                        border:1px solid #1e3a5f;
                                        box-shadow:0 4px 20px rgba(0,0,0,0.4)'>
                            <table style='width:100%;border-collapse:collapse'>
                              <tr style='background:#1e3a5f'>
                                <th style='padding:10px 12px;color:#93c5fd;
                                    text-align:left;font-size:0.9rem'>
                                    Metric</th>
                                <th style='padding:10px 12px;color:#60a5fa;
                                    text-align:center;font-size:0.9rem'>
                                    Session A</th>
                                <th style='padding:10px 12px;color:#fb923c;
                                    text-align:center;font-size:0.9rem'>
                                    Session B</th>
                                <th style='padding:10px 12px;color:#9ca3af;
                                    text-align:center;font-size:0.9rem'>
                                    Change</th>
                              </tr>
                              {rows_html}
                            </table>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                        st.markdown(
                            "<p style='color:#4b5563;font-size:0.78rem;"
                            "margin-top:0.4rem'>"
                            "🟢 Green = improvement  ·  "
                            "🔴 Red = deterioration  ·  "
                            "pp = percentage points</p>",
                            unsafe_allow_html=True,
                        )

                        st.markdown("&nbsp;", unsafe_allow_html=True)

                        RADAR_METRICS = [
                            ("Std X", "std_x"),
                            ("Std Y", "std_y"),
                            ("RMS X", "rms_x"),
                            ("Range Y", "range_y"),
                            ("Dbl Support %", "double_support_pct"),
                            ("Mean Vel", "mean_velocity"),
                            ("Max Vel", "max_velocity"),
                            ("Vel Std", "std_velocity"),
                            ("Jerk Std", "jerk_std"),
                        ]

                        norm_bounds = {}
                        for _, key in RADAR_METRICS:
                            vals = []
                            for s in valid_sessions:
                                v = s.get(key)
                                if v is not None:
                                    try:
                                        vals.append(float(v))
                                    except (TypeError, ValueError):
                                        pass
                            if vals:
                                norm_bounds[key] = (min(vals), max(vals))
                            else:
                                norm_bounds[key] = (0.0, 1.0)

                        def _norm(session, key):
                            v = session.get(key)
                            if v is None:
                                return 0.0
                            try:
                                v = float(v)
                            except (TypeError, ValueError):
                                return 0.0
                            lo, hi = norm_bounds[key]
                            if hi == lo:
                                return 0.5
                            return (v - lo) / (hi - lo)

                        theta_labels = [m[0] for m in RADAR_METRICS]
                        r_a = [_norm(s_a, m[1]) for m in RADAR_METRICS]
                        r_b = [_norm(s_b, m[1]) for m in RADAR_METRICS]

                        theta_closed = theta_labels + [theta_labels[0]]
                        r_a_closed   = r_a + [r_a[0]]
                        r_b_closed   = r_b + [r_b[0]]

                        def _actual(session, key):
                            v = session.get(key)
                            try:
                                return f"{float(v):.2f}"
                            except (TypeError, ValueError):
                                return "N/A"

                        hover_a = [
                            f"{m[0]}: {_actual(s_a, m[1])}"
                            for m in RADAR_METRICS
                        ] + [f"{RADAR_METRICS[0][0]}: "
                             f"{_actual(s_a, RADAR_METRICS[0][1])}"]
                        hover_b = [
                            f"{m[0]}: {_actual(s_b, m[1])}"
                            for m in RADAR_METRICS
                        ] + [f"{RADAR_METRICS[0][0]}: "
                             f"{_actual(s_b, RADAR_METRICS[0][1])}"]

                        fig_radar = go.Figure()
                        fig_radar.add_trace(go.Scatterpolar(
                            r=r_a_closed,
                            theta=theta_closed,
                            fill="toself",
                            fillcolor="rgba(96,165,250,0.15)",
                            line=dict(color="#60a5fa", width=2.5),
                            marker=dict(size=5),
                            name="Session A",
                            text=hover_a,
                            hovertemplate="%{text}<extra>A</extra>",
                        ))
                        fig_radar.add_trace(go.Scatterpolar(
                            r=r_b_closed,
                            theta=theta_closed,
                            fill="toself",
                            fillcolor="rgba(251,146,60,0.15)",
                            line=dict(color="#fb923c", width=2.5),
                            marker=dict(size=5),
                            name="Session B",
                            text=hover_b,
                            hovertemplate="%{text}<extra>B</extra>",
                        ))
                        fig_radar.update_layout(
                            polar=dict(
                                bgcolor=_CARD_BG,
                                radialaxis=dict(
                                    visible=True,
                                    range=[0, 1],
                                    showticklabels=False,
                                    gridcolor=_GRID_COLOR,
                                ),
                                angularaxis=dict(
                                    color=_AXIS_COLOR,
                                    gridcolor=_GRID_COLOR,
                                ),
                            ),
                            title=dict(
                                text="Normalised Metric Comparison",
                                font=dict(size=14, color=_TITLE_COLOR),
                                x=0.5,
                            ),
                            legend=dict(
                                orientation="h",
                                y=-0.15,
                                font=dict(color=_AXIS_COLOR, size=11),
                            ),
                            height=440,
                            **_dark_layout(
                                margin=dict(t=60, b=60, l=80, r=80)
                            ),
                        )
                        st.plotly_chart(
                            fig_radar,
                            use_container_width=True,
                            key="tab0_session_compare_radar",
                        )
                        st.caption(
                            "Values normalised to [0–1] based on this "
                            "patient's historical min/max. "
                            "Larger area = more extreme values. "
                            "Hover for actual values."
                        )
with tab1:
    uploaded_file = st.file_uploader("Upload gait .txt file", type=["txt"])
    if uploaded_file:
        with st.spinner("Analysing gait data..."):
            df, ds  = calculate_COP(uploaded_file)
            results = run_pd_inference(df)
            gait_fig = make_gait_cycle_figure(df)
        st.markdown('<p class="section-header">Gait Visualisation</p>', unsafe_allow_html=True)
        col1, col2 = st.columns(2, gap="large")
        with col1:
            st.plotly_chart(
                make_cop_figure(df),
                use_container_width=True,
                key="tab1_upload_cop_trajectories",
            )
        with col2:
            st.plotly_chart(
                make_velocity_figure(df[25].values.tolist()),
                use_container_width=True,
                key="tab1_upload_cop_velocity",
            )
        if gait_fig is not None:
            st.plotly_chart(
                gait_fig, use_container_width=True, key="tab1_upload_gait_cycle_force"
            )
        else:
            st.info("Not enough gait cycles detected to plot force vs cycle phase.")
        st.markdown("---")
        render_results_section(results)
        st.markdown("---")
        submitted, patient_info = render_patient_form("patient_form_file")
        if submitted and patient_info["patient_name"]:
            save_patient_session(patient_info, results, "Upload gait file")


with tab2:
    if "live_ser_left" not in st.session_state:
        st.session_state.live_ser_left = None
    if "live_ser_right" not in st.session_state:
        st.session_state.live_ser_right = None
    if "live_bound_left" not in st.session_state:
        st.session_state.live_bound_left = None
    if "live_bound_right" not in st.session_state:
        st.session_state.live_bound_right = None

    st.markdown("""
        <style>
        .duration-box {
            background: #0f1b2d;
            border: 1px solid #1e3a5f;
            border-radius: 16px;
            padding: 1.5rem 1.8rem 1.2rem 1.8rem;
            margin-bottom: 1.2rem;
            box-shadow: 0 4px 20px rgba(0,0,0,0.4);
        }
        .duration-title {
            color: #93c5fd;
            font-weight: 700;
            font-size: 1.05rem;
            margin-bottom: 0.6rem;
            letter-spacing: 0.5px;
        }
        .duration-display {
            text-align: center;
            padding: 0.7rem 0 0.3rem 0;
        }
        .duration-value {
            font-size: 2.4rem;
            font-weight: 800;
            color: #60a5fa;
            text-shadow: 0 0 20px rgba(96,165,250,0.3);
        }
        .duration-unit {
            font-size: 1rem;
            color: #9ca3af;
            margin-left: 4px;
            font-weight: 600;
        }
        .duration-secondary {
            text-align: center;
            color: #4b5563;
            font-size: 0.82rem;
            margin-top: 2px;
            font-weight: 500;
        }
        </style>
    """, unsafe_allow_html=True)

    st.markdown('<div class="duration-box">', unsafe_allow_html=True)
    st.markdown('<div class="duration-title">⏱ Collection Duration</div>', unsafe_allow_html=True)

    dur_unit = st.radio(
        "Select unit",
        ["Seconds", "Minutes"],
        horizontal=True,
        index=0,
        label_visibility="collapsed",
        key="dur_unit_radio",
    )

    if dur_unit == "Seconds":
        dur_raw = st.slider(
            "Duration (seconds)",
            min_value=5,
            max_value=300,
            value=30,
            step=5,
            format="%d sec",
            label_visibility="collapsed",
            key="dur_slider_sec",
        )
        duration = dur_raw
    else:
        dur_raw = st.slider(
            "Duration (minutes)",
            min_value=1,
            max_value=100,
            value=1,
            step=1,
            format="%d min",
            label_visibility="collapsed",
            key="dur_slider_min",
        )
        duration = dur_raw * 60

    if duration >= 60:
        mins = duration // 60
        secs = duration % 60
        if secs > 0:
            display_text = f"{mins}<span class='duration-unit'>min</span> {secs}<span class='duration-unit'>sec</span>"
        else:
            display_text = f"{mins}<span class='duration-unit'>min</span>"
        secondary = f"{duration:,} seconds total"
    else:
        display_text = f"{duration}<span class='duration-unit'>sec</span>"
        secondary = ""

    st.markdown(
        f'<div class="duration-display"><span class="duration-value">{display_text}</span></div>',
        unsafe_allow_html=True,
    )
    if secondary:
        st.markdown(
            f'<div class="duration-secondary">{secondary}</div>',
            unsafe_allow_html=True,
        )

    st.markdown('</div>', unsafe_allow_html=True)

    LIVE_UI_NONE = "No UI updates during capture"
    LIVE_UI_PERIODIC = "Update UI on an interval"

    live_ui_mode = st.radio(
        "Live view during capture",
        [LIVE_UI_NONE, LIVE_UI_PERIODIC],
        index=0,
        key="live_ui_mode_radio",
        help="Each foot is read on its own thread, then merged to 100 Hz. "
        "Turning UI off avoids Streamlit redraws while recording.",
    )

    ui_interval = LIVE_UI_UPDATE_INTERVAL_DEFAULT
    if live_ui_mode == LIVE_UI_PERIODIC:
        ui_interval = st.slider(
            "UI update interval (seconds)",
            min_value=0.25,
            max_value=5.0,
            value=LIVE_UI_UPDATE_INTERVAL_DEFAULT,
            step=0.25,
            key="live_ui_interval_slider",
        )

    st.markdown('<p class="section-header">Bluetooth / serial (per foot)</p>', unsafe_allow_html=True)
    _comports = _enumerate_serial_ports()
    _port_row1, _port_row2 = st.columns([1, 1])
    with _port_row1:
        if _comports:
            _devs = [c.device for c in _comports]
            _fmt = {c.device: _serial_port_dropdown_label(c) for c in _comports}
            _ix_l = _devs.index(SERIAL_PORT_LEFT) if SERIAL_PORT_LEFT in _devs else 0
            st.selectbox(
                "Left foot",
                options=_devs,
                format_func=lambda d, m=_fmt: m.get(d, d),
                index=_ix_l,
                key="live_port_left_dd",
            )
        else:
            st.text_input(
                "Left foot (device path)",
                value=SERIAL_PORT_LEFT,
                key="live_port_left_txt",
                help="No serial ports detected; enter e.g. /dev/tty.GaitSenseESP3214 or COM3",
            )
    with _port_row2:
        if _comports:
            _devs_r = [c.device for c in _comports]
            _fmt_r = {c.device: _serial_port_dropdown_label(c) for c in _comports}
            _ix_r = _devs_r.index(SERIAL_PORT_RIGHT) if SERIAL_PORT_RIGHT in _devs_r else 0
            st.selectbox(
                "Right foot",
                options=_devs_r,
                format_func=lambda d, m=_fmt_r: m.get(d, d),
                index=_ix_r,
                key="live_port_right_dd",
            )
        else:
            st.text_input(
                "Right foot (device path)",
                value=SERIAL_PORT_RIGHT,
                key="live_port_right_txt",
                help="No serial ports detected; enter device path for the second insole.",
            )
    if st.button("Refresh port list", key="live_serial_refresh"):
        st.rerun()
    if not _comports:
        st.caption("No serial devices found by the OS. Pair Bluetooth first, then refresh or type paths above.")

    col_btn, col_disc, _ = st.columns([1, 1, 2])
    with col_btn:
        start_live = st.button("Start Live Collection", type="primary", use_container_width=True)
    with col_disc:
        disconnect_live = st.button("Disconnect devices", use_container_width=True,
                                    help="Close Bluetooth connections so you can start fresh or reconnect later.")
    st.caption("Connection is kept open between collections so you can run multiple recordings without re-pairing.")

    if disconnect_live and (st.session_state.live_ser_left is not None or st.session_state.live_ser_right is not None):
        try:
            if st.session_state.live_ser_left  is not None and getattr(st.session_state.live_ser_left,  "is_open", False):
                st.session_state.live_ser_left.close()
            if st.session_state.live_ser_right is not None and getattr(st.session_state.live_ser_right, "is_open", False):
                st.session_state.live_ser_right.close()
        except Exception:
            pass
        st.session_state.live_ser_left = None
        st.session_state.live_ser_right = None
        st.session_state.live_bound_left = None
        st.session_state.live_bound_right = None
        st.info("Devices disconnected.")

    if start_live:
        st.markdown("---")
        st.markdown('<p class="section-header">Live Data Collection</p>', unsafe_allow_html=True)
        live_container = st.container()

        if live_ui_mode == LIVE_UI_NONE:
            live_container.info(
                "Capturing with **no** live Streamlit updates. "
                "Progress will not refresh until recording finishes."
            )
            live_progress = live_time = None
            live_chart = live_left = live_right = None
            hide_all_live_ui = True
        else:
            live_container.info(
                f"Progress, force sum chart, and sensor tables refresh every **{ui_interval:.2f} s**."
            )
            live_progress = live_container.progress(0)
            live_time = live_container.empty()
            st.markdown("")
            st.markdown("**Force Sum**")
            live_chart = st.line_chart(
                pd.DataFrame(columns=["Sum Left", "Sum Right"]),
                use_container_width=True,
            )
            st.markdown("")
            table_col1, table_col2 = live_container.columns(2)
            with table_col1:
                st.markdown("**Left Foot Forces**")
                live_left = st.empty()
            with table_col2:
                st.markdown("**Right Foot Forces**")
                live_right = st.empty()
            hide_all_live_ui = False

        if _enumerate_serial_ports():
            port_left = str(st.session_state.get("live_port_left_dd", SERIAL_PORT_LEFT)).strip()
            port_right = str(st.session_state.get("live_port_right_dd", SERIAL_PORT_RIGHT)).strip()
        else:
            port_left = str(st.session_state.get("live_port_left_txt", SERIAL_PORT_LEFT) or SERIAL_PORT_LEFT).strip()
            port_right = str(st.session_state.get("live_port_right_txt", SERIAL_PORT_RIGHT) or SERIAL_PORT_RIGHT).strip()

        if port_left == port_right:
            st.error("Left and right foot must use two different serial ports.")
            st.stop()

        ser_left_ok = (
            st.session_state.live_ser_left is not None
            and getattr(st.session_state.live_ser_left, "is_open", False)
        )
        ser_right_ok = (
            st.session_state.live_ser_right is not None
            and getattr(st.session_state.live_ser_right, "is_open", False)
        )
        bound_l = st.session_state.get("live_bound_left")
        bound_r = st.session_state.get("live_bound_right")
        ports_match = bound_l == port_left and bound_r == port_right
        need_open = (not ser_left_ok or not ser_right_ok or not ports_match)

        if need_open:
            try:
                for p in ("live_ser_left", "live_ser_right"):
                    s = st.session_state.get(p)
                    if s is not None:
                        try:
                            s.close()
                        except Exception:
                            pass
                st.session_state.live_ser_left = serial.Serial(
                    port_left, BAUD_RATE, timeout=SERIAL_TIMEOUT
                )
                time.sleep(SERIAL_OPEN_STAGGER_SEC)
                st.session_state.live_ser_right = serial.Serial(
                    port_right, BAUD_RATE, timeout=SERIAL_TIMEOUT
                )
                time.sleep(1.0)
                st.session_state.live_bound_left = port_left
                st.session_state.live_bound_right = port_right
            except serial.SerialException as e:
                st.session_state.live_ser_left = None
                st.session_state.live_ser_right = None
                st.session_state.live_bound_left = None
                st.session_state.live_bound_right = None
                st.error(f"Cannot open serial ports: {e}.")
                st.stop()

        _collect_kw = dict(
            duration=duration,
            ser_left=st.session_state.live_ser_left,
            ser_right=st.session_state.live_ser_right,
            sample_interval=SAMPLE_INTERVAL,
            live_progress=live_progress,
            live_time=live_time,
            live_chart=live_chart,
            live_left=live_left,
            live_right=live_right,
            ui_update_interval=ui_interval,
            hide_all_live_ui=hide_all_live_ui,
        )
        if hide_all_live_ui:
            with st.spinner("Recording…"):
                raw_df, cop_x, cop_y, velocities, left_csv_bytes, right_csv_bytes = collect_live_gait_data(
                    **_collect_kw
                )
        else:
            raw_df, cop_x, cop_y, velocities, left_csv_bytes, right_csv_bytes = collect_live_gait_data(
                **_collect_kw
            )

        if live_progress is not None:
            live_progress.empty()

        if raw_df.empty:
            st.error(
                "No merged gait data (missing left/right samples or merge failed). "
                "Check both serial connections and try again."
            )
            st.stop()

        st.success("Collection complete! (per-foot threads → merged @ 100 Hz)")

        col_names = (["timestamp"] + [f"L{i}" for i in range(8)]
                     + [f"R{i}" for i in range(8)] + ["sum_left", "sum_right"])
        raw_df.columns = col_names
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

        with st.spinner("Filtering sensor data…"):
            filtered_df = filter_raw_df(raw_df)

        st.markdown("**Downloads**")
        dl_col1, dl_col2, dl_col3, dl_col4 = st.columns(4)
        with dl_col1:
            raw_bytes = raw_df.to_csv(sep="\t", index=False, header=False).encode("utf-8")
            st.download_button(
                label="⬇Merged raw (.txt)",
                data=raw_bytes,
                file_name=f"gait_raw_{ts}.txt",
                mime="text/plain",
                use_container_width=True,
                key="dl_live_merged_raw_txt",
            )
        with dl_col2:
            filtered_bytes = filtered_df.to_csv(sep="\t", index=False, header=False).encode("utf-8")
            st.download_button(
                label="⬇Merged filtered (.txt)",
                data=filtered_bytes,
                file_name=f"gait_filtered_{ts}.txt",
                mime="text/plain",
                use_container_width=True,
                key="dl_live_merged_filt_txt",
            )
        with dl_col3:
            st.download_button(
                label="⬇Left foot (.csv)",
                data=left_csv_bytes,
                file_name=f"gait_left_{ts}.csv",
                mime="text/csv",
                use_container_width=True,
                key="dl_live_left_foot_csv",
            )
        with dl_col4:
            st.download_button(
                label="⬇Right foot (.csv)",
                data=right_csv_bytes,
                file_name=f"gait_right_{ts}.csv",
                mime="text/csv",
                use_container_width=True,
                key="dl_live_right_foot_csv",
            )
        st.caption(
            "Left/right CSV: `timestamp_unix` + `s0`–`s7` forces (N), native timing from each serial stream; "
            "merged .txt is 100 Hz for the ML pipeline."
        )

        raw_df = filtered_df

        with st.spinner("Processing gait data…"):
            csv_string = raw_df.to_csv(sep="\t", index=False, header=False)
            file_like  = StringIO(csv_string)
            df_cop, ds = calculate_COP(file_like)

        st.markdown("---")
        st.markdown('<p class="section-header">Complete Gait Visualisation</p>', unsafe_allow_html=True)
        col1, col2 = st.columns(2, gap="large")
        with col1:
            st.plotly_chart(
                make_cop_figure(df_cop),
                use_container_width=True,
                key="tab2_live_cop_trajectories",
            )
        with col2:
            st.plotly_chart(
                make_velocity_figure(df_cop[25].values.tolist()),
                use_container_width=True,
                key="tab2_live_cop_velocity",
            )

        df_raw_indexed = pd.read_csv(StringIO(raw_df.to_csv(sep="\t", index=False, header=False)),
                                     sep="\t", header=None).apply(pd.to_numeric, errors="coerce").fillna(0)
        gait_fig = make_gait_cycle_figure(df_raw_indexed)
        if gait_fig is not None:
            st.plotly_chart(
                gait_fig,
                use_container_width=True,
                key="tab2_live_gait_cycle_force",
            )
        else:
            st.info("Not enough gait cycles detected to plot force vs cycle phase.")

        with st.spinner("Running ML inference..."):
            results = run_pd_inference(df_cop)

        st.markdown("---")
        render_results_section(results)
        st.markdown("---")
        submitted, patient_info = render_patient_form("patient_form_live")
        if submitted and patient_info["patient_name"]:
            save_patient_session(patient_info, results, "Live sensor collection")


with tab3:
    st.markdown('<p class="section-header">Track Patient Longitudinal Data</p>', unsafe_allow_html=True)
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
                        t  = timestamps[i]
                        x0 = t - (timestamps[1] - timestamps[0]) / 2 if i == 0 \
                             else t - (t - timestamps[i - 1]) / 2
                        x1 = t + (timestamps[-1] - timestamps[-2]) / 2 if i == len(timestamps) - 1 \
                             else t + (timestamps[i + 1] - t) / 2
                        fig.add_vrect(x0=x0, x1=x1,
                                      fillcolor="green" if med_states[i] == "ON" else "red",
                                      opacity=0.12, layer="below", line_width=0)
                    return fig

                def make_feature_chart(feature_col, label, color, y_format=None):
                    if feature_col not in df_long.columns:
                        return None
                    vals = pd.to_numeric(df_long[feature_col], errors="coerce")
                    fig  = go.Figure()
                    fig.add_trace(go.Scatter(x=timestamps, y=vals, mode="lines+markers", name=label,
                                             line=dict(color=color, width=2), marker=dict(size=7)))
                    add_med_shading(fig, timestamps, med_states)
                    fig.update_layout(yaxis_title=label, xaxis_title="Session",
                                      template="plotly_white", height=280,
                                      margin=dict(t=30, b=30, l=40, r=20), showlegend=False)
                    if y_format:
                        fig.update_yaxes(tickformat=y_format)
                    return fig

                st.markdown('<p class="section-header">PD Classification</p>', unsafe_allow_html=True)
                fig = make_feature_chart("pd_prob", "PD Probability", "#60a5fa", ".0%")
                if fig:
                    fig.add_hline(y=0.5, line_dash="dash", line_color="#f87171",
                                  annotation_text="Decision threshold (0.5)",
                                  annotation_position="top left",
                                  annotation_font_color="#f87171")
                    st.plotly_chart(
                        fig,
                        use_container_width=True,
                        key="tab3_track_pd_probability",
                    )

                st.markdown('<p class="section-header">Center of Pressure — Spatial</p>', unsafe_allow_html=True)
                col1, col2, col3 = st.columns(3)
                for idx, (feat, label, color) in enumerate([
                    ("std_x",       "COP Std X (mm)",   "#1f77b4"),
                    ("std_y",       "COP Std Y (mm)",   "#ff7f0e"),
                    ("rms_x",       "COP RMS X (mm)",   "#2ca02c"),
                    ("mean_y",      "COP Mean Y (mm)",  "#d62728"),
                    ("range_y",     "COP Range Y (mm)", "#9467bd"),
                    ("path_length", "Path Length (mm)", "#8c564b"),
                ]):
                    with [col1, col2, col3][idx % 3]:
                        f = make_feature_chart(feat, label, color)
                        if f:
                            st.plotly_chart(
                                f,
                                use_container_width=True,
                                key=f"tab3_track_spatial_{feat}",
                            )

                st.markdown("---")
                st.markdown('<p class="section-header">Gait Dynamics</p>', unsafe_allow_html=True)
                col1, col2, col3 = st.columns(3)
                for idx, (feat, label, color) in enumerate([
                    ("mean_velocity", "Mean COP Velocity (mm/s)", "#17becf"),
                    ("max_velocity",  "Max COP Velocity (mm/s)",  "#bcbd22"),
                    ("std_velocity",  "Velocity Std Dev (mm/s)",  "#e377c2"),
                ]):
                    with [col1, col2, col3][idx]:
                        f = make_feature_chart(feat, label, color)
                        if f:
                            st.plotly_chart(
                                f,
                                use_container_width=True,
                                key=f"tab3_track_dynamics_{feat}",
                            )

                st.markdown("---")
                st.markdown('<p class="section-header">Movement Complexity</p>', unsafe_allow_html=True)
                col1, col2 = st.columns(2)
                with col1:
                    f = make_feature_chart("jerk_std", "Jerk Std Dev", "#FF4B4B")
                    if f:
                        st.plotly_chart(
                            f,
                            use_container_width=True,
                            key="tab3_track_jerk_std",
                        )
                with col2:
                    f = make_feature_chart("weight_kg", "Body Weight (kg)", "#667eea")
                    if f:
                        st.plotly_chart(
                            f,
                            use_container_width=True,
                            key="tab3_track_weight_kg",
                        )

                st.info("Green shading = medication ON  |  Red shading = medication OFF")
                with st.expander("View All Sessions (raw data)"):
                    display_cols = [c for c in df_long.reset_index().columns if c not in ("_id", "sessions")]
                    st.dataframe(df_long.reset_index()[display_cols], use_container_width=True)
            else:
                st.info("No sessions recorded for this patient yet.")

with tab4:
    st.markdown('<p class="section-header">Power Modes (Battery Optimization)</p>', unsafe_allow_html=True)
    st.caption(
        "Low Power: ESP32 monitors at 1 Hz, samples 50 s @100 Hz on walk detect, "
        "then 20 s Bluetooth burst. High Power: continuous stream.")

    if "pwr_ser_left" not in st.session_state:
        st.session_state.pwr_ser_left = None
    if "pwr_ser_right" not in st.session_state:
        st.session_state.pwr_ser_right = None
    if "pwr_bound_left" not in st.session_state:
        st.session_state.pwr_bound_left = None
    if "pwr_bound_right" not in st.session_state:
        st.session_state.pwr_bound_right = None

    acq_mode = st.radio(
        "Acquisition mode",
        [ACQ_HIGH, ACQ_LOW],
        index=1,
        help="Low power uses buffering on ESP32 and transmits only during burst to save ~50× battery.",
        key="pwr_mode_radio",
    )

    st.markdown('<p class="section-header">Bluetooth / serial (per foot)</p>', unsafe_allow_html=True)
    _comports = _enumerate_serial_ports()
    _port_row1, _port_row2 = st.columns([1, 1])
    with _port_row1:
        if _comports:
            _devs  = [c.device for c in _comports]
            _fmt   = {c.device: _serial_port_dropdown_label(c) for c in _comports}
            _ix_l  = _devs.index(SERIAL_PORT_LEFT) if SERIAL_PORT_LEFT in _devs else 0
            st.selectbox("Left foot", options=_devs,
                         format_func=lambda d, m=_fmt: m.get(d, d),
                         index=_ix_l, key="pwr_port_left_dd")
        else:
            st.text_input("Left foot (device path)", value=SERIAL_PORT_LEFT, key="pwr_port_left_txt")
    with _port_row2:
        if _comports:
            _devs_r = [c.device for c in _comports]
            _fmt_r  = {c.device: _serial_port_dropdown_label(c) for c in _comports}
            _ix_r   = _devs_r.index(SERIAL_PORT_RIGHT) if SERIAL_PORT_RIGHT in _devs_r else 0
            st.selectbox("Right foot", options=_devs_r,
                         format_func=lambda d, m=_fmt_r: m.get(d, d),
                         index=_ix_r, key="pwr_port_right_dd")
        else:
            st.text_input("Right foot (device path)", value=SERIAL_PORT_RIGHT, key="pwr_port_right_txt")
    if st.button("Refresh port list", key="pwr_serial_refresh"):
        st.rerun()

    col_btn, col_disc, _ = st.columns([1, 1, 2])
    with col_btn:
        start_pwr = st.button("Start Collection", type="primary", use_container_width=True, key="pwr_start_btn")
    with col_disc:
        disconnect_pwr = st.button("Disconnect devices", use_container_width=True, key="pwr_disc_btn")

    if disconnect_pwr and (st.session_state.pwr_ser_left is not None or st.session_state.pwr_ser_right is not None):
        try:
            if st.session_state.pwr_ser_left  is not None and getattr(st.session_state.pwr_ser_left,  "is_open", False):
                st.session_state.pwr_ser_left.close()
            if st.session_state.pwr_ser_right is not None and getattr(st.session_state.pwr_ser_right, "is_open", False):
                st.session_state.pwr_ser_right.close()
        except Exception:
            pass
        st.session_state.pwr_ser_left  = None
        st.session_state.pwr_ser_right = None
        st.session_state.pwr_bound_left  = None
        st.session_state.pwr_bound_right = None
        st.session_state.auto_loop_pwr   = False
        st.info("Devices disconnected.")

    if start_pwr or st.session_state.get("auto_loop_pwr", False):
        if start_pwr:
             st.session_state.auto_loop_pwr = False # Reset if manually clicked
        duration_effective = 30
        is_low_power = (acq_mode == ACQ_LOW)

        st.markdown("---")
        st.markdown('<p class="section-header">Data Collection</p>', unsafe_allow_html=True)
        pwr_container = st.container()

        if is_low_power:
            pwr_container.info("Low Power mode active. Monitor status below:")
            live_progress = None
            live_time     = pwr_container.empty()
            live_chart = live_left = live_right = None
            hide_all_live_ui = True
            ui_interval = 0.5
        else:
            pwr_container.info("High power continuous capture.")
            live_progress = pwr_container.progress(0)
            live_time     = pwr_container.empty()
            st.markdown("**Force Sum**")
            live_chart = st.line_chart(
                pd.DataFrame(columns=["Sum Left", "Sum Right"]),
                use_container_width=True,
            )
            table_col1, table_col2 = pwr_container.columns(2)
            with table_col1:
                st.markdown("**Left Foot Forces**")
                live_left = st.empty()
            with table_col2:
                st.markdown("**Right Foot Forces**")
                live_right = st.empty()
            hide_all_live_ui = False
            ui_interval = LIVE_UI_UPDATE_INTERVAL_DEFAULT

        if _enumerate_serial_ports():
            port_left  = str(st.session_state.get("pwr_port_left_dd",  SERIAL_PORT_LEFT)).strip()
            port_right = str(st.session_state.get("pwr_port_right_dd", SERIAL_PORT_RIGHT)).strip()
        else:
            port_left  = str(st.session_state.get("pwr_port_left_txt",  SERIAL_PORT_LEFT)  or SERIAL_PORT_LEFT).strip()
            port_right = str(st.session_state.get("pwr_port_right_txt", SERIAL_PORT_RIGHT) or SERIAL_PORT_RIGHT).strip()

        if port_left == port_right:
            st.error("Left and right foot must use two different serial ports.")
            st.stop()

        ser_left_ok = (
            st.session_state.pwr_ser_left is not None
            and getattr(st.session_state.pwr_ser_left, "is_open", False)
        )
        ser_right_ok = (
            st.session_state.pwr_ser_right is not None
            and getattr(st.session_state.pwr_ser_right, "is_open", False)
        )
        bound_l     = st.session_state.get("pwr_bound_left")
        bound_r     = st.session_state.get("pwr_bound_right")
        ports_match = bound_l == port_left and bound_r == port_right
        need_open   = (not ser_left_ok or not ser_right_ok or not ports_match)

        if need_open:
            try:
                for p in ("pwr_ser_left", "pwr_ser_right"):
                    s = st.session_state.get(p)
                    if s is not None:
                        try:    s.close()
                        except: pass
                st.session_state.pwr_ser_left = serial.Serial(port_left, BAUD_RATE, timeout=SERIAL_TIMEOUT)
                time.sleep(SERIAL_OPEN_STAGGER_SEC)
                st.session_state.pwr_ser_right = serial.Serial(port_right, BAUD_RATE, timeout=SERIAL_TIMEOUT)
                time.sleep(1.0)
                st.session_state.pwr_bound_left  = port_left
                st.session_state.pwr_bound_right = port_right
            except serial.SerialException as e:
                st.session_state.pwr_ser_left    = None
                st.session_state.pwr_ser_right   = None
                st.session_state.pwr_bound_left  = None
                st.session_state.pwr_bound_right = None
                st.error(f"Cannot open serial ports: {e}.")
                st.stop()

        # Send mode command to both ESP32s robustly
        try:
            if acq_mode == ACQ_LOW:
                for _ in range(2):
                    st.session_state.pwr_ser_left.write(b"LPSTART\n")
                    st.session_state.pwr_ser_right.write(b"LPSTART\n")
                    time.sleep(0.3)
            else:
                st.session_state.pwr_ser_left.write(b"HPSTART\n")
                st.session_state.pwr_ser_right.write(b"HPSTART\n")
        except Exception as e:
            st.error(f"Failed to set acquisition mode on ESP32: {e}")
            st.stop()

        _collect_kw = dict(
            duration=duration_effective,
            ser_left=st.session_state.pwr_ser_left,
            ser_right=st.session_state.pwr_ser_right,
            sample_interval=SAMPLE_INTERVAL,
            live_progress=live_progress,
            live_time=live_time,
            live_chart=live_chart,
            live_left=live_left,
            live_right=live_right,
            ui_update_interval=ui_interval,
            hide_all_live_ui=hide_all_live_ui,
            is_low_power=is_low_power,
        )
        if hide_all_live_ui:
            with st.spinner("Recording…"):
                raw_df, cop_x, cop_y, velocities, left_csv_bytes, right_csv_bytes = collect_live_gait_data(**_collect_kw)
        else:
            raw_df, cop_x, cop_y, velocities, left_csv_bytes, right_csv_bytes = collect_live_gait_data(**_collect_kw)

        if live_progress is not None:
            live_progress.empty()

        if raw_df.empty:
            st.error(
                "No merged gait data (missing left/right samples or merge failed). "
                "Check both serial connections and try again."
            )
            st.stop()

        st.success("Collection complete!")

        col_names = (["timestamp"] + [f"L{i}" for i in range(8)]
                     + [f"R{i}" for i in range(8)] + ["sum_left", "sum_right"])
        raw_df.columns = col_names
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

        with st.spinner("Filtering sensor data…"):
            filtered_df = filter_raw_df(raw_df)

        st.markdown("**Downloads**")
        dl_col1, dl_col2, dl_col3, dl_col4 = st.columns(4)
        with dl_col1:
            raw_bytes = raw_df.to_csv(sep="\t", index=False, header=False).encode("utf-8")
            st.download_button(
                label="⬇ Merged raw (.txt)", data=raw_bytes,
                file_name=f"gait_raw_{ts}.txt", mime="text/plain",
                use_container_width=True, key="pwr_dl_merged_raw_txt",
            )
        with dl_col2:
            filtered_bytes = filtered_df.to_csv(sep="\t", index=False, header=False).encode("utf-8")
            st.download_button(
                label="⬇ Merged filtered (.txt)", data=filtered_bytes,
                file_name=f"gait_filtered_{ts}.txt", mime="text/plain",
                use_container_width=True, key="pwr_dl_merged_filt_txt",
            )
        with dl_col3:
            st.download_button(
                label="⬇ Left foot (.csv)", data=left_csv_bytes,
                file_name=f"gait_left_{ts}.csv", mime="text/csv",
                use_container_width=True, key="pwr_dl_left_foot_csv",
            )
        with dl_col4:
            st.download_button(
                label="⬇ Right foot (.csv)", data=right_csv_bytes,
                file_name=f"gait_right_{ts}.csv", mime="text/csv",
                use_container_width=True, key="pwr_dl_right_foot_csv",
            )
        st.caption(
            "Left/right CSV: `timestamp_unix` + `s0`–`s7` forces (N), native timing from each serial stream; "
            "merged .txt is 100 Hz for the ML pipeline."
        )

        raw_df = filtered_df

        with st.spinner("Processing gait data…"):
            csv_string = raw_df.to_csv(sep="\t", index=False, header=False)
            file_like  = StringIO(csv_string)
            df_cop, ds = calculate_COP(file_like)

        st.markdown("---")
        st.markdown('<p class="section-header">Complete Gait Visualisation</p>', unsafe_allow_html=True)
        col1, col2 = st.columns(2, gap="large")
        with col1:
            st.plotly_chart(make_cop_figure(df_cop), use_container_width=True, key="pwr_cop_trajectories")
        with col2:
            st.plotly_chart(make_velocity_figure(df_cop[25].values.tolist()), use_container_width=True, key="pwr_cop_velocity")

        df_raw_indexed = pd.read_csv(
            StringIO(raw_df.to_csv(sep="\t", index=False, header=False)),
            sep="\t", header=None,
        ).apply(pd.to_numeric, errors="coerce").fillna(0)
        gait_fig = make_gait_cycle_figure(df_raw_indexed)
        if gait_fig is not None:
            st.plotly_chart(gait_fig, use_container_width=True, key="pwr_gait_cycle_force")
        else:
            st.info("Not enough gait cycles detected to plot force vs cycle phase.")

        with st.spinner("Running ML inference…"):
            results = run_pd_inference(df_cop)

        st.markdown("---")
        render_results_section(results)
        st.markdown("---")
        submitted, patient_info = render_patient_form("patient_form_pwr")
        if submitted and patient_info["patient_name"]:
            mode_label = "Low power collection" if acq_mode == ACQ_LOW else "High power collection"
            save_patient_session(patient_info, results, mode_label)

        if acq_mode == ACQ_LOW:
            st.markdown("---")
            save_path = os.path.abspath(f"LP_GaitData_{ts}.csv")
            raw_df.to_csv(save_path, sep="\t", index=False)
            st.success(f"Autosaved LP data locally to: `{save_path}`")
            
            st.info("Restarting Low Power collection cycle in 15 seconds. Please stand by...")
            time.sleep(15)
            st.session_state.auto_loop_pwr = True
            st.rerun()