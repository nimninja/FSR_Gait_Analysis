import streamlit as st
import pandas as pd
import numpy as np
import joblib
import time
import serial
import plotly.graph_objects as go
from io import StringIO
from MONGODBGET import get_database
from copscratch import calculate_COP, COP_features_foot
import datetime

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
    /* kill any white block-level wrappers */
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
    /* delta text */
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

    /* ── Radio — outer label ── */
    .stRadio > label,
    .stRadio > label p {
        color: #e2e8f0 !important;
        font-weight: 700 !important;
        font-size: 1.1rem !important;
    }
    /* ── Radio — pill container ── */
    div[role="radiogroup"] {
        background: #0f1b2d !important;
        padding: 0.9rem 1.4rem;
        border-radius: 14px;
        border: 1px solid #1e3a5f;
        box-shadow: 0 3px 12px rgba(0,0,0,0.4);
        gap: 0.5rem;
    }
    /* ── Radio — individual option labels ── */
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
BAUD_RATE = 9600
SERIAL_PORT_LEFT = "COM3"
SERIAL_PORT_RIGHT = "COM5"
NUM_SENSORS = 8
SORT_ORDER_LEFT = [4, 7, 5, 6, 2, 1, 3, 0]
SORT_ORDER_RIGHT = [4, 5, 7, 2, 6, 3, 1, 0]

l = [(-500, -800), (-700, -400), (-300, -400), (-700, 0), (-300, 0), (-700, 400), (-300, 400), (-500, 800)]
r = [(500, -800), (700, -400), (300, -400), (700, 0), (300, 0), (700, 400), (300, 400), (500, 800)]

# ======================================================
# ================== SHARED CHART HELPERS ==============
# ======================================================
_DARK_BG = '#0e0e0e'
_CARD_BG = '#0f1b2d'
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


# ======================================================
# ================== LIVE DATA =========================
# ======================================================
def collect_live_gait_data(duration=20):
    ser_left = serial.Serial(SERIAL_PORT_LEFT, BAUD_RATE)
    ser_right = serial.Serial(SERIAL_PORT_RIGHT, BAUD_RATE)
    time.sleep(2)
    data, cop_x, cop_y, velocities = [], [], [], [0]
    start, t0 = time.perf_counter(), time.perf_counter()
    last_ui_update = 0.0
    UI_DT = 0.15  # Update UI every 150ms

    while time.perf_counter() - start < duration:
        try:
            line_left = ser_left.readline().decode().strip()
            time.sleep(0.001)
            line_right = ser_right.readline().decode().strip()
            vl, vr = line_left.split(","), line_right.split(",")
            if len(vl) == NUM_SENSORS and len(vr) == NUM_SENSORS:
                fl = [resistance_to_force(analog_to_resistance(int(v))) for v in vl if v.isdigit()]
                fr = [resistance_to_force(analog_to_resistance(int(v))) for v in vr if v.isdigit()]
                if len(fl) == NUM_SENSORS and len(fr) == NUM_SENSORS:
                    fl = [fl[i] for i in SORT_ORDER_LEFT]
                    fr = [fr[i] for i in SORT_ORDER_RIGHT]
                    t = time.perf_counter() - t0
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
                            v = np.sqrt(dx ** 2 + dy ** 2) / 0.01
                            velocities.append(v)
                        else:
                            velocities.append(0)
                    data.append([t] + fl + fr + [sum_left, sum_right])

                    # ---------- LIVE UI UPDATE ----------
                    if t - last_ui_update >= UI_DT:
                        # Timer with progress
                        progress = min(1.0, t / duration)
                        live_progress.progress(progress)
                        live_time.markdown(f"### ⏱ **{t:.1f}s** / {duration}s")

                        # Update force sum chart
                        new_entry = pd.DataFrame({
                            "Time": [t],
                            "Sum Left": [sum_left],
                            "Sum Right": [sum_right]
                        }).set_index("Time")
                        live_chart.add_rows(new_entry)

                        # Update COP trajectory
                        if len(cop_x) > 0:
                            display_points = min(120, len(cop_x))
                            fig_cop = go.Figure()
                            fig_cop.add_trace(go.Scatter(
                                x=cop_x[-display_points:],
                                y=cop_y[-display_points:],
                                mode='lines',
                                line=dict(color='#f87171', width=2),
                                name='COP Path'
                            ))
                            fig_cop.update_layout(
                                xaxis_title="COP X",
                                yaxis_title="COP Y",
                                height=300,
                                showlegend=False,
                                yaxis=dict(scaleanchor="x", scaleratio=1),
                                **_dark_layout(margin=dict(t=20, b=40, l=40, r=20))
                            )
                            fig_cop.update_xaxes(showgrid=True, gridcolor=_GRID_COLOR, zeroline=True,
                                                 zerolinecolor=_ZERO_COLOR, color=_AXIS_COLOR)
                            fig_cop.update_yaxes(showgrid=True, gridcolor=_GRID_COLOR, zeroline=True,
                                                 zerolinecolor=_ZERO_COLOR, color=_AXIS_COLOR)
                            live_cop_chart.plotly_chart(fig_cop, use_container_width=True)

                        # Update force tables
                        left_data = [[f"L{i + 1}", f"{fl[i]:.1f}"] for i in range(8)]
                        left_data.append(["**Sum Left**", f"**{sum_left:.1f}**"])
                        live_left.dataframe(
                            pd.DataFrame(left_data, columns=["Sensor", "Force (N)"]),
                            use_container_width=True,
                            hide_index=True
                        )

                        right_data = [[f"R{i + 1}", f"{fr[i]:.1f}"] for i in range(8)]
                        right_data.append(["**Sum Right**", f"**{sum_right:.1f}**"])
                        live_right.dataframe(
                            pd.DataFrame(right_data, columns=["Sensor", "Force (N)"]),
                            use_container_width=True,
                            hide_index=True
                        )

                        last_ui_update = t
        except:
            continue
    ser_left.close();
    ser_right.close()
    return pd.DataFrame(data), cop_x, cop_y, velocities


# ======================================================
# ================== MODEL ACCURACIES ==================
# ======================================================
# Set these to your validation-set accuracies (0.0 → 1.0).
# These are the M1_acc and M2_acc weights in the ensemble formula.
BINARY_MODEL_ACCURACY = 0.85  # binary logistic/SVM accuracy
XGB_MODEL_ACCURACY = 0.88  # XGBoost multiclass accuracy


def run_pd_inference(df):
    feats = COP_features_foot(df[23], df[24])
    feats_df = pd.DataFrame([feats])
    binary_clf = joblib.load("binary_pd_model.pkl")
    severity_clf = joblib.load("severity_pd_model.pkl")
    scaler_bin = joblib.load("scaler_binary.pkl")
    scaler_sev = joblib.load("scaler_severity.pkl")
    class_names_sev = joblib.load("class_names.pkl")
    clf_xgb = joblib.load("pd_multiclass_xgb.pkl")
    scaler_xgb = joblib.load("scaler.pkl")
    class_names_xgb = joblib.load("class_namesxgb.pkl")

    binary_features = ['std_x', 'std_y', 'path_length', 'mean_velocity', 'std_velocity', 'jerk_std']
    severity_features = ['mean_y', 'range_y', 'rms_x', 'max_velocity', 'jerk_std']
    features_xgb = ['std_x', 'std_y', 'path_length', 'mean_velocity', 'std_velocity', 'jerk_std', 'mean_y', 'range_y',
                    'rms_x', 'max_velocity']

    # ── Model 1: Binary classifier → PD probability (D1) ──────────────────
    Xb = scaler_bin.transform(feats_df[binary_features])
    pd_prob = binary_clf.predict_proba(Xb)[0, 1]  # D1

    # ── Model 2: XGBoost → convert to PD probability (D2) ─────────────────
    Xx = scaler_xgb.transform(feats_df[features_xgb])
    probs = clf_xgb.predict_proba(Xx)[0]
    pred_idx = probs.argmax()
    xgb_label = class_names_xgb[pred_idx]
    xgb_conf = probs[pred_idx]

    # D2 = confidence if XGBoost predicts PD, else (1 - confidence)
    xgb_pd_prob = float(xgb_conf) if xgb_label != "Control" else float(1.0 - xgb_conf)

    # ── Ensemble: weighted by (accuracy + per-sample confidence) ──────────
    M1_w = BINARY_MODEL_ACCURACY + float(pd_prob)
    M2_w = XGB_MODEL_ACCURACY + float(xgb_conf)

    blended_prob = (M1_w * pd_prob + M2_w * xgb_pd_prob) / (M1_w + M2_w)
    blended_label = "PD" if blended_prob >= 0.5 else "Control"

    # ── Severity: only run if ensemble says PD, always None if Control ─────
    severity = None
    if blended_label == "PD":
        Xs = scaler_sev.transform(feats_df[severity_features])
        sev_idx = severity_clf.predict(Xs)[0]
        severity = class_names_sev[sev_idx]

    return {
        # Individual model outputs
        "pd_prob": pd_prob,
        "binary_label": "Control" if pd_prob < 0.5 else "PD",
        "severity": severity,
        "xgb_label": xgb_label,
        "xgb_conf": xgb_conf,
        "xgb_pd_prob": xgb_pd_prob,
        # Ensemble outputs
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
    dbname = get_database()
    collection_name = dbname["patients"]
    patient_doc = collection_name.find_one({"patient_name": patient_info["patient_name"]})
    session_record = {"timestamp": datetime.datetime.now(), "test_type": mode, **results, **patient_info}

    def convert_numpy(obj):
        if isinstance(obj, dict):
            return {k: convert_numpy(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy(v) for v in obj]
        elif isinstance(obj, np.generic):
            return obj.item()
        else:
            return obj

    session_record = convert_numpy(session_record)

    if patient_doc is None:
        new_patient = {**patient_info, "sessions": [session_record]}
        collection_name.insert_one(new_patient)
        st.success("New patient added and session recorded.")
    else:
        collection_name.update_one({"_id": patient_doc["_id"]}, {"$push": {"sessions": session_record}})
        st.success("Session recorded for existing patient.")


# ======================================================
# ================== SHARED CHART HELPERS ==============
# ======================================================
def make_cop_figure(x_vals, y_vals):
    """Styled COP trajectory figure — dark theme."""
    fig = go.Figure()
    # Glow trail
    fig.add_trace(go.Scatter(
        x=x_vals, y=y_vals,
        mode='lines',
        line=dict(color='rgba(255,75,75,0.18)', width=8),
        showlegend=False, hoverinfo='skip'
    ))
    # Main line
    fig.add_trace(go.Scatter(
        x=x_vals, y=y_vals,
        mode='lines',
        line=dict(color='#f87171', width=2),
        name='COP Path'
    ))
    # Start marker
    fig.add_trace(go.Scatter(
        x=[x_vals[0]], y=[y_vals[0]],
        mode='markers',
        marker=dict(color='#34d399', size=12, symbol='circle',
                    line=dict(color='#0e0e0e', width=2)),
        name='Start'
    ))
    # End marker
    fig.add_trace(go.Scatter(
        x=[x_vals[-1]], y=[y_vals[-1]],
        mode='markers',
        marker=dict(color='#f87171', size=12, symbol='square',
                    line=dict(color='#0e0e0e', width=2)),
        name='End'
    ))
    fig.update_layout(
        title=dict(text="COP Trajectory", font=dict(size=15, color=_TITLE_COLOR), x=0.5),
        xaxis_title="COP X (mm)",
        yaxis_title="COP Y (mm)",
        height=420,
        legend=dict(orientation="h", y=-0.18, font=dict(color=_AXIS_COLOR)),
        yaxis=dict(scaleanchor="x", scaleratio=1),
        **_dark_layout()
    )
    fig.update_xaxes(showgrid=True, gridcolor=_GRID_COLOR, zeroline=True,
                     zerolinecolor=_ZERO_COLOR, color=_AXIS_COLOR)
    fig.update_yaxes(showgrid=True, gridcolor=_GRID_COLOR, zeroline=True,
                     zerolinecolor=_ZERO_COLOR, color=_AXIS_COLOR)
    return fig


def make_velocity_figure(velocities):
    """Styled COP velocity figure — dark theme."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        y=velocities,
        mode='lines',
        fill='tozeroy',
        fillcolor='rgba(29,78,216,0.18)',
        line=dict(color='#60a5fa', width=2),
        name='Velocity'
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
    """Render the ML inference results block with ensemble score."""
    st.markdown('<p class="section-header">ML Inference Results</p>', unsafe_allow_html=True)

    blended_pct = results['blended_prob'] * 100
    is_pd = results['blended_label'] == "PD"
    severity = results['severity'] if results['severity'] else "N/A"

    # ── Row 1: Ensemble result — the headline number ──────────────────────
    st.markdown("##### Ensemble Prediction")
    c1, c2, c3 = st.columns([1.2, 1, 1])
    c1.metric(
        "Blended PD Probability",
        f"{blended_pct:.1f}%",
        delta="High risk" if is_pd else "Low risk",
        delta_color="inverse" if is_pd else "normal"
    )
    c2.metric("Ensemble Label", results['blended_label'])
    c3.metric("Severity", severity)

    # ── Formula breakdown ─────────────────────────────────────────────────
    m1w = results['M1_weight']
    m2w = results['M2_weight']
    total_w = m1w + m2w
    with st.expander("Show ensemble weight breakdown", expanded=False):
        st.markdown(
            f"""
            | | Binary Model | XGBoost |
            |---|---|---|
            | **PD Probability** | {results['pd_prob'] * 100:.1f}% | {results['xgb_pd_prob'] * 100:.1f}% |
            | **Accuracy (fixed)** | {BINARY_MODEL_ACCURACY * 100:.0f}% | {XGB_MODEL_ACCURACY * 100:.0f}% |
            | **Confidence (this sample)** | {results['pd_prob'] * 100:.1f}% | {results['xgb_conf'] * 100:.1f}% |
            | **Total weight** | {m1w:.3f} ({m1w / total_w * 100:.1f}%) | {m2w:.3f} ({m2w / total_w * 100:.1f}%) |

            **Formula:** `({m1w:.3f} × {results['pd_prob'] * 100:.1f}% + {m2w:.3f} × {results['xgb_pd_prob'] * 100:.1f}%) / {total_w:.3f} = {blended_pct:.1f}%`
            """
        )

    # ── Row 2: Individual model outputs ───────────────────────────────────
    st.markdown("##### Individual Models")
    col1, col2, col3 = st.columns(3)
    col1.metric("Binary Model", f"{results['pd_prob'] * 100:.1f}%",
                delta=results['binary_label'])
    col2.metric("XGBoost Label", f"{results['xgb_label']}",
                delta=f"{results['xgb_conf'] * 100:.1f}% confidence")
    col3.metric("XGBoost PD Prob", f"{results['xgb_pd_prob'] * 100:.1f}%")


def render_patient_form(form_key):
    """Render the patient information form and return (submitted, patient_info)."""
    st.markdown('<p class="section-header">Patient Information</p>', unsafe_allow_html=True)
    with st.form(form_key):
        col_a, col_b = st.columns(2)
        with col_a:
            name = st.text_input("Patient Name", placeholder="Doe, John")
            age = st.number_input("Age", min_value=0, max_value=120, step=1)
            gender = st.selectbox("Gender", ["Male", "Female", "Other"])
        with col_b:
            ethnicity = st.selectbox("Ethnicity",
                                     ["African American", "Asian", "Caucasian", "Native American", "Hispanic", "White",
                                      "Other"])
            weight = st.number_input("Weight (kg)", min_value=0.0, step=0.1)
            medication_state = st.selectbox("Medication State", ["ON", "OFF"], index=0)

        submitted = st.form_submit_button("Save Session", use_container_width=True)

    patient_info = {
        "patient_name": name.strip(), "age": age, "gender": gender,
        "ethnicity": ethnicity, "weight_kg": weight, "medication_state": medication_state
    }
    return submitted, patient_info


# ======================================================
# ================== TABS =============================
# ======================================================
tab1, tab2 = st.tabs(["Gait Analysis", "Patient Tracking"])

# ---------------- TAB 1: GAIT ANALYSIS ----------------
with tab1:
    mode = st.radio("**Choose Input Method:**", ["Upload gait file", "Live sensor collection"], horizontal=True)

    # ── UPLOAD MODE ──────────────────────────────────────────
    if mode == "Upload gait file":
        uploaded_file = st.file_uploader("Upload gait .txt file", type=["txt"])

        if uploaded_file:
            with st.spinner("Analysing gait data..."):
                df, _ = calculate_COP(uploaded_file)
                results = run_pd_inference(df)

            st.markdown('<p class="section-header">Gait Visualisation</p>', unsafe_allow_html=True)
            col1, col2 = st.columns(2, gap="large")
            with col1:
                fig = make_cop_figure(df[23].values.tolist(), df[24].values.tolist())
                st.plotly_chart(fig, use_container_width=True)
            with col2:
                fig = make_velocity_figure(df[25].values.tolist())
                st.plotly_chart(fig, use_container_width=True)

            st.markdown("---")
            render_results_section(results)
            st.markdown("---")
            submitted, patient_info = render_patient_form("patient_form_file")
            if submitted and patient_info["patient_name"]:
                save_patient_session(patient_info, results, mode)

    # ── LIVE MODE ─────────────────────────────────────────────
    if mode == "Live sensor collection":
        duration = st.slider("Collection duration (seconds)", 5, 180, 30)

        col_btn, _ = st.columns([1, 3])
        with col_btn:
            start_live = st.button("Start Live Collection", type="primary", use_container_width=True)

        if start_live:
            st.markdown("---")
            st.markdown('<p class="section-header">Live Data Collection</p>', unsafe_allow_html=True)

            # Create placeholders for live updates
            live_container = st.container()
            live_progress = live_container.progress(0)
            live_time = live_container.empty()

            st.markdown("")  # Spacer

            # Row 1: Force sum chart and COP trajectory
            chart_col1, chart_col2 = live_container.columns([1, 1])
            with chart_col1:
                st.markdown("**Force Sum**")
                live_chart = st.line_chart(pd.DataFrame(columns=["Sum Left", "Sum Right"]))

            with chart_col2:
                st.markdown("**COP Trajectory**")
                live_cop_chart = st.empty()

            st.markdown("")  # Spacer

            # Row 2: Force tables
            table_col1, table_col2 = live_container.columns(2)
            with table_col1:
                st.markdown("**Left Foot Forces**")
                live_left = st.empty()

            with table_col2:
                st.markdown("**Right Foot Forces**")
                live_right = st.empty()

            # Start collection
            raw_df, cop_x, cop_y, velocities = collect_live_gait_data(duration)

            # Clear progress bar
            live_progress.empty()

            st.success("Collection complete!")

            # ── Save raw data as tab-separated .txt ───────────────────────
            # Columns: timestamp, L0-L7 (force), R0-R7 (force), sum_left, sum_right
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

            st.markdown("---")
            st.markdown('<p class="section-header">Complete Gait Visualisation</p>', unsafe_allow_html=True)
            col1, col2 = st.columns(2, gap="large")
            with col1:
                fig = make_cop_figure(cop_x, cop_y)
                st.plotly_chart(fig, use_container_width=True)
            with col2:
                fig = make_velocity_figure(velocities)
                st.plotly_chart(fig, use_container_width=True)

            # Continue with inference
            with st.spinner("Running ML inference..."):
                # Convert DataFrame to StringIO object for calculate_COP
                # calculate_COP expects: timestamp, L0-L7, R0-R7, sum_left, sum_right
                csv_string = raw_df.to_csv(sep='\t', index=False, header=False)
                file_like = StringIO(csv_string)
                df, _ = calculate_COP(file_like)
                results = run_pd_inference(df)

            st.markdown("---")
            render_results_section(results)
            st.markdown("---")
            submitted, patient_info = render_patient_form("patient_form_live")
            if submitted and patient_info["patient_name"]:
                save_patient_session(patient_info, results, mode)

# ---------------- TAB 2: PATIENT TRACKING ----------------
with tab2:
    st.markdown('<p class="section-header">Track Patient Longitudinal Data</p>', unsafe_allow_html=True)
    patient_name = st.text_input("Patient Name (Tab2)", placeholder="Doe, John")

    if patient_name.strip() != "":
        dbname = get_database()
        collection_name = dbname["patients"]
        patient_doc = collection_name.find_one({"patient_name": patient_name.strip()})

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
                        # Region spans from midpoint to previous session to midpoint to next session
                        # so each point "owns" the area around it with no gaps/overlaps
                        t = timestamps[i]
                        if i == 0:
                            x0 = t - (timestamps[1] - timestamps[0]) / 2
                        else:
                            x0 = t - (t - timestamps[i - 1]) / 2

                        if i == len(timestamps) - 1:
                            x1 = t + (timestamps[-1] - timestamps[-2]) / 2
                        else:
                            x1 = t + (timestamps[i + 1] - t) / 2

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
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=timestamps, y=vals,
                        mode='lines+markers',
                        name=label,
                        line=dict(color=color, width=2),
                        marker=dict(size=7)
                    ))
                    add_med_shading(fig, timestamps, med_states)
                    fig.update_layout(
                        yaxis_title=label,
                        xaxis_title="Session",
                        template="plotly_white",
                        height=280,
                        margin=dict(t=30, b=30, l=40, r=20),
                        showlegend=False
                    )
                    if y_format:
                        fig.update_yaxes(tickformat=y_format)
                    return fig


                # SECTION 1: PD Classification
                st.markdown('<p class="section-header">PD Classification</p>', unsafe_allow_html=True)

                # Primary: blended ensemble probability
                fig = make_feature_chart("blended_prob", "Blended Ensemble Probability", "#60a5fa", ".0%")
                if fig:
                    fig.add_hline(y=0.5, line_dash="dash", line_color="#f87171",
                                  annotation_text="Decision threshold (0.5)",
                                  annotation_position="top left",
                                  annotation_font_color="#f87171")
                    st.plotly_chart(fig, use_container_width=True)

                # Secondary: individual model probabilities overlaid
                if "pd_prob" in df_long.columns and "xgb_pd_prob" in df_long.columns:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=timestamps,
                        y=pd.to_numeric(df_long["pd_prob"], errors="coerce"),
                        mode='lines+markers', name='Binary Model',
                        line=dict(color='#34d399', width=2, dash='dot'),
                        marker=dict(size=6)
                    ))
                    fig.add_trace(go.Scatter(
                        x=timestamps,
                        y=pd.to_numeric(df_long["xgb_pd_prob"], errors="coerce"),
                        mode='lines+markers', name='XGBoost',
                        line=dict(color='#fb923c', width=2, dash='dot'),
                        marker=dict(size=6)
                    ))
                    fig.add_trace(go.Scatter(
                        x=timestamps,
                        y=pd.to_numeric(df_long["blended_prob"], errors="coerce"),
                        mode='lines+markers', name='Ensemble (blended)',
                        line=dict(color='#60a5fa', width=3),
                        marker=dict(size=8)
                    ))
                    fig.add_hline(y=0.5, line_dash="dash", line_color="#f87171", opacity=0.6)
                    add_med_shading(fig, timestamps, med_states)
                    fig.update_layout(
                        yaxis_title="PD Probability",
                        xaxis_title="Session",
                        height=320,
                        margin=dict(t=30, b=30, l=40, r=20),
                        legend=dict(orientation="h", y=-0.25, font=dict(color=_AXIS_COLOR)),
                        paper_bgcolor=_CARD_BG,
                        plot_bgcolor=_CARD_BG,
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
                        mode='lines+markers',
                        text=df_long["xgb_label"],
                        hovertemplate="%{text}<extra></extra>",
                        line=dict(color='#60a5fa', width=2),
                        marker=dict(size=8)
                    ))
                    add_med_shading(fig, timestamps, med_states)
                    fig.update_layout(
                        yaxis=dict(tickvals=list(label_map.values()), ticktext=list(label_map.keys()),
                                   title="XGBoost Label"),
                        xaxis_title="Session",
                        paper_bgcolor=_CARD_BG,
                        plot_bgcolor=_CARD_BG,
                        font=dict(color=_AXIS_COLOR),
                        height=280,
                        margin=dict(t=30, b=30, l=80, r=20),
                        showlegend=False
                    )
                    fig.update_xaxes(gridcolor=_GRID_COLOR, color=_AXIS_COLOR)
                    fig.update_yaxes(gridcolor=_GRID_COLOR, color=_AXIS_COLOR)
                    st.plotly_chart(fig, use_container_width=True)

                # SECTION 2: COP Spatial Features
                st.markdown('<p class="section-header">Centre of Pressure — Spatial</p>', unsafe_allow_html=True)
                col1, col2, col3 = st.columns(3)
                spatial_features = [
                    ("std_x", "COP Std X (mm)", "#1f77b4"),
                    ("std_y", "COP Std Y (mm)", "#ff7f0e"),
                    ("rms_x", "COP RMS X (mm)", "#2ca02c"),
                    ("mean_y", "COP Mean Y (mm)", "#d62728"),
                    ("range_y", "COP Range Y (mm)", "#9467bd"),
                    ("path_length", "Path Length (mm)", "#8c564b"),
                ]
                cols = [col1, col2, col3]
                for idx, (feat, label, color) in enumerate(spatial_features):
                    with cols[idx % 3]:
                        fig = make_feature_chart(feat, label, color)
                        if fig:
                            st.plotly_chart(fig, use_container_width=True)

                st.markdown("---")

                # SECTION 3: Gait Dynamics
                st.markdown('<p class="section-header">Gait Dynamics</p>', unsafe_allow_html=True)
                col1, col2, col3 = st.columns(3)
                dynamics_features = [
                    ("mean_velocity", "Mean COP Velocity (mm/s)", "#17becf"),
                    ("max_velocity", "Max COP Velocity (mm/s)", "#bcbd22"),
                    ("std_velocity", "Velocity Std Dev (mm/s)", "#e377c2"),
                ]
                for idx, (feat, label, color) in enumerate(dynamics_features):
                    with [col1, col2, col3][idx]:
                        fig = make_feature_chart(feat, label, color)
                        if fig:
                            st.plotly_chart(fig, use_container_width=True)

                st.markdown("---")

                # SECTION 4: Movement Complexity
                st.markdown('<p class="section-header">Movement Complexity</p>', unsafe_allow_html=True)
                col1, col2 = st.columns(2)
                with col1:
                    fig = make_feature_chart("jerk_std", "Jerk Std Dev", "#FF4B4B")
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)
                with col2:
                    fig = make_feature_chart("weight_kg", "Body Weight (kg)", "#667eea")
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)

                st.info("Green shading = medication ON  |  Red shading = medication OFF")

                with st.expander("View All Sessions (raw data)"):
                    display_cols = [c for c in df_long.reset_index().columns if c not in ("_id", "sessions")]
                    st.dataframe(df_long.reset_index()[display_cols], use_container_width=True)

            else:
                st.info("No sessions recorded for this patient yet.")