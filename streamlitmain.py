import streamlit as st
import pandas as pd
import numpy as np
import joblib
import time
import serial
import plotly.graph_objects as go
from MONGODBGET import get_database


st.write("serial module path:", serial.__file__)
from copscratch import calculate_COP, COP_features_foot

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
    /* Main container styling */
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
    }

    /* Title styling */
    .main-title {
        font-size: 3.5rem;
        font-weight: 800;
        text-align: center;
        color: white;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        margin-bottom: 0.5rem;
    }

    .subtitle {
        text-align: center;
        color: #e0e0e0;
        font-size: 1.3rem;
        margin-bottom: 2rem;
    }

    /* Section headers */
    .section-header {
        font-size: 1.8rem;
        font-weight: 700;
        color: #667eea;
        margin-bottom: 1.5rem;
        border-bottom: 3px solid #667eea;
        padding-bottom: 0.5rem;
    }

    /* Metric cards */
    div[data-testid="stMetricValue"] {
        font-size: 2.5rem;
        font-weight: 700;
        color: #667eea;
    }

    /* Button styling */
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: 700;
        border-radius: 12px;
        padding: 0.75rem 2.5rem;
        border: none;
        box-shadow: 0 4px 8px rgba(0,0,0,0.25);
        transition: all 0.3s ease;
        font-size: 1.1rem;
    }

    .stButton>button:hover {
        transform: translateY(-3px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.35);
    }

    /* Radio buttons - FIX WHITE TEXT */
    div[role="radiogroup"] {
        background: white;
        padding: 1.2rem;
        border-radius: 12px;
        box-shadow: 0 3px 6px rgba(0,0,0,0.15);
    }

    div[role="radiogroup"] label {
        color: #333 !important;
        font-weight: 600 !important;
        font-size: 1.1rem !important;
    }

    /* Radio button text fix */
    .stRadio > label {
        color: white !important;
        font-weight: 700 !important;
        font-size: 1.2rem !important;
    }

    /* File uploader styling */
    .stFileUploader {
        background: white;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 3px 6px rgba(0,0,0,0.15);
    }

    /* Dataframe styling */
    div[data-testid="stDataFrame"] {
        border-radius: 8px;
        overflow: hidden;
    }

    /* Info/Warning boxes */
    .stAlert {
        border-radius: 10px;
        border: none;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

# ======================================================
# ================== HEADER ============================
# ======================================================
st.markdown('<h1 class="main-title">GaitSense</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">GaitSense</p>',
            unsafe_allow_html=True)

# ======================================================
# ================== CONSTANTS =========================
# ======================================================
V_IN = 3.3
R_FIXED = 10000.0
BAUD_RATE = 9600
SERIAL_PORT_LEFT = "COM4"
SERIAL_PORT_RIGHT = "COM5"
NUM_SENSORS = 8
SORT_ORDER_LEFT = [4, 7, 5, 6, 2, 1, 3, 0]
SORT_ORDER_RIGHT = [4, 5, 7, 2, 6, 3, 1, 0]

# Sensor coordinates
l = [
    (-500, -800), (-700, -400), (-300, -400), (-700, 0),
    (-300, 0), (-700, 400), (-300, 400), (-500, 800)
]
r = [
    (500, -800), (700, -400), (300, -400), (700, 0),
    (300, 0), (700, 400), (300, 400), (500, 800)
]


# ======================================================
# ================== CONVERSIONS =======================
# ======================================================
def analog_to_resistance(val):
    if val <= 0:
        return float("inf")
    v_out = val * V_IN / 4095.0
    return R_FIXED * (V_IN / v_out - 1)


def resistance_to_force(res):
    if res <= 0 or res == float("inf"):
        return 0.0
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

    data = []
    cop_x = []
    cop_y = []
    velocities = [0]

    start = time.perf_counter()
    t0 = start
    last_ui_update = 0.0

    # OPTIMIZED: Update every 150ms for smooth performance
    UI_DT = 0.15

    while time.perf_counter() - start < duration:
        try:
            line_left = ser_left.readline().decode().strip()
            time.sleep(0.001) #sleep to reduce lag
            line_right = ser_right.readline().decode().strip()
            vl = line_left.split(",")
            vr = line_right.split(",")

            if len(vl) == NUM_SENSORS and len(vr) == NUM_SENSORS:
                fl = [resistance_to_force(analog_to_resistance(int(v))) for v in vl if v.isdigit()]
                fr = [resistance_to_force(analog_to_resistance(int(v))) for v in vr if v.isdigit()]

                if len(fl) == NUM_SENSORS and len(fr) == NUM_SENSORS:
                    fl = [fl[i] for i in SORT_ORDER_LEFT]
                    fr = [fr[i] for i in SORT_ORDER_RIGHT]

                    t = time.perf_counter() - t0
                    sum_left = sum(fl)
                    sum_right = sum(fr)

                    # Calculate COP on the fly
                    total_force = sum_left + sum_right
                    if total_force > 0:
                        cop_x_val = sum(fl[i] * l[i][0] for i in range(8)) + sum(fr[i] * r[i][0] for i in range(8))
                        cop_y_val = sum(fl[i] * l[i][1] for i in range(8)) + sum(fr[i] * r[i][1] for i in range(8))
                        cop_x_val /= total_force
                        cop_y_val /= total_force
                        cop_x.append(cop_x_val)
                        cop_y.append(cop_y_val)

                        # Calculate velocity
                        if len(cop_x) > 1:
                            dx = cop_x[-1] - cop_x[-2]
                            dy = cop_y[-1] - cop_y[-2]
                            v = np.sqrt(dx ** 2 + dy ** 2) / 0.01
                            velocities.append(v)
                        else:
                            velocities.append(0)

                    row = [t] + fl + fr + [sum_left, sum_right]
                    data.append(row)

                    # ---------- OPTIMIZED LIVE UPDATE ----------
                    if t - last_ui_update >= UI_DT:
                        # Timer with progress
                        progress = min(1.0, t / duration)
                        live_progress.progress(progress)
                        live_time.markdown(f"### ⏱ **{t:.1f}s** / {duration}s")

                        # Update force sum chart (FAST)
                        new_entry = pd.DataFrame({
                            "Time": [t],
                            "Sum Left": [sum_left],
                            "Sum Right": [sum_right]
                        }).set_index("Time")
                        live_chart.add_rows(new_entry)

                        # Update COP trajectory (FAST - last 120 points)
                        if len(cop_x) > 0:
                            display_points = min(120, len(cop_x))
                            fig_cop = go.Figure()
                            fig_cop.add_trace(go.Scatter(
                                x=cop_x[-display_points:],
                                y=cop_y[-display_points:],
                                mode='lines',
                                line=dict(color='#FF4B4B', width=2),
                                name='COP Path'
                            ))
                            fig_cop.update_layout(
                                xaxis_title="COP X",
                                yaxis_title="COP Y",
                                height=300,
                                showlegend=False,
                                template="plotly_white",
                                margin=dict(l=20, r=20, t=20, b=20),
                                yaxis=dict(scaleanchor="x", scaleratio=1)
                            )
                            live_cop_chart.plotly_chart(fig_cop, use_container_width=True)

                        # Update force tables (FAST)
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

        except Exception as e:
            continue

    ser_left.close()
    ser_right.close()

    return pd.DataFrame(data), cop_x, cop_y, velocities


# ======================================================
# ================== ML PIPELINE =======================
# ======================================================
def run_pd_inference(df):
    feats = COP_features_foot(df[23], df[24])
    feats_df = pd.DataFrame([feats])

    # ---- Load models ----
    binary_clf = joblib.load("binary_pd_model.pkl")
    severity_clf = joblib.load("severity_pd_model.pkl")
    scaler_bin = joblib.load("scaler_binary.pkl")
    scaler_sev = joblib.load("scaler_severity.pkl")
    class_names_sev = joblib.load("class_names.pkl")
    clf_xgb = joblib.load("pd_multiclass_xgb.pkl")
    scaler_xgb = joblib.load("scaler.pkl")
    class_names_xgb = joblib.load("class_namesxgb.pkl")

    binary_features = [
        'std_x', 'std_y', 'path_length',
        'mean_velocity', 'std_velocity', 'jerk_std'
    ]
    severity_features = [
        'mean_y', 'range_y', 'rms_x',
        'max_velocity', 'jerk_std'
    ]
    features_xgb = [
        'std_x', 'std_y', 'path_length', 'mean_velocity',
        'std_velocity', 'jerk_std',
        'mean_y', 'range_y', 'rms_x', 'max_velocity'
    ]

    # ---- Binary ----
    Xb = scaler_bin.transform(feats_df[binary_features])
    pd_prob = binary_clf.predict_proba(Xb)[0, 1]

    severity = None
    if pd_prob >= 0.5:
        Xs = scaler_sev.transform(feats_df[severity_features])
        sev_idx = severity_clf.predict(Xs)[0]
        severity = class_names_sev[sev_idx]

    # ---- XGBoost ----
    Xx = scaler_xgb.transform(feats_df[features_xgb])
    probs = clf_xgb.predict_proba(Xx)[0]
    pred_idx = probs.argmax()

    return {
        "pd_prob": pd_prob,
        "binary_label": "Control" if pd_prob < 0.5 else "PD",
        "severity": severity,
        "xgb_label": class_names_xgb[pred_idx],
        "xgb_conf": probs[pred_idx],
        **feats  # unpack each feature as its own entry
    }


# ======================================================
# ================== UI MODE ===========================
# ======================================================
st.markdown("---")
mode = st.radio(
    "**Choose Input Method:**",
    ["Upload gait file", "Live sensor collection"],
    horizontal=True
)

# ======================================================
# ================== FILE MODE =========================
# ======================================================
if mode == "Upload gait file":
    st.markdown("---")
    uploaded_file = st.file_uploader("Upload gait .txt file", type=["txt"])

    if uploaded_file is not None:
        with st.spinner("Processing"):
            df, _ = calculate_COP(uploaded_file)
            results = run_pd_inference(df)

            # Show COP visualization
            st.markdown("---")
            st.markdown('<p class="section-header">COP Analysis</p>', unsafe_allow_html=True)

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("**COP Trajectory**")
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=df[23].values,
                    y=df[24].values,
                    mode='lines',
                    line=dict(color='#FF4B4B', width=2),
                    name='COP Path'
                ))
                fig.update_layout(
                    xaxis_title="COP X",
                    yaxis_title="COP Y",
                    height=400,
                    showlegend=False,
                    template="plotly_white",
                    yaxis=dict(scaleanchor="x", scaleratio=1)
                )
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                st.markdown("**COP Velocity **")
                vel_df = pd.DataFrame({
                    'Sample': range(len(df[25])),
                    'Velocity': df[25].values
                })
                st.line_chart(vel_df.set_index('Sample'))

# ======================================================
# ================== LIVE MODE =========================
# ======================================================
if mode == "Live sensor collection":
    st.markdown("---")


    duration = st.slider("⏱ Collection duration (seconds)", 5, 180, 30)

    if st.button("Start Live Collection", type="primary"):
        # Create placeholders for live updates
        st.markdown("---")
        st.markdown('<p class="section-header">Live Data Collection</p>', unsafe_allow_html=True)

        live_container = st.container()
        live_progress = live_container.progress(0)
        live_time = live_container.empty()

        st.markdown("")  # Spacer

        # Row 1: Force sum chart and COP trajectory
        chart_col1, chart_col2 = live_container.columns([1, 1])
        with chart_col1:
            st.markdown("**Force Sum **")
            live_chart = st.line_chart(pd.DataFrame(columns=["Sum Left", "Sum Right"]))

        with chart_col2:
            st.markdown("**COP Trajectory **")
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
        with st.spinner("Collecting"):
            raw_df, cop_x, cop_y, velocities = collect_live_gait_data(duration)

        # Clear progress bar
        live_progress.empty()

        st.success("**Collection complete!**")

        # Show complete analysis
        st.markdown("---")
        st.markdown('<p class="section-header">Complete COP </p>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Full COP Trajectory**")
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=cop_x,
                y=cop_y,
                mode='lines',
                line=dict(color='#FF4B4B', width=2),
                name='COP Path'
            ))
            fig.update_layout(
                xaxis_title="COP X",
                yaxis_title="COP Y",
                height=400,
                showlegend=False,
                template="plotly_white",
                yaxis=dict(scaleanchor="x", scaleratio=1)
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("**COP Velocity**")
            vel_df = pd.DataFrame({
                'Sample': range(len(velocities)),
                'Velocity': velocities
            })
            st.line_chart(vel_df.set_index('Sample'))

        # Continue with inference
        with st.spinner("Running ML"):
            df, _ = calculate_COP(raw_df)
            results = run_pd_inference(df)

# ======================================================
# ================== PATIENT FORM ======================
# ======================================================

patient_info = None

if "results" in locals():

    st.markdown("---")
    st.markdown('<p class="section-header">Patient Information</p>', unsafe_allow_html=True)

    with st.form("patient_form"):

        days = st.number_input("Days since last gait test (0 if first)", min_value=0, step=1)

        st.write("Fill out patient details")

        name = st.text_input("Patient Name", placeholder="Doe, John")
        age = st.number_input("Age", min_value=0, max_value=120, step=1)

        gender = st.selectbox(
            "Gender",
            options=("Male", "Female", "Other")
        )

        ethnicity = st.selectbox(
            "Ethnicity",
            options=("African American", "Asian", "Caucasian",
                     "Native American", "Hispanic", "White", "Other")
        )

        weight = st.number_input("Weight (kg)", min_value=0.0, step=0.1)

        submitted = st.form_submit_button("Submit")

    if submitted:

        if name.strip() == "":
            st.error("Patient name is required.")
        else:
            patient_info = {
                "days_since_last_test": days,
                "patient_name": name,
                "age": age,
                "gender": gender,
                "ethnicity": ethnicity,
                "weight_kg": weight
            }

            st.success("Patient information recorded.")




# ======================================================
# ================== OUTPUT ============================
# ======================================================
if "results" in locals() and patient_info is not None:

    st.markdown("---")
    st.markdown('<p class="section-header">Prediction Results</p>', unsafe_allow_html=True)

    # Main predictions in columns
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            label="PD Probability",
            value=f"{results['pd_prob']:.1%}",
            delta=None
        )

    with col2:
        if results["binary_label"] == "Control":
            st.markdown(
                "<div style='background: linear-gradient(135deg, #2ecc71, #27ae60); padding: 1.5rem; border-radius: 12px; text-align: center;'><h2 style='color: white; margin: 0;'>✓ Control</h2></div>",
                unsafe_allow_html=True)
        else:
            st.markdown(
                f"<div style='background: linear-gradient(135deg, #e74c3c, #c0392b); padding: 1.5rem; border-radius: 12px; text-align: center;'><h2 style='color: white; margin: 0;'>⚠ PD Detected</h2><p style='color: white; margin: 0.5rem 0 0 0; font-size: 1.1rem;'>Severity: {results['severity']}</p></div>",
                unsafe_allow_html=True
            )

    with col3:
        if results["xgb_label"] == "Control":
            bg_color = "linear-gradient(135deg, #2ecc71, #27ae60)"
        else:
            bg_color = "linear-gradient(135deg, #e74c3c, #c0392b)"

        st.markdown(
            f"<div style='background: {bg_color}; padding: 1.5rem; border-radius: 12px; text-align: center;'>"
            f"<h2 style='color: white; margin: 0;'>XGBoost</h2>"
            f"<p style='color: white; margin: 0.5rem 0 0 0; font-size: 1.1rem;'>{results['xgb_label']}</p>"
            f"<p style='color: white; margin: 0.3rem 0 0 0;'>Confidence: {results['xgb_conf']:.1%}</p>"
            f"</div>",
            unsafe_allow_html=True
        )

    # Feature details in expander
    st.markdown("")
    with st.expander("View Features"):
        feature_dict = {k: v for k, v in results.items()
                        if k not in ["pd_prob", "binary_label", "severity", "xgb_label", "xgb_conf"]}
        st.dataframe(pd.DataFrame(feature_dict.items(), columns=["Feature", "Value"]),
                     use_container_width=True)

    #st.write(results)

    st.markdown("---")
    st.markdown(
        "<p style='text-align:center; color:#e0e0e0; font-size: 0.95rem;'>GaitSense © 2026 - AI-Powered Gait Analysis System</p>",
        unsafe_allow_html=True
    )

    dbname = get_database()
    collection_name = dbname["data"]


    def convert_numpy(obj):
        if isinstance(obj, dict):
            return {k: convert_numpy(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy(v) for v in obj]
        elif isinstance(obj, np.generic):
            return obj.item()
        else:
            return obj


    # Merge patient info + ML results
    full_record = {
        **results,
        **patient_info,
        "timestamp": time.time(),
        "test_type": mode
    }

    clean_record = convert_numpy(full_record)

    collection_name.insert_one(clean_record)
