import streamlit as st
import pandas as pd
import numpy as np
import joblib
import time
import serial
import plotly.graph_objects as go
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
    .main { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 2rem; }
    .main-title { font-size: 3.5rem; font-weight: 800; text-align: center; color: white; text-shadow: 2px 2px 4px rgba(0,0,0,0.3); margin-bottom: 0.5rem; }
    .subtitle { text-align: center; color: #e0e0e0; font-size: 1.3rem; margin-bottom: 2rem; }
    .section-header { font-size: 1.8rem; font-weight: 700; color: #667eea; margin-bottom: 1.5rem; border-bottom: 3px solid #667eea; padding-bottom: 0.5rem; }
    div[data-testid="stMetricValue"] { font-size: 2.5rem; font-weight: 700; color: #667eea; }
    .stButton>button { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; font-weight: 700; border-radius: 12px; padding: 0.75rem 2.5rem; border: none; box-shadow: 0 4px 8px rgba(0,0,0,0.25); transition: all 0.3s ease; font-size: 1.1rem; }
    .stButton>button:hover { transform: translateY(-3px); box-shadow: 0 6px 12px rgba(0,0,0,0.35); }
    div[role="radiogroup"] { background: white; padding: 1.2rem; border-radius: 12px; box-shadow: 0 3px 6px rgba(0,0,0,0.15); }
    div[role="radiogroup"] label { color: #333 !important; font-weight: 600 !important; font-size: 1.1rem !important; }
    .stRadio > label { color: white !important; font-weight: 700 !important; font-size: 1.2rem !important; }
    .stFileUploader { background: white; padding: 1.5rem; border-radius: 12px; box-shadow: 0 3px 6px rgba(0,0,0,0.15); }
    div[data-testid="stDataFrame"] { border-radius: 8px; overflow: hidden; }
    .stAlert { border-radius: 10px; border: none; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
    #MainMenu {visibility: hidden;} footer {visibility: hidden;} header {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

# ======================================================
# ================== HEADER ===========================
# ======================================================
st.markdown('<h1 class="main-title">GaitSense</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">AI-Powered Gait Analysis</p>', unsafe_allow_html=True)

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

l = [(-500, -800), (-700, -400), (-300, -400), (-700, 0), (-300, 0), (-700, 400), (-300, 400), (-500, 800)]
r = [(500, -800), (700, -400), (300, -400), (700, 0), (300, 0), (700, 400), (300, 400), (500, 800)]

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
                        cop_x_val = sum(fl[i]*l[i][0] for i in range(8)) + sum(fr[i]*r[i][0] for i in range(8))
                        cop_y_val = sum(fl[i]*l[i][1] for i in range(8)) + sum(fr[i]*r[i][1] for i in range(8))
                        cop_x_val /= total_force
                        cop_y_val /= total_force
                        cop_x.append(cop_x_val)
                        cop_y.append(cop_y_val)
                        if len(cop_x) > 1:
                            dx, dy = cop_x[-1]-cop_x[-2], cop_y[-1]-cop_y[-2]
                            v = np.sqrt(dx**2 + dy**2) / 0.01
                            velocities.append(v)
                        else: velocities.append(0)
                    data.append([t]+fl+fr+[sum_left, sum_right])
        except: continue
    ser_left.close(); ser_right.close()
    return pd.DataFrame(data), cop_x, cop_y, velocities

# ======================================================
# ================== ML PIPELINE =======================
# ======================================================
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

    binary_features = ['std_x','std_y','path_length','mean_velocity','std_velocity','jerk_std']
    severity_features = ['mean_y','range_y','rms_x','max_velocity','jerk_std']
    features_xgb = ['std_x','std_y','path_length','mean_velocity','std_velocity','jerk_std','mean_y','range_y','rms_x','max_velocity']

    Xb = scaler_bin.transform(feats_df[binary_features])
    pd_prob = binary_clf.predict_proba(Xb)[0,1]
    severity = None
    if pd_prob >= 0.5:
        Xs = scaler_sev.transform(feats_df[severity_features])
        sev_idx = severity_clf.predict(Xs)[0]
        severity = class_names_sev[sev_idx]
    Xx = scaler_xgb.transform(feats_df[features_xgb])
    probs = clf_xgb.predict_proba(Xx)[0]
    pred_idx = probs.argmax()
    return {"pd_prob": pd_prob, "binary_label": "Control" if pd_prob<0.5 else "PD",
            "severity": severity, "xgb_label": class_names_xgb[pred_idx], "xgb_conf": probs[pred_idx], **feats}

# ======================================================
# ================== HELPER FUNCTION ==================
# ======================================================
def save_patient_session(patient_info, results, mode):
    dbname = get_database()
    collection_name = dbname["patients"]
    patient_doc = collection_name.find_one({"patient_name": patient_info["patient_name"]})
    session_record = {"timestamp":datetime.datetime.now(),"test_type":mode, **results, **patient_info}

    def convert_numpy(obj):
        if isinstance(obj, dict): return {k: convert_numpy(v) for k,v in obj.items()}
        elif isinstance(obj, list): return [convert_numpy(v) for v in obj]
        elif isinstance(obj, np.generic): return obj.item()
        else: return obj
    session_record = convert_numpy(session_record)

    if patient_doc is None:
        new_patient = {**patient_info, "sessions":[session_record]}
        collection_name.insert_one(new_patient)
        st.success("New patient added and session recorded.")
    else:
        collection_name.update_one({"_id":patient_doc["_id"]}, {"$push":{"sessions":session_record}})
        st.success("Session recorded for existing patient.")

# ======================================================
# ================== TABS =============================
# ======================================================
tab1, tab2 = st.tabs(["Gait Analysis", "Patient Tracking"])

# ---------------- TAB 1: GAIT ANALYSIS ----------------
with tab1:
    mode = st.radio("**Choose Input Method:**", ["Upload gait file", "Live sensor collection"], horizontal=True)

    if mode == "Upload gait file":
        uploaded_file = st.file_uploader("Upload gait .txt file", type=["txt"])
        if uploaded_file:
            with st.spinner("Processing"):
                df, _ = calculate_COP(uploaded_file)
                results = run_pd_inference(df)

                # COP & Velocity plots
                col1, col2 = st.columns(2)
                with col1:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=df[23].values, y=df[24].values,
                                             mode='lines', line=dict(color='#FF4B4B', width=2)))
                    fig.update_layout(
                        xaxis_title="COP X", yaxis_title="COP Y",
                        height=400, showlegend=False,
                        template="plotly_white",
                        yaxis=dict(scaleanchor="x", scaleratio=1)
                    )
                    st.plotly_chart(fig, use_container_width=True)
                with col2:
                    vel_df = pd.DataFrame({'Sample': range(len(df[25])), 'Velocity': df[25].values})
                    st.line_chart(vel_df.set_index('Sample'))

                # ML Results
                st.markdown("---")
                st.markdown('<p class="section-header">ML Inference Results</p>', unsafe_allow_html=True)
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("PD Probability", f"{results['pd_prob'] * 100:.1f} %")
                col2.metric("Binary Label", results['binary_label'])
                col3.metric("Severity", results['severity'] if results['severity'] else "N/A")
                col4.metric("XGBoost Label", f"{results['xgb_label']} ({results['xgb_conf'] * 100:.1f}%)")

            # Patient Info Form
            st.markdown("---")
            st.markdown('<p class="section-header">Patient Information</p>', unsafe_allow_html=True)
            with st.form("patient_form_file"):
                name = st.text_input("Patient Name (Tab1)", placeholder="Doe, John")
                age = st.number_input("Age", min_value=0, max_value=120, step=1)
                gender = st.selectbox("Gender", ["Male","Female","Other"])
                ethnicity = st.selectbox("Ethnicity", ["African American","Asian","Caucasian","Native American","Hispanic","White","Other"])
                weight = st.number_input("Weight (kg)", min_value=0.0, step=0.1)
                medication_state = st.selectbox("Medication State", ["ON","OFF"], index=0)
                submitted = st.form_submit_button("Submit")
            if submitted and name.strip():
                patient_info = {"patient_name": name.strip(),"age":age,"gender":gender,
                                "ethnicity":ethnicity,"weight_kg":weight,"medication_state":medication_state}
                save_patient_session(patient_info, results, mode)

    if mode == "Live sensor collection":
        duration = st.slider("⏱ Collection duration (seconds)", 5, 180, 30)
        if st.button("Start Live Collection", type="primary"):
            raw_df, cop_x, cop_y, velocities = collect_live_gait_data(duration)
            df, _ = calculate_COP(raw_df)
            results = run_pd_inference(df)
            st.success("**Collection complete!**")

            col1, col2 = st.columns(2)
            with col1:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=cop_x, y=cop_y, mode='lines', line=dict(color='#FF4B4B', width=2)))
                fig.update_layout(
                    xaxis_title="COP X", yaxis_title="COP Y",
                    height=400, showlegend=False,
                    template="plotly_white",
                    yaxis=dict(scaleanchor="x", scaleratio=1)
                )
                st.plotly_chart(fig, use_container_width=True)
            with col2:
                vel_df = pd.DataFrame({'Sample': range(len(velocities)), 'Velocity': velocities})
                st.line_chart(vel_df.set_index('Sample'))

            # ML Results
            st.markdown("---")
            st.markdown('<p class="section-header">ML Inference Results</p>', unsafe_allow_html=True)
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("PD Probability", f"{results['pd_prob'] * 100:.1f} %")
            col2.metric("Binary Label", results['binary_label'])
            col3.metric("Severity", results['severity'] if results['severity'] else "N/A")
            col4.metric("XGBoost Label", f"{results['xgb_label']} ({results['xgb_conf'] * 100:.1f}%)")

            # Patient Info Form
            st.markdown("---")
            st.markdown('<p class="section-header">Patient Information</p>', unsafe_allow_html=True)
            with st.form("patient_form_live"):
                name = st.text_input("Patient Name (Tab1)", placeholder="Doe, John")
                age = st.number_input("Age", min_value=0, max_value=120, step=1)
                gender = st.selectbox("Gender", ["Male","Female","Other"])
                ethnicity = st.selectbox("Ethnicity", ["African American","Asian","Caucasian","Native American","Hispanic","White","Other"])
                weight = st.number_input("Weight (kg)", min_value=0.0, step=0.1)
                medication_state = st.selectbox("Medication State", ["ON","OFF"], index=0)
                submitted = st.form_submit_button("Submit")
            if submitted and name.strip():
                patient_info = {"patient_name": name.strip(),"age":age,"gender":gender,
                                "ethnicity":ethnicity,"weight_kg":weight,"medication_state":medication_state}
                save_patient_session(patient_info, results, mode)

# ---------------- TAB 2: PATIENT TRACKING ----------------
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

                # ---- Build longitudinal DataFrame ----
                df_long = pd.DataFrame(all_sessions)
                df_long["Timestamp"] = pd.to_datetime(df_long["timestamp"])
                df_long = df_long.set_index("Timestamp").sort_index()

                med_states = df_long["medication_state"].tolist()
                timestamps = df_long.index.tolist()

                # ---- Helper: add medication shading to any figure ----
                def add_med_shading(fig, timestamps, med_states):
                    for i in range(1, len(med_states)):
                        if med_states[i] != med_states[i - 1]:
                            fig.add_vrect(
                                x0=timestamps[i - 1], x1=timestamps[i],
                                fillcolor="green" if med_states[i] == "ON" else "red",
                                opacity=0.15, layer="below", line_width=0
                            )
                    return fig

                # ---- Helper: single-feature line chart ----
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


                # ===================================================
                # SECTION 1: PD Classification
                # ===================================================
                st.markdown('<p class="section-header">PD Classification</p>', unsafe_allow_html=True)

                fig = make_feature_chart("pd_prob", "PD Probability", "#FF4B4B", ".0%")
                if fig:
                    fig.add_hline(y=0.5, line_dash="dash", line_color="gray",
                                  annotation_text="Decision threshold", annotation_position="top left")
                    st.plotly_chart(fig, use_container_width=True)

                # XGBoost label timeline (categorical)
                if "xgb_label" in df_long.columns:
                    label_map = {lbl: i for i, lbl in enumerate(df_long["xgb_label"].unique())}
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=timestamps,
                        y=df_long["xgb_label"].map(label_map),
                        mode='lines+markers',
                        text=df_long["xgb_label"],
                        hovertemplate="%{text}<extra></extra>",
                        line=dict(color="#667eea", width=2),
                        marker=dict(size=8)
                    ))
                    add_med_shading(fig, timestamps, med_states)
                    fig.update_layout(
                        yaxis=dict(
                            tickvals=list(label_map.values()),
                            ticktext=list(label_map.keys()),
                            title="XGBoost Label"
                        ),
                        xaxis_title="Session",
                        template="plotly_white",
                        height=280,
                        margin=dict(t=30, b=30, l=80, r=20),
                        showlegend=False
                    )
                    st.plotly_chart(fig, use_container_width=True)

                # ===================================================
                # SECTION 2: COP Spatial Features
                # ===================================================
                st.markdown('<p class="section-header">Centre of Pressure — Spatial</p>', unsafe_allow_html=True)

                col1, col2, col3 = st.columns(3)
                spatial_features = [
                    ("std_x",   "COP Std X (mm)",    "#1f77b4"),
                    ("std_y",   "COP Std Y (mm)",    "#ff7f0e"),
                    ("rms_x",   "COP RMS X (mm)",    "#2ca02c"),
                    ("mean_y",  "COP Mean Y (mm)",   "#d62728"),
                    ("range_y", "COP Range Y (mm)",  "#9467bd"),
                    ("path_length", "Path Length (mm)", "#8c564b"),
                ]
                cols = [col1, col2, col3]
                for idx, (feat, label, color) in enumerate(spatial_features):
                    with cols[idx % 3]:
                        fig = make_feature_chart(feat, label, color)
                        if fig:
                            st.plotly_chart(fig, use_container_width=True)

                st.markdown("---")

                # ===================================================
                # SECTION 3: Gait Dynamics
                # ===================================================
                st.markdown('<p class="section-header">Gait Dynamics</p>', unsafe_allow_html=True)

                col1, col2, col3 = st.columns(3)
                dynamics_features = [
                    ("mean_velocity", "Mean COP Velocity (mm/s)", "#17becf"),
                    ("max_velocity",  "Max COP Velocity (mm/s)",  "#bcbd22"),
                    ("std_velocity",  "Velocity Std Dev (mm/s)",  "#e377c2"),
                ]
                for idx, (feat, label, color) in enumerate(dynamics_features):
                    with [col1, col2, col3][idx]:
                        fig = make_feature_chart(feat, label, color)
                        if fig:
                            st.plotly_chart(fig, use_container_width=True)

                st.markdown("---")

                # ===================================================
                # SECTION 4: Movement Complexity
                # ===================================================
                st.markdown('<p class="section-header">Movement Complexity</p>', unsafe_allow_html=True)

                col1, col2 = st.columns(2)
                with col1:
                    fig = make_feature_chart("jerk_std", "Jerk Std Dev", "#FF4B4B")
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)
                with col2:
                    # Weight over time if tracked
                    fig = make_feature_chart("weight_kg", "Body Weight (kg)", "#667eea")
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)

                # ===================================================
                # LEGEND NOTE
                # ===================================================
                st.info("🟢 Green shading = transition TO medication ON  |  🔴 Red shading = transition TO medication OFF")

                # ===================================================
                # SECTION 5: Raw sessions table
                # ===================================================
                with st.expander("View All Sessions (raw data)"):
                    display_cols = [c for c in df_long.reset_index().columns
                                    if c not in ("_id", "sessions")]
                    st.dataframe(df_long.reset_index()[display_cols], use_container_width=True)

            else:
                st.info("No sessions recorded for this patient yet.")