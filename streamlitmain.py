import streamlit as st
import pandas as pd
import joblib
import time
import serial
import serial
st.write("serial module path:", serial.__file__)

from copscratch import calculate_COP, COP_features_foot

# ======================================================
# ================== STREAMLIT SETUP ===================
# ======================================================
st.set_page_config(page_title="GaitSense", layout="centered")
st.title("GaitSense")
st.markdown("Gait-based Parkinson’s Disease prediction")

# ======================================================
# ================== CONSTANTS =========================
# ======================================================
V_IN = 3.3
R_FIXED = 10000.0
BAUD_RATE = 9600
SERIAL_PORT_LEFT = "COM12"
SERIAL_PORT_RIGHT = "COM14"
NUM_SENSORS = 8

SORT_ORDER_LEFT  = [4, 7, 5, 6, 2, 1, 3, 0]
SORT_ORDER_RIGHT = [4, 5, 7, 2, 6, 3, 1, 0]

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
    start = time.perf_counter()

    while time.perf_counter() - start < duration:
        try:
            line_left = ser_left.readline().decode().strip()
            line_right = ser_right.readline().decode().strip()

            vl = line_left.split(",")
            vr = line_right.split(",")

            if len(vl) == NUM_SENSORS and len(vr) == NUM_SENSORS:
                fl = [
                    resistance_to_force(analog_to_resistance(int(v)))
                    for v in vl if v.isdigit()
                ]
                fr = [
                    resistance_to_force(analog_to_resistance(int(v)))
                    for v in vr if v.isdigit()
                ]

                if len(fl) == NUM_SENSORS and len(fr) == NUM_SENSORS:
                    fl = [fl[i] for i in SORT_ORDER_LEFT]
                    fr = [fr[i] for i in SORT_ORDER_RIGHT]
                    data.append(fl + fr)

        except Exception:
            continue

    ser_left.close()
    ser_right.close()

    return pd.DataFrame(data)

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
        "features": feats_df
    }

# ======================================================
# ================== UI MODE ===========================
# ======================================================
mode = st.radio(
    "Choose input method:",
    ["Upload gait file", "Live sensor collection"]
)

# ======================================================
# ================== FILE MODE =========================
# ======================================================
if mode == "Upload gait file":
    uploaded_file = st.file_uploader("Upload gait .txt file", type=["txt"])

    if uploaded_file is not None:
        df, _ = calculate_COP(uploaded_file)
        results = run_pd_inference(df)

# ======================================================
# ================== LIVE MODE =========================
# ======================================================
if mode == "Live sensor collection":
    st.warning("Ensure sensors are connected before starting.")
    duration = st.slider("Collection duration (seconds)", 5, 60, 20)

    if st.button("Start live collection"):
        with st.spinner("Collecting gait data..."):
            raw_df = collect_live_gait_data(duration)
            df, _ = calculate_COP(raw_df)
            results = run_pd_inference(df)

# ======================================================
# ================== OUTPUT ============================
# ======================================================
if "results" in locals():
    st.markdown(
        f"<h2 style='color:lightblue;'>PD Probability: {results['pd_prob']:.3f}</h2>",
        unsafe_allow_html=True
    )

    if results["binary_label"] == "Control":
        st.markdown("<h2 style='color:green;'>Prediction: Control</h2>", unsafe_allow_html=True)
    else:
        st.markdown(
            f"<h2 style='color:red;'>Prediction: PD → Severity: {results['severity']}</h2>",
            unsafe_allow_html=True
        )

    color = "green" if results["xgb_label"] == "Control" else "red"
    st.markdown(
        f"<h2 style='color:{color};'>Multiclass (XGBoost): "
        f"{results['xgb_label']} (Confidence: {results['xgb_conf']:.2f})</h2>",
        unsafe_allow_html=True
    )

    st.subheader("Extracted Features")
    st.dataframe(results["features"])
