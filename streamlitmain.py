import streamlit as st
import pandas as pd
import joblib
from copscratch import calculate_COP, COP_features_foot

# ================= APP TITLE =================
st.set_page_config(page_title="GaitSense", layout="centered")
st.title("GaitSense", text_alignment="center")
st.markdown("Upload a gait `.txt` file to get PD prediction and severity/class")

# ================= FILE UPLOADER =================
uploaded_file = st.file_uploader("Upload a gait .txt file", type=["txt"])

if uploaded_file is not None:
    # ================= LOAD FILE & EXTRACT FEATURES =================
    df, _ = calculate_COP(uploaded_file)
    feats = COP_features_foot(df[23], df[24])
    feats_df = pd.DataFrame([feats])

    # ================= LOAD MODELS =================
    # Binary + Severity
    binary_clf = joblib.load("binary_pd_model.pkl")
    severity_clf = joblib.load("severity_pd_model.pkl")
    scaler_bin = joblib.load("scaler_binary.pkl")
    scaler_sev = joblib.load("scaler_severity.pkl")
    class_names_sev = joblib.load("class_names.pkl")  # Severity classes

    binary_features = ['std_x', 'std_y', 'path_length', 'mean_velocity', 'std_velocity', 'jerk_std']
    severity_features = ['mean_y', 'range_y', 'rms_x', 'max_velocity', 'jerk_std']

    # ================= BINARY PREDICTION =================
    Xb = scaler_bin.transform(feats_df[binary_features])
    pd_prob = binary_clf.predict_proba(Xb)[0, 1]

    st.markdown(f"<h2 style='color:lightblue;'>PD Probability: {pd_prob:.3f}</h2>", unsafe_allow_html=True)

    if pd_prob < 0.5:
        st.markdown(f"<h2 style='color:green;'>Prediction: Control</h2>", unsafe_allow_html=True)
    else:
        # Severity only if PD predicted
        Xs = scaler_sev.transform(feats_df[severity_features])
        sev_pred = severity_clf.predict(Xs)[0]
        st.markdown(
            f"<h2 style='color:red;'>Prediction: PD → Severity: {class_names_sev[sev_pred]}</h2>",
            unsafe_allow_html=True
        )
    # ================= MULTICLASS XGBOOST PREDICTION =================
    clf_xgb = joblib.load("pd_multiclass_xgb.pkl")
    scaler_xgb = joblib.load("scaler.pkl")
    class_names_xgb = joblib.load("class_namesxgb.pkl")

    features_xgb = [
        'std_x', 'std_y', 'path_length', 'mean_velocity', 'std_velocity',
        'jerk_std', 'mean_y', 'range_y', 'rms_x', 'max_velocity'
    ]

    X_xgb = pd.DataFrame([feats])[features_xgb].values
    X_xgb_scaled = scaler_xgb.transform(X_xgb)

    # ---- Probabilities ----
    probs = clf_xgb.predict_proba(X_xgb_scaled)[0]  # Probabilities for all classes
    pred_xgb = probs.argmax()  # Predicted class
    pred_label = class_names_xgb[pred_xgb]
    pred_conf = probs[pred_xgb]  # Confidence of predicted class

    # Determine color based on prediction
    color = "green" if pred_label == "Control" else "red"

    st.markdown(
        f"<h2 style='color:{color};'>Multiclass Prediction (XGBoost): {pred_label} "
        f"(Confidence: {pred_conf:.2f})</h2>",
        unsafe_allow_html=True
    )

    st.write("Raw features:", feats_df[features_xgb])
    st.write("Scaled features:", X_xgb_scaled)

