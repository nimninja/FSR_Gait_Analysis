import numpy as np
import pandas as pd
import joblib

from copscratch import calculate_COP, COP_features_foot

# ============ LOAD SAVED OBJECTS ============
clf = joblib.load("pd_multiclass_xgb.pkl")
scaler = joblib.load("scaler.pkl")
class_names = joblib.load("class_names.pkl")

# ============ FEATURES (MUST MATCH TRAINING) ============
features = [
    'std_x', 'std_y',
    'path_length', 'mean_velocity',
    'std_velocity', 'jerk_std',
    'mean_y', 'range_y', 'rms_x', 'max_velocity'
]

# ============ SINGLE FILE ============
file_path = r"C:\Users\nimay\Downloads\walk1ankitcontrol.txt"

df, _ = calculate_COP(file_path)
feats = COP_features_foot(df[23], df[24])

X = pd.DataFrame([feats])[features].values
X_scaled = scaler.transform(X)

# ============ PREDICTION ============
pred = clf.predict(X_scaled)[0]
pred_label = class_names[pred]

print("Predicted class:", pred_label)
