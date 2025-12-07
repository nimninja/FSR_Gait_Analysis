import pandas as pd
import numpy as np
from scipy.signal import find_peaks
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Conv1D, Dense, Flatten, Dropout, MaxPooling1D,
    LSTM, Bidirectional, TimeDistributed
)
from tensorflow.keras.callbacks import EarlyStopping


# ---------------------------------------------------------
# Per-stride waveform normalization
# ---------------------------------------------------------
def normalize_stride(stride):
    eps = 1e-6
    mean = np.mean(stride, axis=0)
    std = np.std(stride, axis=0) + eps
    return (stride - mean) / std


# ---------------------------------------------------------
# Extract multiple stride waveforms (shape-based)
# ---------------------------------------------------------
def extract_multi_stride(file_path, stride_length=50, max_strides=5):
    try:
        df = pd.read_csv(file_path, sep=r"\s+", header=None)
    except:
        return None

    sensors = df.iloc[:, 1:9].values      # 8 sensors
    heel = sensors[:, 0]                 # heel sensor

    # detect heel strikes
    peaks, _ = find_peaks(heel, height=100, distance=50)
    if len(peaks) < 2:
        return None

    stride_list = []

    for i in range(len(peaks) - 1):
        if len(stride_list) >= max_strides:
            break

        start, end = peaks[i], peaks[i+1]
        seq = sensors[start:end]

        # pad or crop to fixed stride length
        if len(seq) < stride_length:
            seq = np.pad(seq, ((0, stride_length - len(seq)), (0, 0)), 'constant')
        elif len(seq) > stride_length:
            seq = seq[:stride_length]

        # normalize waveform shape
        seq = normalize_stride(seq)
        stride_list.append(seq)

    # pad missing strides
    while len(stride_list) < max_strides:
        stride_list.append(np.zeros((stride_length, 8)))

    return np.array(stride_list)   # shape (max_strides, stride_length, 8)


# ---------------------------------------------------------
# Dataset Builder (NO hardcoded paths, NO ellipsis)
# ---------------------------------------------------------
base_dir = "sortedgaitdata"

X_list, y_list = [], []

for group_name in os.listdir(base_dir):
    group_path = os.path.join(base_dir, group_name)
    if not os.path.isdir(group_path):
        continue

    label = 1 if group_name == "PD" else 0

    # PD has HY subfolders
    if group_name == "PD":
        for hy in os.listdir(group_path):
            hy_path = os.path.join(group_path, hy)
            if not os.path.isdir(hy_path):
                continue

            for fname in os.listdir(hy_path):
                if fname.endswith(".txt"):
                    fpath = os.path.join(hy_path, fname)
                    seq = extract_multi_stride(fpath)
                    if seq is not None:
                        X_list.append(seq)
                        y_list.append(label)

    # Control has flat .txt files
    else:
        for fname in os.listdir(group_path):
            if fname.endswith(".txt"):
                fpath = os.path.join(group_path, fname)
                seq = extract_multi_stride(fpath)
                if seq is not None:
                    X_list.append(seq)
                    y_list.append(label)


X = np.array(X_list)     # shape: (N, 5, 50, 8)
y = np.array(y_list)

print("Dataset shape:", X.shape)
print("Labels:", y.shape)


# ---------------------------------------------------------
# Split
# ---------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)


# ---------------------------------------------------------
# CNN + BiLSTM Hybrid
# ---------------------------------------------------------
inp = Input(shape=(5, 50, 8))   # (strides, length, channels)

cnn = TimeDistributed(Conv1D(32, 5, activation='relu'))(inp)
cnn = TimeDistributed(MaxPooling1D(2))(cnn)
cnn = TimeDistributed(Conv1D(64, 5, activation='relu'))(cnn)
cnn = TimeDistributed(MaxPooling1D(2))(cnn)
cnn = TimeDistributed(Flatten())(cnn)
cnn = TimeDistributed(Dense(128, activation='relu'))(cnn)

lstm = Bidirectional(LSTM(64, return_sequences=False))(cnn)
drop = Dropout(0.4)(lstm)
out = Dense(1, activation='sigmoid')(drop)

model = Model(inp, out)
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

model.summary()


# ---------------------------------------------------------
# Train
# ---------------------------------------------------------
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=200,
    batch_size=8,
    callbacks=[early_stop],
    verbose=1
)


# ---------------------------------------------------------
# Evaluate
# ---------------------------------------------------------
y_pred_prob = model.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype(int).flatten()

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))
