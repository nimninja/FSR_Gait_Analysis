import pandas as pd
import numpy as np
from scipy.signal import find_peaks
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.utils import resample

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
# Extract multiple stride waveforms
# ---------------------------------------------------------
def extract_multi_stride(file_path, stride_length=50, max_strides=5):
    try:
        df = pd.read_csv(file_path, sep=r"\s+", header=None)
    except:
        return None

    sensors = df.iloc[:, 1:9].values      # 8 sensors
    heel = sensors[:, 0]                 # heel sensor

    peaks, _ = find_peaks(heel, height=100, distance=50)
    if len(peaks) < 2:
        return None

    stride_list = []

    for i in range(len(peaks) - 1):
        if len(stride_list) >= max_strides:
            break

        start, end = peaks[i], peaks[i+1]
        seq = sensors[start:end]

        if len(seq) < stride_length:
            seq = np.pad(seq, ((0, stride_length - len(seq)), (0, 0)), 'constant')
        elif len(seq) > stride_length:
            seq = seq[:stride_length]

        seq = normalize_stride(seq)
        stride_list.append(seq)

    while len(stride_list) < max_strides:
        stride_list.append(np.zeros((stride_length, 8)))

    return np.array(stride_list)

# ---------------------------------------------------------
# Load dataset
# ---------------------------------------------------------
base_dir = r"C:\Users\nimay\FSR_Gait_Analysis\sortedgaitdata"
X_list, y_list = [], []

folder_names = sorted([f for f in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, f))])
label_map = {name: idx for idx, name in enumerate(folder_names)}
print("Label mapping:", label_map)

for folder_name in folder_names:
    folder_path = os.path.join(base_dir, folder_name)
    label = label_map[folder_name]

    for fname in os.listdir(folder_path):
        if fname.endswith(".txt"):
            fpath = os.path.join(folder_path, fname)
            seq = extract_multi_stride(fpath)
            if seq is not None:
                X_list.append(seq)
                y_list.append(label)

X = np.array(X_list)   # (N, 5, 50, 8)
y = np.array(y_list)

print(f"Dataset shape: {X.shape}, Labels shape: {y.shape}, Unique labels: {np.unique(y)}")

# ---------------------------------------------------------
# Train-test split
# ---------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ---------------------------------------------------------
# Oversample minority classes in training set
# ---------------------------------------------------------
unique_classes = np.unique(y_train)
X_train_balanced = []
y_train_balanced = []

max_count = max([np.sum(y_train == c) for c in unique_classes])

for c in unique_classes:
    X_c = X_train[y_train == c]
    y_c = y_train[y_train == c]
    X_c_res, y_c_res = resample(X_c, y_c, replace=True, n_samples=max_count, random_state=42)
    X_train_balanced.append(X_c_res)
    y_train_balanced.append(y_c_res)

X_train_balanced = np.concatenate(X_train_balanced)
y_train_balanced = np.concatenate(y_train_balanced)

# Shuffle after oversampling
idx = np.arange(len(X_train_balanced))
np.random.shuffle(idx)
X_train_balanced = X_train_balanced[idx]
y_train_balanced = y_train_balanced[idx]

print("Balanced training set:", X_train_balanced.shape, y_train_balanced.shape)

# ---------------------------------------------------------
# CNN + BiLSTM Hybrid Model (3-class softmax)
# ---------------------------------------------------------
inp = Input(shape=(5, 50, 8))

cnn = TimeDistributed(Conv1D(32, 5, activation='relu'))(inp)
cnn = TimeDistributed(MaxPooling1D(2))(cnn)
cnn = TimeDistributed(Conv1D(64, 5, activation='relu'))(cnn)
cnn = TimeDistributed(MaxPooling1D(2))(cnn)
cnn = TimeDistributed(Flatten())(cnn)
cnn = TimeDistributed(Dense(128, activation='relu'))(cnn)

lstm = Bidirectional(LSTM(64, return_sequences=False))(cnn)
drop = Dropout(0.4)(lstm)
out = Dense(3, activation='softmax')(drop)

model = Model(inp, out)
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.summary()

# ---------------------------------------------------------
# Train
# ---------------------------------------------------------
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

model.fit(
    X_train_balanced, y_train_balanced,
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
y_pred = np.argmax(y_pred_prob, axis=1)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

