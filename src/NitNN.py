import os
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, LSTM, Dense, Dropout, BatchNormalization, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

# === CONFIG ===
folders = {
    "Control": r"C:\Users\nimay\FSR_Gait_Analysis\sortedgaitdata\Control",
    "PD_HY_2.0": r"C:\Users\nimay\FSR_Gait_Analysis\sortedgaitdata\PD\HY_2.0",
    "PD_HY_2.5": r"/content/drive/MyDrive/sortedgaitdata/PD/HY_2.5",
    "PD_HY_3.0": r"/content/drive/MyDrive/sortedgaitdata/PD/HY_3.0"
}

segment_length = 200
step_size = 50  # more overlapping


# === LOAD & SEGMENT ===
def load_and_segment_gait(folders, segment_length, step_size):
    segments, labels = [], []
    for label, folder in folders.items():
        if not os.path.exists(folder):
            print(f"Missing: {folder}")
            continue
        files = [f for f in os.listdir(folder) if f.endswith('.txt') or f.endswith('.csv')]
        for file in files:
            path = os.path.join(folder, file)
            try:
                df = pd.read_csv(path, header=None, sep='\t')
                signal = df.values.flatten().astype(float)
                for start in range(0, len(signal) - segment_length + 1, step_size):
                    segment = signal[start:start + segment_length]
                    segments.append(segment)
                    labels.append(label)
            except Exception as e:
                print(f"Error reading {file}: {e}")
    return np.array(segments), np.array(labels)


X, y = load_and_segment_gait(folders, segment_length, step_size)
print(f"Loaded: {X.shape}")
print("Counts:", dict(Counter(y)))
if X.shape[0] == 0:
    raise ValueError("No data loaded!")

# === SCALE ===
scaler = StandardScaler()
X_flat = X.reshape(-1, X.shape[-1])
X_scaled = scaler.fit_transform(X_flat).reshape(X.shape[0], segment_length, 1)

# === LABELS ===
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# === SPLIT ===
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# === MODEL ===
model = Sequential([
    Conv1D(32, 7, activation='relu', padding='same', input_shape=(segment_length, 1)),
    BatchNormalization(),
    Conv1D(64, 5, activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling1D(2),

    Conv1D(128, 3, activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling1D(2),

    Bidirectional(LSTM(128, return_sequences=True)),
    Dropout(0.4),
    LSTM(64),
    Dropout(0.4),

    Dense(128, activation='relu', kernel_initializer='he_normal'),
    Dropout(0.3),
    Dense(len(encoder.classes_), activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.summary()

# === CALLBACKS ===
callbacks = [
    EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
    ModelCheckpoint('/content/drive/MyDrive/best_gait_cnn_lstm.keras', save_best_only=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6, verbose=1)
]

# === TRAIN ===
history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=5,
    batch_size=32,
    callbacks=callbacks,
    verbose=2
)

# === EVALUATE ===
loss, acc = model.evaluate(X_test, y_test)
print(f"✅ Final Test Accuracy: {acc:.4f}")

# === SAVE ===
model.save('/content/drive/MyDrive/final_gait_cnn_lstm_optimized.h5')
