import os
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv1D, Dense, Flatten, Dropout, MaxPooling1D, GlobalAveragePooling1D
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.sequence import pad_sequences

# 🆕 imports
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.metrics import Precision, Recall, AUC

BASE_DIR = r"C:\Users\nimay\FSR_Gait_Analysis\sortedgaitdata"

X = []
y = []

def extract_files(folder_path, label):
    for file in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file)
        data = np.loadtxt(file_path)
        X.append(data)
        y.append(label)

label = 0
for folder in os.listdir(BASE_DIR):
    folder_path = os.path.join(BASE_DIR, folder)
    print("Processing folder:", folder)
    extract_files(folder_path, label)
    label += 1

X_padded = pad_sequences(X, dtype="float32", padding="post")

X_array = np.array(X_padded)
y_array = np.array(y)

print("X shape:", X_array.shape)
print("y shape:", y_array.shape)

num_classes = len(np.unique(y_array))
y_cat = to_categorical(y_array, num_classes=num_classes)

X_train, X_test, y_train, y_test = train_test_split(
    X_array, y_cat, test_size=0.2, random_state=42, stratify=y_array
)

inp = Input(shape=(X_array.shape[1], X_array.shape[2]))

# 🔹 Preserve temporal detail early
x = Conv1D(64, kernel_size=3, activation="relu", padding="same")(inp)
x = Conv1D(64, kernel_size=5, activation="relu", padding="same")(x)

# 🔹 Delay compression
x = MaxPooling1D(pool_size=2)(x)

# 🔹 Higher-level temporal patterns
x = Conv1D(128, kernel_size=3, activation="relu", padding="same")(x)

# 🔹 Soft temporal aggregation (recall-friendly)
x = GlobalAveragePooling1D()(x)

# 🔹 Classifier
x = Dense(64, activation="relu")(x)
x = Dropout(0.25)(x)

out = Dense(num_classes, activation="softmax")(x)


model = Model(inputs=inp, outputs=out)

model.compile(
    loss="categorical_crossentropy",
    optimizer="adam",
    metrics=["accuracy", Precision(name="precision"), Recall(name="recall"), AUC(name="auc")]
)

model.summary()

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=30,
    restore_best_weights=True
)

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=100,
    batch_size=16,
    verbose=1,
)

from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import numpy as np

y_prob = model.predict(X_test)

y_pred = np.argmax(y_prob, axis=1)
y_true = np.argmax(y_test, axis=1)


acc = accuracy_score(y_true, y_pred)
print(f"\nAccuracy: {acc:.4f}")

print("\nClassification Report:")
print(classification_report(y_true, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))


