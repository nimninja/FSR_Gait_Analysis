import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import os
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from scipy.ndimage import uniform_filter1d

# =========================
# 1. PATHS
# =========================
data_folder = r"C:\Users\nimay\FSR_Gait_Analysis\sortedgaitdata\Control"

# =========================
# 2. PREPROCESS FUNCTION
# =========================
def preprocess(df):
    left_cols = [f"L{i}" for i in range(1, 9)]
    right_cols = [f"R{i}" for i in range(1, 9)]
    columns = ["time"] + left_cols + right_cols + ["L_sum", "R_sum"]
    df.columns = columns
    df = df[(df["L_sum"] + df["R_sum"]) > 0]  # remove air phase
    return df

# =========================
# 3. LOAD ALL FILE NAMES
# =========================
all_files = [f for f in os.listdir(data_folder) if f.endswith(".txt")]
left_cols = [f"L{i}" for i in range(1, 9)]
right_cols = [f"R{i}" for i in range(1, 9)]
fsr_cols = left_cols + right_cols

# =========================
# 4. PCA FUNCTION
# =========================
def pca_analysis(sensor_cols, foot_name, df_used):
    scaler = StandardScaler()
    X = scaler.fit_transform(df_used[sensor_cols])
    pca = PCA()
    pca.fit(X)
    cumulative = np.cumsum(pca.explained_variance_ratio_)

    # Plot cumulative variance
    plt.figure()
    plt.plot(cumulative, marker='o')
    plt.axhline(0.9, linestyle='--', label='90%')
    plt.axhline(0.95, linestyle='--', label='95%')
    plt.xlabel("Components")
    plt.ylabel("Cumulative Variance")
    plt.title(f"PCA - {foot_name} Foot")
    plt.legend()
    plt.grid()
    plt.show()

    # Components for 90% variance
    for i, val in enumerate(cumulative):
        if val >= 0.9:
            print(f"👉 {foot_name}: {i+1} components explain 90% variance")
            break

    # Sensor importance
    top_pcs = 3
    loadings = np.abs(pca.components_[:top_pcs, :])
    importance = loadings.sum(axis=0)
    top_idx = np.argsort(importance)[-4:]
    top_sensors = [sensor_cols[i] for i in top_idx]
    print(f"Recommended sensors ({foot_name}): {top_sensors}")
    return top_sensors

# =========================
# 5. RECONSTRUCTION FUNCTION
# =========================
def reconstruct_full(all_cols, top_sensors, df_train, df_test, foot_name, smoothing_window=5):
    discarded = [c for c in all_cols if c not in top_sensors]

    X_train = df_train[top_sensors].values
    Y_train = df_train[discarded].values

    X_test = df_test[top_sensors].values
    Y_test = df_test[discarded].values

    # Train model
    model = ExtraTreesRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, Y_train)
    Y_pred = model.predict(X_test)

    # Apply smoothing
    Y_pred_smooth = uniform_filter1d(Y_pred, size=smoothing_window, axis=0)

    # Metrics
    mse = mean_squared_error(Y_test, Y_pred_smooth)
    mae = mean_absolute_error(Y_test, Y_pred_smooth)
    r2 = r2_score(Y_test, Y_pred_smooth)

    print(f"\n{foot_name} Foot Results (Smoothed, window={smoothing_window}):")
    print(f"MSE: {mse:.2f}, MAE: {mae:.2f}, R2: {r2:.3f}")

    # Correlation per sensor
    corrs = [np.corrcoef(Y_test[:, i], Y_pred_smooth[:, i])[0,1] for i in range(Y_test.shape[1])]
    for i, sensor in enumerate(discarded):
        print(f"{sensor} correlation: {corrs[i]:.3f}")

    # =========================
    # GRAPHS
    # 1. Original vs Reconstructed
    plt.figure(figsize=(12, 6))
    for i in range(Y_test.shape[1]):
        plt.plot(Y_test[:, i], label=f"Original {discarded[i]}")
        plt.plot(Y_pred_smooth[:, i], linestyle='--', alpha=0.6, label=f"Reconstructed {discarded[i]}")
    plt.title(f"{foot_name} Foot Sensor Reconstruction")
    plt.xlabel("Sample Index")
    plt.ylabel("FSR Value")
    plt.legend()
    plt.show()

    # 2. Error over time
    plt.figure(figsize=(12, 4))
    error = Y_test - Y_pred_smooth
    for i in range(error.shape[1]):
        plt.plot(error[:, i], label=f"Error {discarded[i]}")
    plt.axhline(0, color='black', linestyle='--')
    plt.title(f"{foot_name} Foot Reconstruction Error Over Time")
    plt.xlabel("Sample Index")
    plt.ylabel("Error")
    plt.legend()
    plt.show()

    # 3. Scatter plot first sensor
    plt.figure(figsize=(6, 6))
    plt.scatter(Y_test[:, 0], Y_pred_smooth[:, 0], alpha=0.5)
    plt.plot([Y_test[:, 0].min(), Y_test[:, 0].max()],
             [Y_test[:, 0].min(), Y_test[:, 0].max()], 'r--')
    plt.xlabel(f"Original {discarded[0]}")
    plt.ylabel(f"Reconstructed {discarded[0]}")
    plt.title(f"{foot_name} Foot {discarded[0]}: Original vs Reconstructed")
    plt.show()

    # 4. Correlation heatmap
    corr_matrix = np.corrcoef(Y_test.T, Y_pred_smooth.T)[:Y_test.shape[1], Y_test.shape[1]:]
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", xticklabels=discarded, yticklabels=discarded)
    plt.xlabel("Reconstructed Sensors")
    plt.ylabel("Original Sensors")
    plt.title(f"{foot_name} Foot Original vs Reconstructed Correlation")
    plt.show()

    # 5. 100-sample snippet
    snippet_len = min(100, len(Y_test))
    print(f"\n📊 {foot_name} Foot - 100 Sample Snippet Visualization")
    for i, sensor in enumerate(discarded):
        plt.figure(figsize=(10, 4))
        plt.plot(Y_test[:snippet_len, i], label="Original", linewidth=2)
        plt.plot(Y_pred_smooth[:snippet_len, i], linestyle="--", label="Reconstructed (Smoothed)", linewidth=2)
        corr = np.corrcoef(Y_test[:snippet_len, i], Y_pred_smooth[:snippet_len, i])[0, 1]
        plt.title(f"{foot_name} {sensor} | Corr={corr:.3f}")
        plt.xlabel("Sample Index")
        plt.ylabel("FSR Value")
        plt.legend()
        plt.grid()
        plt.show()

# =========================
# 6. LOOP THROUGH ALL FILES (Leave-One-Out)
# =========================
for test_file in all_files:
    print(f"\n====================\nTesting on file: {test_file}\n====================")
    train_files = [f for f in all_files if f != test_file]
    train_dfs = [preprocess(pd.read_csv(os.path.join(data_folder, f), sep=r"\s+", header=None)) for f in train_files]
    df_train = pd.concat(train_dfs, ignore_index=True)
    df_test = preprocess(pd.read_csv(os.path.join(data_folder, test_file), sep=r"\s+", header=None))

    # Correlation heatmaps on training data
    plt.figure(figsize=(12, 10))
    sns.heatmap(df_train[fsr_cols].corr(), cmap="coolwarm")
    plt.title(f"FSR Correlation Matrix (Both Feet) - Training Data (excluding {test_file})")
    plt.show()

    plt.figure(figsize=(6, 5))
    sns.heatmap(df_train[left_cols].corr(), cmap="coolwarm")
    plt.title(f"Left Foot Correlation - Training Data (excluding {test_file})")
    plt.show()

    plt.figure(figsize=(6, 5))
    sns.heatmap(df_train[right_cols].corr(), cmap="coolwarm")
    plt.title(f"Right Foot Correlation - Training Data (excluding {test_file})")
    plt.show()

    # PCA
    top_L = pca_analysis(left_cols, "Left", df_train)
    top_R = pca_analysis(right_cols, "Right", df_train)

    # Reconstruction & full graphs
    reconstruct_full(left_cols, top_L, df_train, df_test, "Left", smoothing_window=15)
    reconstruct_full(right_cols, top_R, df_train, df_test, "Right", smoothing_window=15)