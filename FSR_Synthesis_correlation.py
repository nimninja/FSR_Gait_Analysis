import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# =========================
# 1. LOAD DATA
# =========================
file_path = r"C:\Users\nimay\FSR_Gait_Analysis\sortedgaitdata\Control\JuCo01_01.txt"
df = pd.read_csv(file_path, sep=r"\s+", header=None)

# Assign column names
left_cols = [f"L{i}" for i in range(1, 9)]
right_cols = [f"R{i}" for i in range(1, 9)]
columns = ["time"] + left_cols + right_cols + ["L_sum", "R_sum"]
df.columns = columns

# Filter out air phase
df = df[(df["L_sum"] + df["R_sum"]) > 0]

# =========================
# 2. CORRELATION HEATMAPS
# =========================
fsr_cols = left_cols + right_cols
plt.figure(figsize=(12, 10))
sns.heatmap(df[fsr_cols].corr(), cmap="coolwarm")
plt.title("FSR Correlation Matrix (Both Feet)")
plt.show()

plt.figure(figsize=(6, 5))
sns.heatmap(df[left_cols].corr(), cmap="coolwarm")
plt.title("Left Foot Correlation")
plt.show()

plt.figure(figsize=(6, 5))
sns.heatmap(df[right_cols].corr(), cmap="coolwarm")
plt.title("Right Foot Correlation")
plt.show()


# =========================
# 3. PCA for Sensor Selection
# =========================
def pca_analysis(sensor_cols, foot_name="Left"):
    scaler = StandardScaler()
    X = scaler.fit_transform(df[sensor_cols])
    pca = PCA()
    pca.fit(X)

    explained = pca.explained_variance_ratio_
    cumulative = np.cumsum(explained)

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

    # Automatic interpretation
    for i, val in enumerate(cumulative):
        if val >= 0.9:
            print(f"👉 {foot_name} Foot: {i + 1} components explain 90% variance")
            break

    # Compute sensor importance
    top_pcs = 3
    loadings = np.abs(pca.components_[:top_pcs, :])
    sensor_importance = loadings.sum(axis=0)
    num_sensors_to_keep = 4
    top_sensor_indices = np.argsort(sensor_importance)[-num_sensors_to_keep:]
    top_sensors = [sensor_cols[i] for i in top_sensor_indices]
    print(f"Recommended sensors to keep ({foot_name}): {top_sensors}")

    return top_sensors


top_sensors_L = pca_analysis(left_cols, "Left")
top_sensors_R = pca_analysis(right_cols, "Right")


# =========================
# 4. SENSOR RECONSTRUCTION
# =========================
def reconstruct_sensors(all_sensors, top_sensors, foot_name="Left"):
    discarded = [s for s in all_sensors if s not in top_sensors]
    X_keep = df[top_sensors].values
    Y_discard = df[discarded].values

    # Train/test split
    X_train, X_test, Y_train, Y_test = train_test_split(
        X_keep, Y_discard, test_size=0.2, random_state=42
    )

    # Extra Trees regression
    model = ExtraTreesRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, Y_train)
    Y_pred = model.predict(X_test)

    # Metrics
    mse = mean_squared_error(Y_test, Y_pred)
    r2 = r2_score(Y_test, Y_pred)
    mae = mean_absolute_error(Y_test, Y_pred)
    print(f"{foot_name} Foot Reconstruction - MSE: {mse:.2f}, MAE: {mae:.2f}, R2: {r2:.3f}")

    # Correlation per sensor
    corrs = [np.corrcoef(Y_test[:, i], Y_pred[:, i])[0, 1] for i in range(Y_test.shape[1])]
    for i, c in enumerate(corrs):
        print(f"Sensor {discarded[i]} correlation: {c:.3f}")

    # Visualizations
    # 1. Original vs Reconstructed Time Series
    plt.figure(figsize=(12, 6))
    for i in range(Y_test.shape[1]):
        plt.plot(Y_test[:, i], label=f"Original {discarded[i]}")
        plt.plot(Y_pred[:, i], alpha=0.6, linestyle='--', label=f"Reconstructed {discarded[i]}")
    plt.title(f"{foot_name} Foot Sensor Reconstruction")
    plt.xlabel("Sample Index")
    plt.ylabel("FSR Value")
    plt.legend()
    plt.show()

    # 2. Error Over Time
    error = Y_test - Y_pred
    plt.figure(figsize=(12, 4))
    for i in range(error.shape[1]):
        plt.plot(error[:, i], label=f"Error {discarded[i]}")
    plt.axhline(0, color='black', linestyle='--')
    plt.title(f"{foot_name} Foot Reconstruction Error Over Time")
    plt.xlabel("Sample Index")
    plt.ylabel("Error")
    plt.legend()
    plt.show()

    # 3. Scatter Original vs Reconstructed (first sensor)
    plt.figure(figsize=(6, 6))
    plt.scatter(Y_test[:, 0], Y_pred[:, 0], alpha=0.5)
    plt.plot([Y_test[:, 0].min(), Y_test[:, 0].max()],
             [Y_test[:, 0].min(), Y_test[:, 0].max()], 'r--')
    plt.xlabel(f"Original {discarded[0]}")
    plt.ylabel(f"Reconstructed {discarded[0]}")
    plt.title(f"{foot_name} Foot {discarded[0]}: Original vs Reconstructed")
    plt.show()

    # 4. Correlation Heatmap (original vs reconstructed)
    corr_matrix = np.corrcoef(Y_test.T, Y_pred.T)[:Y_test.shape[1], Y_test.shape[1]:]
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm",
                xticklabels=discarded, yticklabels=discarded)
    plt.xlabel("Reconstructed Sensors")
    plt.ylabel("Original Sensors")
    plt.title(f"{foot_name} Foot Original vs Reconstructed Correlation")
    plt.show()

    # =========================
    # 5. 1000-SAMPLE SNIPPET (Visualization Only)
    # =========================

    print(f"\n📊 {foot_name} Foot - 1000 Sample Snippet Visualization")

    snippet_len = min(100, len(Y_test))

    for i, sensor in enumerate(discarded):
        plt.figure(figsize=(10, 4))

        plt.plot(
            Y_test[:snippet_len, i],
            label="Original",
            linewidth=2
        )

        plt.plot(
            Y_pred[:snippet_len, i],
            linestyle="--",
            label="Reconstructed",
            linewidth=2
        )

        # correlation for snippet
        corr = np.corrcoef(
            Y_test[:snippet_len, i],
            Y_pred[:snippet_len, i]
        )[0, 1]

        plt.title(f"{foot_name} {sensor} (First {snippet_len} Samples) | Corr={corr:.3f}")
        plt.xlabel("Sample Index")
        plt.ylabel("FSR Value")
        plt.legend()
        plt.grid()

        plt.show()


reconstruct_sensors(left_cols, top_sensors_L, "Left")
reconstruct_sensors(right_cols, top_sensors_R, "Right")

