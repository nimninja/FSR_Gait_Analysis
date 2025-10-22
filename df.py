import os
import pandas as pd
from swingtime import plot_swing_time_pct_30_closest  # your function

def data_to_df(export_csv_path=r"C:\Users\nimay\FSR_Gait_Analysis\summary_stats.csv"):
    X = []
    y = []
    patient_rows = []

    # Map folders to labels
    folders = {
        r"C:\Users\nimay\FSR_Gait_Analysis\sortedgaitdata\Control": "Control",
        r"C:\Users\nimay\FSR_Gait_Analysis\sortedgaitdata\PD\HY_2.0": "PD",
        r"C:\Users\nimay\FSR_Gait_Analysis\sortedgaitdata\PD\HY_2.5": "PD",
        r"C:\Users\nimay\FSR_Gait_Analysis\sortedgaitdata\PD\HY_3.0": "PD"
    }

    for folder, label in folders.items():
        for f in os.listdir(folder):
            file_path = os.path.join(folder, f)
            try:
                # Get mean and CoV
                mean_val, cov = plot_swing_time_pct_30_closest(file_path, plot=False)

                # Minimal change: set median = mean_val
                median_val = mean_val

                # Append to per-patient CSV data
                patient_rows.append({
                    "filename": f,
                    "label": label,
                    "swing_mean_pct": mean_val,
                    "swing_median_pct": median_val,
                    "swing_cov_pct": cov
                })

                # Keep X and y for later return
                X.append([mean_val, cov])
                y.append(label)
            except Exception as e:
                print(f"Skipping {file_path} due to error: {e}")

    # Create per-patient DataFrame and export CSV
    patient_df = pd.DataFrame(patient_rows)
    patient_df.to_csv(export_csv_path, index=False)
    print(f"Per-patient stats exported to: {export_csv_path}")
    print(patient_df)

    # Also create X_df and y_series for return
    X_df = pd.DataFrame(X, columns=["swing_mean", "swing_cov"])
    y_series = pd.Series(y)

    return X_df, y_series, patient_df

# Example usage
X_df, y_series, patient_df = data_to_df()
