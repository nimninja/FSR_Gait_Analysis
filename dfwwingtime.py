import os
import pandas as pd
import numpy as np
from swingtime import analyze_swing_time  # your function

def data_to_df_left_cv():
    X = []
    y = []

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
                # Compute left CV using your function
                left_cv, _, _ = analyze_swing_time(file_path, plot=False)

                if np.isnan(left_cv):
                    print(f"Skipping {f} because of NaN CV")
                    continue

                X.append([left_cv])  # wrap in list to make it a 2D array
                y.append(label)

            except Exception as e:
                print(f"Skipping {f} due to error: {e}")

    # Convert to DataFrame and Series
    X_df = pd.DataFrame(X, columns=["left_cv"])
    y_series = pd.Series(y)

    print(X_df.head())
    return X_df, y_series

# Example usage
X, y = data_to_df_left_cv()
print(X)