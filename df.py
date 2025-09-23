import os
import pandas as pd

def data_to_df():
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
                # Read each file as tab-separated values
                df = pd.read_csv(file_path, sep='\t', header=None)

                # Compute mean for each column (assumes 18 columns per sample)
                means = df.mean().values  # numpy array of shape (18,)
                X.append(means)
                y.append(label)
            except Exception as e:
                print(f"Skipping {file_path} due to error: {e}")

    # Convert to DataFrame and Series
    X_df = pd.DataFrame(X, columns=[f"col{i+1}" for i in range(19)])
    y_series = pd.Series(y)

    return X_df, y_series
