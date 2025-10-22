import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

def plot_sensor_overlay(file1, file2, sensors=["L1"], max_time=10.0):
    """
    Overlay the same FSR sensors from two files (e.g., Control vs PD) for visual comparison.
    """
    # Define sensor order
    sensor_coords = ["L1","L2","L3","L4","L5","L6","L7","L8",
                     "R1","R2","R3","R4","R5","R6","R7","R8"]

    def load_data(filepath):
        df = pd.read_csv(filepath, delim_whitespace=True, header=None)
        time = df.iloc[:, 0].values
        forces = df.iloc[:, 1:17].values
        mask = time <= max_time
        return time[mask], forces[mask]

    # Load both files
    time1, forces1 = load_data(file1)
    time2, forces2 = load_data(file2)

    # Plot setup
    plt.figure(figsize=(10, 5))

    for sensor_name in sensors:
        sensor_idx = sensor_coords.index(sensor_name)

        # Extract sensor forces
        f1 = forces1[:, sensor_idx]
        f2 = forces2[:, sensor_idx]

        # Plot both
        plt.plot(time1, f1, label=f"{sensor_name} - File 1", linewidth=2)
        plt.plot(time2, f2, label=f"{sensor_name} - File 2", linestyle='--', linewidth=2)

        # Optional: mark peaks on first dataset
        peaks, _ = find_peaks(f1, height=100, distance=50)
        plt.plot(time1[peaks], f1[peaks], "ro", label=f"{sensor_name} peaks (File 1)")

    plt.title(f"Overlay of {', '.join(sensors)} sensors (first {max_time}s)")
    plt.xlabel("Time (s)")
    plt.ylabel("Force")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# Example usage:
plot_sensor_overlay(
    r"C:\Users\nimay\FSR_Gait_Analysis\sortedgaitdata\PD\HY_3.0\GaPt21_01.txt",
    r"C:\Users\nimay\FSR_Gait_Analysis\sortedgaitdata\PD\HY_3.0\GaPt09_01.txt",
    sensors=["L1"],  # can be ["L1", "R1"] etc.
    max_time=30.0
)
