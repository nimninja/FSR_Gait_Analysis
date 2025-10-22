import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

sensor_coords = {
    "L1": (-500, -800), "L2": (-700, -400), "L3": (-300, -400), "L4": (-700, 0),
    "L5": (-300, 0), "L6": (-700, 400), "L7": (-300, 400), "L8": (-500, 800),
    "R1": (500, -800), "R2": (700, -400), "R3": (300, -400), "R4": (700, 0),
    "R5": (300, 0), "R6": (700, 400), "R7": (300, 400), "R8": (500, 800)
}

def animate_gait_file(filepath, interval=1):
    # load file
    df = pd.read_csv(filepath, delim_whitespace=True, header=None)
    time = df.iloc[:, 0].values
    forces = df.iloc[:, 1:17].values
    sensors = list(sensor_coords.keys())

    left_sensors = sensors[:8]
    right_sensors = sensors[8:]

    left_forces = forces[:, :8]
    right_forces = forces[:, 8:]


    fig_left, axes_left = plt.subplots(4, 2, figsize=(12, 10), sharex=True)
    axes_left = axes_left.flatten()
    for i, sensor in enumerate(left_sensors):
        axes_left[i].plot(time, left_forces[:, i], color='tab:blue')
        axes_left[i].set_title(sensor)
        axes_left[i].grid(True)
        if i >= 6:  # bottom row
            axes_left[i].set_xlabel("Time (s)")
        if i % 2 == 0:  # first column
            axes_left[i].set_ylabel("Force")
    plt.suptitle("Left Foot Sensors", fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()


    fig_right, axes_right = plt.subplots(4, 2, figsize=(12, 10), sharex=True)
    axes_right = axes_right.flatten()
    for i, sensor in enumerate(right_sensors):
        axes_right[i].plot(time, right_forces[:, i], color='tab:red')
        axes_right[i].set_title(sensor)
        axes_right[i].grid(True)
        if i >= 6:  # bottom row
            axes_right[i].set_xlabel("Time (s)")
        if i % 2 == 0:  # first column
            axes_right[i].set_ylabel("Force")
    plt.suptitle("Right Foot Sensors", fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()


    coords = np.array(list(sensor_coords.values()))
    x, y = coords[:, 0], coords[:, 1]

    fig, ax = plt.subplots()
    scat = ax.scatter(
        x, y,
        c=forces[0],
        cmap="bwr",
        s=400,
        vmin=forces.min(),
        vmax=300
    )
    ax.set_aspect("equal")
    ax.axis("off")
    cbar = plt.colorbar(scat, ax=ax)
    cbar.set_label("Pressure")

    def update(frame):
        scat.set_array(forces[frame])
        ax.set_title(f"Timestep: {time[frame]:.2f} s", fontsize=12)
        return scat,

    ani = animation.FuncAnimation(fig, update, frames=len(forces), interval=interval, blit=False)
    plt.show()
    return ani

animate_gait_file(r"C:\Users\nimay\FSR_Gait_Analysis\sortedgaitdata\Control\GaCo01_01.txt")
