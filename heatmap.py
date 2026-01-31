import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# sensor coordinates (left + right)
sensor_coords = {
    "L1": (-500, -800), "L2": (-700, -400), "L3": (-300, -400), "L4": (-700, 0),
    "L5": (-300, 0), "L6": (-700, 400), "L7": (-300, 400), "L8": (-500, 800),
    "R1": (500, -800), "R2": (700, -400), "R3": (300, -400), "R4": (700, 0),
    "R5": (300, 0), "R6": (700, 400), "R7": (300, 400), "R8": (500, 800)
}

def animate_gait_file(filepath, interval=8):
    # load file
    df = pd.read_csv(filepath, delim_whitespace=True, header=None)
    time = df.iloc[:, 0].values  # first column is time
    forces = df.iloc[:, 1:17].values  # 8 left + 8 right sensors

    # coords
    coords = np.array(list(sensor_coords.values()))
    x, y = coords[:, 0], coords[:, 1]

    # figure
    fig, ax = plt.subplots()
    scat = ax.scatter(
        x, y,
        c=forces[0],
        cmap="bwr",  # blue = low, red = high
        s=400,
        vmin=0,
        vmax=200
    )
    ax.set_aspect("equal")
    ax.axis("off")
    cbar = plt.colorbar(scat, ax=ax)  # optional: add a colorbar
    cbar.set_label("Pressure")

    # update function
    def update(frame):
        scat.set_array(forces[frame])
        ax.set_title(f"Timestep: {time[frame]:.2f} s", fontsize=12)
        return scat,

    ani = animation.FuncAnimation(fig, update, frames=len(forces), interval=interval, blit=False)
    plt.show()
    return ani

animate_gait_file(r"C:\Users\nimay\FSR_Gait_Analysis\sortedgaitdata\Control\JuCo01_01.txt")