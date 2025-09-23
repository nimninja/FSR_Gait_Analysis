import pandas as pd
import numpy as np
import os

X = []
y = []
def data_to_df():

    X = []
    y = []
    for f in os.listdir(r"C:\Users\nimay\FSR_Gait_Analysis\sortedgaitdata\Control"):
        with open(os.path.join(r"C:\Users\nimay\FSR_Gait_Analysis\sortedgaitdata\Control", f), "r", encoding="utf-8") as file:
            contents = file.read()
            X.append(contents)
            y.append("Control")

    # PD HY 2.0
    for f in os.listdir(r"C:\Users\nimay\FSR_Gait_Analysis\sortedgaitdata\PD\HY_2.0"):
        with open(os.path.join(r"C:\Users\nimay\FSR_Gait_Analysis\sortedgaitdata\PD\HY_2.0", f), "r", encoding="utf-8") as file:
            contents = file.read()
            X.append(contents)
            y.append("PD")

    # PD HY 2.5
    for f in os.listdir(r"C:\Users\nimay\FSR_Gait_Analysis\sortedgaitdata\PD\HY_2.5"):
        with open(os.path.join(r"C:\Users\nimay\FSR_Gait_Analysis\sortedgaitdata\PD\HY_2.5", f), "r", encoding="utf-8") as file:
            contents = file.read()
            X.append(contents)
            y.append("PD")

    # PD HY 3.0
    for f in os.listdir(r"C:\Users\nimay\FSR_Gait_Analysis\sortedgaitdata\PD\HY_3.0"):
        with open(os.path.join(r"C:\Users\nimay\FSR_Gait_Analysis\sortedgaitdata\PD\HY_3.0", f), "r", encoding="utf-8") as file:
            contents = file.read()
            X.append(contents)
            y.append("PD")

    return X, y
