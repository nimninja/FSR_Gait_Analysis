import streamlit as st
import serial
import time

# -------- SERIAL SETUP --------
PORT = "COM5"   # CHANGE THIS
BAUD = 115200

ser = serial.Serial(PORT, BAUD, timeout=1)

# -------- SEND MODE --------
def set_mode(mode):
    if mode == "LIVE":
        ser.write(b"LIVE\n")
    elif mode == "LOW":
        ser.write(b"LOW\n")

# -------- READ DATA --------
def read_data():
    try:
        line = ser.readline().decode().strip()
        if line:
            values = list(map(int, line.split(",")))
            return values
    except:
        return None

# -------- UI --------
st.title("GaitSense Dashboard")

tab1, tab2 = st.tabs(["Live Mode", "Low Power Mode"])

# ===== LIVE MODE =====
with tab1:
    st.header("Live Streaming")

    if st.button("Start Live Mode"):
        set_mode("LIVE")

    placeholder = st.empty()

    while True:
        data = read_data()
        if data:
            placeholder.write(data)

# ===== LOW POWER MODE =====
with tab2:
    st.header("Low Power Mode")

    if st.button("Start Low Power Mode"):
        set_mode("LOW")

    st.write("Waiting for walking detection...")

    placeholder = st.empty()

    while True:
        data = read_data()
        if data:
            placeholder.write(data)