import streamlit as st
import serial
import time

st.set_page_config(page_title="Serial Test", layout="centered")
st.title("🔌 Streamlit Serial Port Test")

# ===================== USER INPUT =====================
port = st.text_input("Serial Port", value="COM3")
baud = st.number_input("Baud Rate", value=9600, step=100)

# ===================== DEBUG INFO =====================
st.subheader("Debug info")
st.write("serial module:", serial)
st.write("serial module path:", getattr(serial, "__file__", None))
st.write("Has serial.Serial:", hasattr(serial, "Serial"))

st.divider()

# ===================== CONNECT =====================
if st.button("Connect & Read"):
    try:
        ser = serial.Serial(port, baud, timeout=1)
        st.success(f"Connected to {port} at {baud} baud")

        st.write("Reading 5 lines:")
        lines = []

        for i in range(5):
            line = ser.readline().decode(errors="ignore").strip()
            lines.append(line)
            time.sleep(0.2)

        ser.close()

        for i, l in enumerate(lines):
            st.write(f"{i+1}: {l}")

    except Exception as e:
        st.error("Connection failed")
        st.exception(e)
