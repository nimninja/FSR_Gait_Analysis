"""
GaitSense — Single insole serial test app.
Reads from one ESP32 over serial, shows live force (N) for 8 sensors
and a plot that matches sensor placement on the insole.
"""
import time
import serial
import serial.tools.list_ports
import streamlit as st
import numpy as np
import plotly.graph_objects as go

# ─── Constants (match streamlitmain.py) ─────────────────────────────────────
V_IN = 3.3
R_FIXED = 10000.0
BAUD_RATE = 115200
SERIAL_TIMEOUT = 1.0
NUM_SENSORS = 8
ADC_MAX = 4095
UI_UPDATE_INTERVAL = 0.10  # seconds between GUI updates

# Insole sensor positions (x, y) — same as left foot in copscratch/streamlitmain
# Heel → toe roughly along y; x is medial/lateral
SENSOR_POSITIONS = [
    (-500, -800), (-700, -400), (-300, -400), (-700, 0),
    (-300, 0), (-700, 400), (-300, 400), (-500, 800),
]
# Map raw ESP32 order (pin 32,33,34,35,36,39,25,26 = indices 0..7) to display positions.
# Position 0 (-500,-800) = raw index 4 (pin 36), etc. (matches streamlitmain SORT_ORDER_LEFT)
SORT_ORDER_LEFT = [4, 7, 5, 6, 2, 1, 3, 0]

# ─── Force conversion (from streamlitmain.py) ───────────────────────────────
def analog_to_resistance(val):
    if val <= 0:
        return float("inf")
    v_out = val * V_IN / 4095.0
    return R_FIXED * (V_IN / v_out - 1)


def resistance_to_force(res):
    if res <= 0 or res == float("inf"):
        return 0.0
    conductance = 1.0 / (res / 1000.0)
    slope = (50 - 10) / (0.25 - 0.05)
    intercept = 10 - slope * 0.05
    return max(0, slope * conductance + intercept) * 9.81


def parse_sensor_line(line):
    vals = np.fromstring(line, sep=",", dtype=np.int32)
    if vals.size != NUM_SENSORS:
        return None
    if np.any(vals < 0):
        return None
    return np.clip(vals, 0, ADC_MAX)


def read_latest_line(ser):
    latest = b""
    while ser.in_waiting > 0:
        pkt = ser.readline()
        if not pkt:
            break
        latest = pkt
    if latest:
        return latest.decode("utf-8", errors="replace").strip()
    pkt = ser.readline()
    return pkt.decode("utf-8", errors="replace").strip() if pkt else ""


# ─── Streamlit config ───────────────────────────────────────────────────────
st.set_page_config(page_title="GaitSense Insole Test", layout="wide")
st.markdown("## GaitSense — Single Insole Sensor Test")
st.markdown("Connect one ESP32 insole. Select serial port and press **Connect & Start** to stream force (N) for all 8 sensors.")

# ─── Serial port selection ────────────────────────────────────────────────
ports = list(serial.tools.list_ports.comports())
port_options = [f"{p.device} — {p.description}" for p in ports]
port_devices = [p.device for p in ports]

col_sel, col_btn = st.columns([3, 1])
with col_sel:
    if port_options:
        port_choice = st.selectbox(
            "Serial port",
            options=range(len(port_options)),
            format_func=lambda i: port_options[i],
            key="port_select",
        )
        selected_port = port_devices[port_choice]
    else:
        selected_port = st.text_input("Serial port (e.g. /dev/tty.usbserial-0001 or COM3)", value="")
with col_btn:
    connect_clicked = st.button("Connect & Start", type="primary")

if not selected_port and connect_clicked:
    st.error("Please select or enter a serial port.")
    st.stop()

# ─── Session state for connection and live data ─────────────────────────────
if "ser" not in st.session_state:
    st.session_state.ser = None
if "running" not in st.session_state:
    st.session_state.running = False
if "forces" not in st.session_state:
    st.session_state.forces = [0.0] * NUM_SENSORS

# ─── Connect on button press ───────────────────────────────────────────────
if connect_clicked and selected_port:
    if st.session_state.ser is not None:
        try:
            st.session_state.ser.close()
        except Exception:
            pass
        st.session_state.ser = None
    try:
        st.session_state.ser = serial.Serial(
            selected_port, BAUD_RATE, timeout=SERIAL_TIMEOUT
        )
        time.sleep(0.5)
        st.session_state.ser.reset_input_buffer()
        st.session_state.running = True
        st.success(f"Connected to {selected_port}. Displaying live data.")
    except serial.SerialException as e:
        st.error(f"Could not open port: {e}")
        st.stop()

# ─── Live display when connected and running ────────────────────────────────
if st.session_state.ser is not None and st.session_state.ser.is_open and st.session_state.running:
    if "chart_update_count" not in st.session_state:
        st.session_state.chart_update_count = 0

    # Read latest serial data (non-blocking)
    try:
        line = read_latest_line(st.session_state.ser)
        if line:
            vals = parse_sensor_line(line)
            if vals is not None:
                raw_forces = [
                    resistance_to_force(analog_to_resistance(int(v)))
                    for v in vals
                ]
                # Reorder to match physical sensor positions (e.g. (-500,-800) = raw index 4)
                st.session_state.forces = [raw_forces[i] for i in SORT_ORDER_LEFT]
    except Exception as e:
        st.error(f"Serial read error: {e}")
        st.session_state.running = False
        try:
            st.session_state.ser.close()
        except Exception:
            pass
        st.session_state.ser = None
        st.rerun()

    forces = st.session_state.forces

    # 8 metrics in two rows (4+4)
    row1 = st.columns(4)
    row2 = st.columns(4)
    for i in range(8):
        col = row1[i % 4] if i < 4 else row2[i % 4]
        with col:
            st.metric(label=f"Sensor {i + 1}", value=f"{forces[i]:.1f} N")

    # Insole plot: sensor positions with bubble size = force
    xs = [SENSOR_POSITIONS[i][0] for i in range(8)]
    ys = [SENSOR_POSITIONS[i][1] for i in range(8)]
    scale = 0.12
    sizes = [max(5, f * scale) for f in forces]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=xs, y=ys,
            mode="markers+text",
            marker=dict(
                size=sizes,
                color=forces,
                colorscale="Blues",
                showscale=True,
                colorbar=dict(title="Force (N)"),
                line=dict(width=1, color="rgba(96,165,250,0.8)"),
            ),
            text=[f"S{i+1}<br>{forces[i]:.1f} N" for i in range(8)],
            textposition="top center",
            textfont=dict(size=10),
        )
    )
    fig.update_layout(
        title="Insole sensor placement (force in N)",
        xaxis_title="X",
        yaxis_title="Y",
        height=400,
        showlegend=False,
        paper_bgcolor="#0f1b2d",
        plot_bgcolor="#0f1b2d",
        font=dict(color="#94a3b8"),
        margin=dict(t=50, b=50, l=50, r=80),
        xaxis=dict(scaleanchor="y", scaleratio=1, gridcolor="rgba(96,165,250,0.1)"),
        yaxis=dict(gridcolor="rgba(96,165,250,0.1)"),
    )
    st.session_state.chart_update_count += 1
    st.plotly_chart(
        fig, use_container_width=True,
        key=f"insole_sensor_chart_{st.session_state.chart_update_count}"
    )
    st.caption(f"Last update: {time.strftime('%H:%M:%S')} — Streaming from {selected_port}")

    # Stop button
    stop_clicked = st.button("Stop", type="secondary")
    if stop_clicked:
        st.session_state.running = False
        try:
            st.session_state.ser.close()
        except Exception:
            pass
        st.session_state.ser = None
        st.success("Streaming stopped.")
        st.rerun()

    time.sleep(UI_UPDATE_INTERVAL)
    st.rerun()
else:
    if not connect_clicked and (st.session_state.ser is None or not st.session_state.ser.is_open):
        st.info("Select a serial port and press **Connect & Start** to begin.")
