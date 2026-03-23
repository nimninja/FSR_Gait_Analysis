import socket
import time
import sys
import datetime
import pandas as pd

TARGET_MAC  = "d4:e9:f4:6f:2f:c6"
RFCOMM_CH   = 1
RETRY_DELAY = 3

V_IN    = 3.3
R_FIXED = 10000.0

def analog_to_resistance(val):
    if val <= 0: return float('inf')
    v_out = val * V_IN / 4095.0
    return R_FIXED * (V_IN / v_out - 1)

def resistance_to_force(r):
    if r <= 0 or r == float('inf'): return 0.0
    conductance = 1.0 / (r / 1000.0)
    slope     = (50 - 10) / (0.25 - 0.05)
    intercept = 10 - slope * 0.05
    return max(0, slope * conductance + intercept) * 9.81

def decode_row(line: str):
    parts = line.strip().split(",")
    # expect: ts_ms, adc0..7  → 9 fields
    if len(parts) != 9 or not all(p.isdigit() for p in parts):
        return None
    ts_ms  = int(parts[0])
    adc    = [int(p) for p in parts[1:]]
    forces = [resistance_to_force(analog_to_resistance(v)) for v in adc]
    return [ts_ms] + adc + forces   # 17 values

COLS = (
    ["ts_ms"] +
    [f"adc_{i}"     for i in range(8)] +
    [f"force_{i}_N" for i in range(8)]
)

def save_csv(rows: list, session_start: datetime.datetime) -> pd.DataFrame:
    ts   = session_start.strftime("%Y-%m-%d_%H-%M-%S")
    df   = pd.DataFrame(rows, columns=COLS)

    # Convert ts_ms to seconds, then compute real dt between samples
    df["time_s"] = (df["ts_ms"] - df["ts_ms"].iloc[0]) / 1000.0
    df["dt_s"]   = df["time_s"].diff().fillna(0.0).round(4)

    # Reorder: time_s and dt_s first
    cols = ["time_s", "dt_s"] + COLS
    df   = df[cols]

    path = rf'C:\Users\nitya\Downloads\FSR_Gait_Analysis\GaitSense_{ts}.csv'
    df.to_csv(path, index=False)
    print(f"[save] Saved → {path}  ({len(df)} rows)")
    return df

def stream(mac: str) -> None:
    sock = socket.socket(socket.AF_BLUETOOTH, socket.SOCK_STREAM, socket.BTPROTO_RFCOMM)
    sock.settimeout(10)
    sock.connect((mac, RFCOMM_CH))
    sock.settimeout(5)

    session_start = datetime.datetime.now()
    print(f"\n[conn] Connected to {mac}")
    print(f"[recv] Receiving transmission...\n")

    buf        = b""
    rows       = []
    start_time = time.time()

    try:
        while True:
            try:
                chunk = sock.recv(256)
                if not chunk:
                    break
                buf += chunk
            except TimeoutError:
                continue
            except OSError:
                break

            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                decoded = line.decode("utf-8", errors="replace").strip()
                if not decoded:
                    continue
                row = decode_row(decoded)
                if row:
                    rows.append(row)

    finally:
        sock.close()
        elapsed = time.time() - start_time

        if rows:
            print(f"\n{'─'*50}")
            print(f"  ✔  Transmission received")
            print(f"     Rows      : {len(rows)}")
            print(f"     Duration  : {elapsed:.2f}s")
            print(f"     Rate      : {len(rows)/elapsed:.1f} rows/s")
            print(f"{'─'*50}")

            df = save_csv(rows, session_start)

            # Timing sanity check
            mean_dt = df["dt_s"].iloc[1:].mean()
            max_dt  = df["dt_s"].iloc[1:].max()
            print(f"\n[timing] mean dt: {mean_dt*1000:.2f}ms  max dt: {max_dt*1000:.2f}ms  (target: 10.00ms)")

            print("\n[preview] Last 5 rows:")
            print(df[["time_s","dt_s"] + [f"force_{i}_N" for i in range(8)]].tail(5).to_string(index=False))
            print(f"\n[wait] ESP32 sleeping — reconnecting in ~30s...")

def main() -> None:
    mac = sys.argv[1] if len(sys.argv) > 1 else TARGET_MAC
    print(f"[init] Targeting {mac} — waiting for ESP32...\n")
    while True:
        try:
            stream(mac)
        except (OSError, TimeoutError) as e:
            print(f"[err]  {e}. Retrying in {RETRY_DELAY}s...")
            time.sleep(RETRY_DELAY)

if __name__ == "__main__":
    main()
