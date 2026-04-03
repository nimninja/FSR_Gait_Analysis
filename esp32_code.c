#include "BluetoothSerial.h"
#include <string.h>

BluetoothSerial SerialBT;

const int NUM_SENSORS = 8;
const int fsrPins[NUM_SENSORS] = {32, 33, 34, 35, 36, 39, 25, 26};

// ── Output pins for haptic/vibration/LED feedback ──
const int PIN_LEFT = 15;
const int PIN_RIGHT = 15;

const char *BT_DEVICE_NAME = "GaitSense ESP32 15";

// ── Command buffer ──
#define CMD_BUF_SIZE 32
static char cmdBuffer[CMD_BUF_SIZE];
static int cmdLen = 0;

// ══════════════════════════════════════════════════════════════════════════════
// LOW POWER MODE CONSTANTS
// ══════════════════════════════════════════════════════════════════════════════
#define LP_FORCE_THRESHOLD 100 // raw ADC sum across 8 sensors to detect walking
#define LP_MONITOR_INTERVAL 1000 // ms between 1 Hz monitor samples
#define LP_SAMPLE_INTERVAL 10    // ms between 100 Hz recording samples
#define LP_RECORD_SAMPLES 5000   // 50 s × 100 Hz
#define LP_RECORD_DURATION 50000 // 50 s in ms (safety timeout)

// ── State machine ──
enum Mode {
  MODE_CONTINUOUS,
  MODE_LP_MONITORING,
  MODE_LP_RECORDING,
  MODE_LP_TRANSMITTING
};
static Mode currentMode = MODE_CONTINUOUS;

// ── LP recording buffer (80 KB – fits in ESP32 SRAM) ──
static uint16_t lpBuffer[LP_RECORD_SAMPLES][NUM_SENSORS];
static int lpSampleCount = 0;

// ══════════════════════════════════════════════════════════════════════════════
// COMMAND HANDLING
// ══════════════════════════════════════════════════════════════════════════════
void handleCommand(const char *cmd) {
  // Haptic/LED commands
  if (strcmp(cmd, "L1") == 0)
    digitalWrite(PIN_LEFT, HIGH);
  else if (strcmp(cmd, "L0") == 0)
    digitalWrite(PIN_LEFT, LOW);
  else if (strcmp(cmd, "R1") == 0)
    digitalWrite(PIN_RIGHT, HIGH);
  else if (strcmp(cmd, "R0") == 0)
    digitalWrite(PIN_RIGHT, LOW);

  // Mode-switch commands
  else if (strcmp(cmd, "LPSTART") == 0) {
    currentMode = MODE_LP_MONITORING;
    lpSampleCount = 0;
    Serial.println("-> LP monitoring (1 Hz)");
    SerialBT.println("STATUS:LP_MONITORING"); // ACK over BT so Streamlit knows
  } else if (strcmp(cmd, "HPSTART") == 0) {
    currentMode = MODE_CONTINUOUS;
    Serial.println("-> Continuous (high power)");
    SerialBT.println("STATUS:CONTINUOUS"); // ACK over BT
  }
}

// ══════════════════════════════════════════════════════════════════════════════
// BLUETOOTH RESTART (re-discoverable after disconnect)
// ══════════════════════════════════════════════════════════════════════════════
bool btRestart() {
  SerialBT.end();
  delay(500);
  if (!SerialBT.begin(BT_DEVICE_NAME)) {
    Serial.println("BT restart failed");
    return false;
  }
  Serial.println("BT restarted – discoverable again");
  return true;
}

// ══════════════════════════════════════════════════════════════════════════════
// HELPER: drain BT commands (non-blocking)
// ══════════════════════════════════════════════════════════════════════════════
void drainCommands() {
  while (SerialBT.available()) {
    char c = (char)SerialBT.read();
    if (c == '\n' || c == '\r') {
      cmdBuffer[cmdLen] = '\0';
      if (cmdLen > 0)
        handleCommand(cmdBuffer);
      cmdLen = 0;
    } else if (cmdLen < CMD_BUF_SIZE - 1) {
      cmdBuffer[cmdLen++] = c;
    }
  }
}

// ══════════════════════════════════════════════════════════════════════════════
// HELPER: read all 8 sensors into a uint16_t array
// ══════════════════════════════════════════════════════════════════════════════
void readSensors(uint16_t out[NUM_SENSORS]) {
  for (int i = 0; i < NUM_SENSORS; i++) {
    out[i] = (uint16_t)analogRead(fsrPins[i]);
  }
}

// ══════════════════════════════════════════════════════════════════════════════
// HELPER: compute ADC sum of all sensors
// ══════════════════════════════════════════════════════════════════════════════
uint32_t sensorSum(const uint16_t vals[NUM_SENSORS]) {
  uint32_t s = 0;
  for (int i = 0; i < NUM_SENSORS; i++)
    s += vals[i];
  return s;
}

// ══════════════════════════════════════════════════════════════════════════════
// SETUP
// ══════════════════════════════════════════════════════════════════════════════
void setup() {
  Serial.begin(115200);
  pinMode(PIN_LEFT, OUTPUT);
  pinMode(PIN_RIGHT, OUTPUT);
  digitalWrite(PIN_LEFT, LOW);
  digitalWrite(PIN_RIGHT, LOW);

  if (!SerialBT.begin(BT_DEVICE_NAME)) {
    Serial.println("Bluetooth failed to start");
    while (1)
      ;
  }
  Serial.print("Bluetooth started. Pair with ");
  Serial.println(BT_DEVICE_NAME);
}

// ══════════════════════════════════════════════════════════════════════════════
// MAIN LOOP
// ══════════════════════════════════════════════════════════════════════════════
void loop() {
  bool connected = SerialBT.hasClient();

  // ── On disconnect: restart BT so device is discoverable without "forget" ──
  static bool was_connected = false;
  if (was_connected && !connected) {
    cmdLen = 0;
    currentMode = MODE_CONTINUOUS; // reset to default on disconnect
    btRestart();
    was_connected = false;
    return;
  }
  was_connected = connected;

  if (!connected) {
    delay(200);
    return;
  }

  // ── Always drain incoming commands ──
  drainCommands();

  // ══════════════════════════════════════════════════════════════════════════
  // MODE: Continuous (high power) – original behaviour
  // ══════════════════════════════════════════════════════════════════════════
  if (currentMode == MODE_CONTINUOUS) {
    uint16_t vals[NUM_SENSORS];
    readSensors(vals);
    for (int i = 0; i < NUM_SENSORS; i++) {
      SerialBT.print(vals[i]);
      Serial.print(vals[i]);
      if (i < NUM_SENSORS - 1) {
        SerialBT.print(",");
        Serial.print(",");
      }
    }
    SerialBT.println();
    Serial.println();
    delay(0); // yield
    return;
  }

  // ══════════════════════════════════════════════════════════════════════════
  // MODE: LP Monitoring – 1 Hz sampling, watch for force threshold
  // ══════════════════════════════════════════════════════════════════════════
  if (currentMode == MODE_LP_MONITORING) {
    uint16_t vals[NUM_SENSORS];
    readSensors(vals);
    uint32_t total = sensorSum(vals);

    // Debug: print to USB serial AND Bluetooth so Streamlit can show status
    Serial.print("[LP-MON] sum=");
    Serial.println(total);

    // Send heartbeat over BT so Streamlit knows we're alive and monitoring
    SerialBT.print("STATUS:MONITORING,sum=");
    SerialBT.println(total);

    if (total >= LP_FORCE_THRESHOLD) {
      Serial.println("-> Walk detected! Starting 100 Hz recording...");
      SerialBT.println("STATUS:RECORDING_START");

      lpSampleCount = 0;
      currentMode = MODE_LP_RECORDING;
      return; // begin recording immediately
    }

    delay(LP_MONITOR_INTERVAL);
    return;
  }

  // ══════════════════════════════════════════════════════════════════════════
  // MODE: LP Recording – 100 Hz into RAM, BT radio idle
  // ══════════════════════════════════════════════════════════════════════════
  if (currentMode == MODE_LP_RECORDING) {
    unsigned long recStart = millis();

    while (lpSampleCount < LP_RECORD_SAMPLES) {
      unsigned long sampleStart = millis();

      readSensors(lpBuffer[lpSampleCount]);
      lpSampleCount++;

      // Safety timeout (in case millis wraps or something weird)
      if (millis() - recStart > LP_RECORD_DURATION + 2000)
        break;

      // Wait remainder of 10 ms sample interval
      unsigned long elapsed = millis() - sampleStart;
      if (elapsed < LP_SAMPLE_INTERVAL) {
        delay(LP_SAMPLE_INTERVAL - elapsed);
      }
    }

    Serial.print("[LP-REC] Done. Samples: ");
    Serial.println(lpSampleCount);

    SerialBT.println("STATUS:TRANSMITTING_START");
    currentMode = MODE_LP_TRANSMITTING;
    return;
  }

  // ══════════════════════════════════════════════════════════════════════════
  // MODE: LP Transmitting – burst-send buffered data over BT
  // ══════════════════════════════════════════════════════════════════════════
  if (currentMode == MODE_LP_TRANSMITTING) {
    Serial.println("[LP-TX] Sending burst...");

    for (int s = 0; s < lpSampleCount; s++) {
      // Format: seq,adc0,adc1,...,adc7
      SerialBT.print(s);
      for (int i = 0; i < NUM_SENSORS; i++) {
        SerialBT.print(",");
        SerialBT.print(lpBuffer[s][i]);
      }
      SerialBT.println();

      // Yield periodically to avoid watchdog reset
      if (s % 100 == 0) {
        delay(1);
        // Check for mode-change commands during transmit
        drainCommands();
        if (currentMode != MODE_LP_TRANSMITTING)
          return;
      }
    }

    // Sentinel so receiver knows the burst is done
    SerialBT.println("---END---");
    Serial.println("[LP-TX] Burst complete. Returning to monitoring.");

    currentMode = MODE_LP_MONITORING;
    return;
  }
}
