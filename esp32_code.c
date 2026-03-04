#include "BluetoothSerial.h"
#include <string.h>

BluetoothSerial SerialBT;

const int NUM_SENSORS = 8;
const int fsrPins[NUM_SENSORS] = {
  32, 33, 34, 35, 36, 39, 25, 26
};

// ── Output pins for haptic/vibration/LED feedback ──
const int PIN_LEFT  = 15;
const int PIN_RIGHT = 15;   // use a different GPIO if you only have one output

const char* BT_DEVICE_NAME = "GaitSense ESP32 4";

#define CMD_BUF_SIZE 32
static char cmdBuffer[CMD_BUF_SIZE];
static int cmdLen = 0;

void handleCommand(const char* cmd) {
  if (strcmp(cmd, "L1") == 0) digitalWrite(PIN_LEFT,  HIGH);
  else if (strcmp(cmd, "L0") == 0) digitalWrite(PIN_LEFT,  LOW);
  else if (strcmp(cmd, "R1") == 0) digitalWrite(PIN_RIGHT, HIGH);
  else if (strcmp(cmd, "R0") == 0) digitalWrite(PIN_RIGHT, LOW);
}

bool btRestart() {
  SerialBT.end();
  delay(500);
  if (!SerialBT.begin(BT_DEVICE_NAME)) {
    Serial.println("BT restart failed");
    return false;
  }
  Serial.println("BT restarted - discoverable again");
  return true;
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_LEFT,  OUTPUT);
  pinMode(PIN_RIGHT, OUTPUT);
  digitalWrite(PIN_LEFT,  LOW);
  digitalWrite(PIN_RIGHT, LOW);

  if (!SerialBT.begin(BT_DEVICE_NAME)) {
    Serial.println("Bluetooth failed to start");
    while (1);
  }
  Serial.print("Bluetooth started. Pair with ");
  Serial.println(BT_DEVICE_NAME);
}

void loop() {
  bool connected = SerialBT.hasClient();

  // ── On disconnect: restart BT stack so device is discoverable without "forget" ──
  static bool was_connected = false;
  if (was_connected && !connected) {
    cmdLen = 0;
    btRestart();
    was_connected = false;
    return;
  }
  was_connected = connected;

  if (!connected) {
    delay(200);
    return;
  }

  // ── 1. NON-BLOCKING: drain any incoming BT commands (fixed buffer, no heap growth) ──
  while (SerialBT.available()) {
    char c = (char)SerialBT.read();
    if (c == '\n' || c == '\r') {
      cmdBuffer[cmdLen] = '\0';
      if (cmdLen > 0) handleCommand(cmdBuffer);
      cmdLen = 0;
    } else if (cmdLen < CMD_BUF_SIZE - 1) {
      cmdBuffer[cmdLen++] = c;
    }
  }

  // ── 2. Send sensor data only when client is connected (avoids hang on disconnect) ──
  for (int i = 0; i < NUM_SENSORS; i++) {
    int val = analogRead(fsrPins[i]);
    SerialBT.print(val);
    Serial.print(val);
    if (i < NUM_SENSORS - 1) {
      SerialBT.print(",");
      Serial.print(",");
    }
  }
  SerialBT.println();
  Serial.println();

  delay(0);
}