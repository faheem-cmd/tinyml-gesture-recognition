// Step 1 firmware: stream accelerometer readings over USB serial.
//
// Prints one "ax,ay,az" line (in g) every 10 ms (100 Hz). Record them with
// python/collect_data.py. Nothing is stored or transmitted anywhere else.

#include "imu.h"

constexpr unsigned long kBaudRate = 115200;
constexpr unsigned long kSampleRateHz = 100;   // must match python/config.py
constexpr unsigned long kSamplePeriodUs = 1000000UL / kSampleRateHz;

unsigned long lastSampleUs = 0;
float ax = 0, ay = 0, az = 0;

void setup() {
  Serial.begin(kBaudRate);
  while (!Serial) {}  // wait for the host to open the port

  if (!imuBegin()) {
    Serial.println("ERROR: IMU init failed. Check NANO33_BLE_SENSE_REV in imu.h.");
    while (true) {}
  }
  lastSampleUs = micros();
}

void loop() {
  const unsigned long now = micros();
  if (now - lastSampleUs < kSamplePeriodUs) return;

  lastSampleUs += kSamplePeriodUs;
  if (now - lastSampleUs >= kSamplePeriodUs) lastSampleUs = now;  // fell behind: resync

  // If the sensor has no fresh value yet, repeat the last one so the stream
  // stays at a steady 100 Hz.
  imuRead(ax, ay, az);

  Serial.print(ax, 4);
  Serial.print(',');
  Serial.print(ay, 4);
  Serial.print(',');
  Serial.println(az, 4);
}
