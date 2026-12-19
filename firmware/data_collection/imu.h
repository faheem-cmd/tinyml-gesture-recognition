// Accelerometer wrapper for the Arduino Nano 33 BLE Sense.
//
// The original board uses the LSM9DS1 sensor; Rev2 uses the BMI270/BMM150.
// Both libraries expose the same `IMU` object, so only the include differs.
// Set NANO33_BLE_SENSE_REV to match the board you have (it is printed on the
// underside of Rev2 boards).
//
// This file is duplicated in firmware/gesture_classifier/ because Arduino
// sketches cannot include headers from sibling folders. Keep them in sync.
#pragma once

#ifndef NANO33_BLE_SENSE_REV
#define NANO33_BLE_SENSE_REV 2   // 1 = original (LSM9DS1), 2 = Rev2 (BMI270)
#endif

#if NANO33_BLE_SENSE_REV == 2
#include <Arduino_BMI270_BMM150.h>
#else
#include <Arduino_LSM9DS1.h>
#endif

inline bool imuBegin() { return IMU.begin(); }

// Reads acceleration in g. Returns false if no new reading is ready.
inline bool imuRead(float& x, float& y, float& z) {
  if (!IMU.accelerationAvailable()) return false;
  IMU.readAcceleration(x, y, z);
  return true;
}
