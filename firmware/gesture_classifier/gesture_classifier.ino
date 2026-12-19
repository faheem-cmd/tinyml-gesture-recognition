// Step 5 firmware: on-device gesture recognition with TensorFlow Lite Micro.
//
// Keeps a rolling 2-second window of accelerometer data, and every 0.25 s
// normalizes it, quantizes it to int8 and runs the model. Detected gestures
// are shown on the RGB LED and printed over USB serial. Raw sensor data never
// leaves the board.
//
// Library notes (see README): TFLite Micro APIs change between versions.
// This sketch targets the current API (MicroInterpreter without an
// ErrorReporter), as shipped in tflite-micro-arduino-examples and its
// Library Manager fork Chirale_TensorFlowLite.

#include <Arduino.h>

#if __has_include(<Chirale_TensorFlowLite.h>)
#include <Chirale_TensorFlowLite.h>
#else
#include <TensorFlowLite.h>
#endif
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "imu.h"
#include "model_data.h"
#include "model_settings.h"

namespace {

// ---- Tuning ----------------------------------------------------------------

// Fixed block of RAM for all intermediate tensors. No malloc, no GC: if this
// is too small, AllocateTensors() fails. The sketch prints how much it used,
// so shrink it to that value plus a little headroom once the model works.
constexpr int kArenaSize = 20 * 1024;

constexpr int kInferenceStride = 25;          // run every 25 new samples (0.25 s)
constexpr float kConfidenceThreshold = 0.70f; // ignore low-confidence predictions
constexpr unsigned long kCooldownMs = 1000;   // one detection per gesture
constexpr bool kVerbose = false;              // print every score, not just detections

constexpr unsigned long kSamplePeriodUs = 1000000UL / kSampleRateHz;

// ---- State -----------------------------------------------------------------

alignas(16) uint8_t tensor_arena[kArenaSize];

float ring[kWindowSize][kNumAxes];  // rolling window of raw readings (g)
int ringHead = 0;                   // next slot to write == oldest sample
int samplesSeen = 0;
int samplesSinceInference = 0;

unsigned long lastSampleUs = 0;
unsigned long lastDetectionMs = 0;
float lastX = 0, lastY = 0, lastZ = 0;

tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

// ---- RGB LED (active low on the Nano 33 BLE) --------------------------------

void setLed(bool r, bool g, bool b) {
  digitalWrite(LEDR, r ? LOW : HIGH);
  digitalWrite(LEDG, g ? LOW : HIGH);
  digitalWrite(LEDB, b ? LOW : HIGH);
}

void showLabel(int index) {
  const char* name = (index >= 0) ? kLabels[index] : "";
  if (strcmp(name, "wave") == 0)        setLed(false, true, false);  // green
  else if (strcmp(name, "punch") == 0)  setLed(true, false, false);  // red
  else if (strcmp(name, "circle") == 0) setLed(false, false, true);  // blue
  else                                  setLed(false, false, false); // off
}

[[noreturn]] void halt(const char* message) {
  Serial.print("ERROR: ");
  Serial.println(message);
  while (true) {  // blink red forever
    setLed(true, false, false);
    delay(200);
    setLed(false, false, false);
    delay(200);
  }
}

// ---- Inference ---------------------------------------------------------------

// Same preprocessing as normalize_window() in python/data_utils.py: subtract
// the per-axis mean, divide by kAccelScaleG, then quantize with the model's
// own input scale and zero-point. Feeding raw floats here is the classic
// "works in Python, nonsense on the chip" bug.
void fillInput() {
  float mean[kNumAxes] = {0};
  for (int i = 0; i < kWindowSize; ++i)
    for (int a = 0; a < kNumAxes; ++a) mean[a] += ring[i][a];
  for (int a = 0; a < kNumAxes; ++a) mean[a] /= kWindowSize;

  const float scale = input->params.scale;
  const int zeroPoint = input->params.zero_point;
  int8_t* dst = input->data.int8;

  for (int i = 0; i < kWindowSize; ++i) {
    const int idx = (ringHead + i) % kWindowSize;  // oldest -> newest
    for (int a = 0; a < kNumAxes; ++a) {
      const float v = (ring[idx][a] - mean[a]) / kAccelScaleG;
      long q = lroundf(v / scale) + zeroPoint;
      if (q < -128) q = -128;
      if (q > 127) q = 127;
      dst[i * kNumAxes + a] = static_cast<int8_t>(q);
    }
  }
}

void runInference() {
  fillInput();

  const unsigned long t0 = micros();
  if (interpreter->Invoke() != kTfLiteOk) {
    Serial.println("Invoke() failed");
    return;
  }
  const unsigned long inferenceUs = micros() - t0;

  // Dequantize: real = scale * (q - zero_point)
  const float outScale = output->params.scale;
  const int outZero = output->params.zero_point;
  int best = 0;
  float bestScore = -1.0f;
  float scores[kNumLabels];
  for (int i = 0; i < kNumLabels; ++i) {
    scores[i] = outScale * (output->data.int8[i] - outZero);
    if (scores[i] > bestScore) {
      bestScore = scores[i];
      best = i;
    }
  }

  if (kVerbose) {
    for (int i = 0; i < kNumLabels; ++i) {
      Serial.print(kLabels[i]);
      Serial.print('=');
      Serial.print(scores[i], 2);
      Serial.print(' ');
    }
    Serial.print("| ");
    Serial.print(inferenceUs / 1000.0f, 1);
    Serial.println(" ms");
  }

  const unsigned long nowMs = millis();
  const bool isGesture = best != kIdleIndex && bestScore >= kConfidenceThreshold;
  if (isGesture && nowMs - lastDetectionMs >= kCooldownMs) {
    lastDetectionMs = nowMs;
    showLabel(best);
    // Only the label leaves the device, never the raw sensor window.
    Serial.print("Detected: ");
    Serial.print(kLabels[best]);
    Serial.print(" (");
    Serial.print(bestScore, 2);
    Serial.print(") in ");
    Serial.print(inferenceUs / 1000.0f, 1);
    Serial.println(" ms");
  } else if (nowMs - lastDetectionMs >= kCooldownMs) {
    showLabel(-1);
  }
}

}  // namespace

void setup() {
  Serial.begin(115200);
  const unsigned long start = millis();
  while (!Serial && millis() - start < 3000) {}  // don't block forever without USB

  pinMode(LEDR, OUTPUT);
  pinMode(LEDG, OUTPUT);
  pinMode(LEDB, OUTPUT);
  showLabel(-1);

  tflite::InitializeTarget();

  if (!imuBegin()) halt("IMU init failed. Check NANO33_BLE_SENSE_REV in imu.h.");

#ifdef MODEL_DATA_PLACEHOLDER
  halt("model_data.h is a placeholder. Train, quantize, then run python/export_c_array.py.");
#endif

  const tflite::Model* model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    halt("Model schema version does not match the TFLite Micro library.");
  }

  // Register only the ops this model uses (python/inspect_model.py lists
  // them). Pulling in every op would waste flash.
  static tflite::MicroMutableOpResolver<8> resolver;
  resolver.AddConv2D();
  resolver.AddMaxPool2D();
  resolver.AddMean();
  resolver.AddFullyConnected();
  resolver.AddSoftmax();
  resolver.AddReshape();
  resolver.AddExpandDims();
  resolver.AddSqueeze();

  static tflite::MicroInterpreter staticInterpreter(model, resolver, tensor_arena,
                                                    kArenaSize);
  interpreter = &staticInterpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    halt("AllocateTensors() failed. Increase kArenaSize.");
  }

  input = interpreter->input(0);
  output = interpreter->output(0);

  if (input->type != kTfLiteInt8 || output->type != kTfLiteInt8) {
    halt("Expected an int8 model. Export gesture_model_int8.tflite.");
  }
  if (input->bytes != static_cast<size_t>(kWindowSize * kNumAxes)) {
    halt("Model input size does not match kWindowSize * kNumAxes.");
  }
  if (output->dims->data[output->dims->size - 1] != kNumLabels) {
    halt("Model output size does not match kNumLabels.");
  }

  Serial.print("Model size: ");
  Serial.print(g_model_len / 1024.0f, 1);
  Serial.println(" KB");
  Serial.print("Tensor arena used: ");
  Serial.print(interpreter->arena_used_bytes() / 1024.0f, 1);
  Serial.print(" KB of ");
  Serial.print(kArenaSize / 1024);
  Serial.println(" KB");
  Serial.println("Ready. Perform a gesture.");

  lastSampleUs = micros();
}

void loop() {
  const unsigned long now = micros();
  if (now - lastSampleUs < kSamplePeriodUs) return;

  lastSampleUs += kSamplePeriodUs;
  if (now - lastSampleUs >= kSamplePeriodUs) lastSampleUs = now;  // fell behind: resync

  imuRead(lastX, lastY, lastZ);  // keeps the previous value if none is ready
  ring[ringHead][0] = lastX;
  ring[ringHead][1] = lastY;
  ring[ringHead][2] = lastZ;
  ringHead = (ringHead + 1) % kWindowSize;

  if (samplesSeen < kWindowSize) {
    ++samplesSeen;
    return;  // wait until the window is full
  }
  if (++samplesSinceInference < kInferenceStride) return;
  samplesSinceInference = 0;

  runInference();
}
