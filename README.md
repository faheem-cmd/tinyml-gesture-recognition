# TinyML Gesture Recognition on 256 KB of RAM

Recognize **wave**, **punch** and **circle** gestures (plus **idle**) using the
accelerometer on an Arduino Nano 33 BLE Sense. Inference runs entirely on the
chip: no cloud, no operating system, no network. Raw sensor data never leaves
the device.

```
collect data ──► train tiny CNN ──► quantize to int8 ──► export C array ──► run on chip
   (board+PC)        (PC)               (PC)                 (PC)            (board)
       ▲                                  │                                    │
       └──── accuracy low / fails on a new person: collect more varied data ◄──┘
```

## Project layout

```
tinyml-gesture-recognition/
├── firmware/
│   ├── data_collection/        Step 1: stream accelerometer data over USB
│   │   ├── data_collection.ino
│   │   └── imu.h               sensor wrapper (Rev1 / Rev2 boards)
│   └── gesture_classifier/     Step 5: on-device inference
│       ├── gesture_classifier.ino
│       ├── imu.h
│       ├── model_data.h        generated: the model as a byte array
│       └── model_settings.h    generated: labels + preprocessing constants
├── python/
│   ├── config.py               single source of truth for labels, window size, paths
│   ├── data_utils.py           loading, normalization, subject split, augmentation
│   ├── collect_data.py         Step 1: record labelled CSVs from the board
│   ├── train.py                Step 2: train the 1D-CNN (<10k parameters)
│   ├── quantize.py             Step 3: float32 → int8 TFLite + accuracy comparison
│   ├── inspect_model.py        list ops to register in the firmware
│   └── export_c_array.py       Step 4: .tflite → model_data.h (pure-Python `xxd -i`)
├── data/raw/<label>/           recordings (git-ignored)
├── models/                     trained/converted models (git-ignored)
└── requirements.txt
```

## Requirements

**Hardware**
- Arduino Nano 33 BLE Sense (Rev1 or Rev2), USB cable.
- Budget alternative: Raspberry Pi Pico + MPU6050. The Python side is the same;
  `imu.h` must be rewritten for the MPU6050 and the LED code adapted.

**Python** (3.10–3.12): `pip install -r requirements.txt`

**Arduino IDE / arduino-cli**
- Board package: *Arduino Mbed OS Nano Boards*
- IMU library, depending on your board revision:
  - Rev2: `Arduino_BMI270_BMM150` (default in `imu.h`)
  - Rev1: `Arduino_LSM9DS1`, and set `NANO33_BLE_SENSE_REV 1` in both `imu.h` files
- TensorFlow Lite Micro: `Chirale_TensorFlowLite` from the Library Manager, or
  the `tflite-micro-arduino-examples` library installed from its GitHub ZIP.
  The sketch picks up either. APIs change between versions; if it doesn't
  compile, compare against the hello_world example bundled with your library.

## Usage

### 1. Collect data

Upload `firmware/data_collection` to the board, close the Serial Monitor, then:

```bash
python python/collect_data.py --list-ports
python python/collect_data.py --port COM5 --label wave   --subject P01 --count 30
python python/collect_data.py --port COM5 --label punch  --subject P01 --count 30
python python/collect_data.py --port COM5 --label circle --subject P01 --count 30
python python/collect_data.py --port COM5 --label idle   --subject P01 --count 30
```

Each recording is 2 s (200 samples at 100 Hz). Vary everything: fast/slow,
large/small, left/right hand, sitting/standing. For **idle**, record holding
still *and* ordinary non-gesture movement (picking up a cup, typing). Record
several people with pseudonymous ids (`P01`, `P02`, ...), never real names.

### 2. Train

```bash
python python/train.py                       # stratified random split
python python/train.py --val-subjects P03    # validate on a person not in training
```

The second form is the honest test: it shows whether the model generalizes to
someone new before you find out on the hardware.

### 3. Quantize

```bash
python python/quantize.py
```

Produces `models/gesture_model_float.tflite` and `models/gesture_model_int8.tflite`
and prints the size and accuracy of each. Int8 uses
`real_value ≈ scale × (int8_value − zero_point)`, calibrated on a representative
sample of training windows.

### 4. Export to C

```bash
python python/inspect_model.py   # ops to register; compare with the .ino
python python/export_c_array.py  # writes model_data.h and model_settings.h
```

### 5. Run on the chip

Upload `firmware/gesture_classifier`, open the Serial Monitor at 115200 baud and
perform gestures. The startup log prints the model size and the tensor arena
actually used; each detection prints the label, confidence and inference time.

| LED   | Gesture |
|-------|---------|
| Green | wave    |
| Red   | punch   |
| Blue  | circle  |
| Off   | idle / low confidence |
| Blinking red | startup error (see Serial Monitor) |

Tuning constants are at the top of `gesture_classifier.ino`: `kArenaSize`,
`kConfidenceThreshold`, `kInferenceStride`, `kCooldownMs`, `kVerbose`.

## Results

Fill this in from the script output and the board's serial log.

| Metric | Result |
|---|---|
| Parameters | |
| Validation accuracy (float32) | |
| Validation accuracy (int8) | |
| Model size, float32 → int8 | |
| Tensor arena used | |
| Inference time | |
| Accuracy on the chip | |
| Power draw (USB power meter) | |

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `AllocateTensors() failed` | Arena too small: raise `kArenaSize`. Once working, lower it to the "arena used" value plus headroom. |
| High accuracy on you, poor on others | Overfitting to one person. Record more people, then train with `--val-subjects` and more `--augment-copies`. |
| Works in Python, nonsense on the chip | Input not preprocessed/quantized like training. `fillInput()` must match `normalize_window()`; don't change one without the other. |
| Jittery or drifting predictions | Sensor noise/orientation. Per-window mean removal handles most of it; raise `kConfidenceThreshold` or `kCooldownMs`. |
| Flash filling up | Register only the ops `inspect_model.py` lists. |
| `Didn't find op for builtin opcode` | The model uses an op not registered in the resolver; add it and increase the resolver's template count. |
| `IMU init failed` | Wrong `NANO33_BLE_SENSE_REV` for your board. |

## Security and privacy notes

- **Data stays local.** Only the detected label is printed; the raw window is
  never transmitted.
- **Recordings are personal data.** `data/raw` is git-ignored; use pseudonymous
  subject ids and collect only what you need.
- **The model is an asset.** For a shipped device, enable the nRF52840's flash
  read-back protection (APPROTECT) so the firmware and model can't be dumped
  over the debug port.
- **Outputs can leak.** If you add Bluetooth, send the minimum (a label) and
  use BLE pairing with encryption.
- **Updates need trust.** Any over-the-air model update should be signed and
  verified before it is loaded.

## Next steps

- Send detections to a phone over encrypted BLE.
- Keyword spotting ("yes"/"no") with the on-board microphone.
- Vibration anomaly detection for motors.
- Federated learning / differential privacy for training.
- Compare this manual pipeline with Edge Impulse.
