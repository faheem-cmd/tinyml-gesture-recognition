"""Shared settings for the TinyML gesture pipeline.

Everything that must match between the Python side (training) and the
firmware side (inference) lives here. `export_c_array.py` copies these values
into `firmware/gesture_classifier/model_settings.h`, so change them here and
re-export rather than editing the header by hand.
"""

from pathlib import Path

# --- Paths -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "raw"
MODELS_DIR = ROOT / "models"
FIRMWARE_DIR = ROOT / "firmware" / "gesture_classifier"

KERAS_MODEL_PATH = MODELS_DIR / "gesture_model.keras"
FLOAT_TFLITE_PATH = MODELS_DIR / "gesture_model_float.tflite"
INT8_TFLITE_PATH = MODELS_DIR / "gesture_model_int8.tflite"
SPLIT_PATH = MODELS_DIR / "split.npz"  # representative + validation data

# --- Classes ---------------------------------------------------------------
# Order matters: index i in the model output corresponds to LABELS[i].
LABELS = ["wave", "punch", "circle", "idle"]
IDLE_LABEL = "idle"

# --- Signal ----------------------------------------------------------------
SAMPLE_RATE_HZ = 100   # accelerometer samples per second
WINDOW_SIZE = 200      # 2 seconds at 100 Hz
NUM_AXES = 3           # x, y, z

# Preprocessing: each window has its per-axis mean removed (cancels gravity
# and slow drift), then is divided by this constant (in g). The firmware does
# exactly the same thing before quantizing the input.
ACCEL_SCALE_G = 2.0

# --- Training --------------------------------------------------------------
SEED = 42
PARAM_BUDGET = 10_000           # stay under this many parameters
REPRESENTATIVE_SAMPLES = 200    # windows used to calibrate int8 quantization

# --- Device budget (Arduino Nano 33 BLE Sense) -----------------------------
FLASH_BUDGET_KB = 1024
RAM_BUDGET_KB = 256
