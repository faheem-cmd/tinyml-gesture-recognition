"""Step 3: convert the Keras model to TensorFlow Lite, float32 and int8.

Prints the size/accuracy comparison table from the article:

    |           | Float32 | Int8 |
    | Size      |  A KB   | B KB |
    | Accuracy  |  C %    | D %  |

Example:
    python python/quantize.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorflow as tf

from config import (FLASH_BUDGET_KB, FLOAT_TFLITE_PATH, INT8_TFLITE_PATH,
                    KERAS_MODEL_PATH, NUM_AXES, SPLIT_PATH, WINDOW_SIZE)


def make_converter(model: tf.keras.Model) -> tf.lite.TFLiteConverter:
    """Build a converter with a fixed (1, 200, 3) input.

    A fixed batch size of 1 avoids dynamic shapes, which TFLite Micro does not
    handle, and going through a concrete function works with both Keras 2
    and Keras 3.
    """
    @tf.function(input_signature=[
        tf.TensorSpec([1, WINDOW_SIZE, NUM_AXES], tf.float32)])
    def serve(x):
        return model(x, training=False)

    return tf.lite.TFLiteConverter.from_concrete_functions(
        [serve.get_concrete_function()], model)


def convert_float(model) -> bytes:
    return make_converter(model).convert()


def convert_int8(model, x_rep: np.ndarray) -> bytes:
    def representative_data_gen():
        for sample in x_rep:
            yield [sample[None, ...].astype("float32")]

    converter = make_converter(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_data_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    return converter.convert()


def evaluate_tflite(model_path: Path, x: np.ndarray, y: np.ndarray) -> float:
    """Accuracy of a .tflite model, quantizing inputs if the model expects int8."""
    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]

    correct = 0
    for sample, label in zip(x, y):
        data = sample[None, ...].astype(np.float32)
        if inp["dtype"] == np.int8:
            # real_value = scale * (int8_value - zero_point), so invert it.
            scale, zero_point = inp["quantization"]
            data = np.clip(np.round(data / scale + zero_point), -128, 127).astype(np.int8)
        interpreter.set_tensor(inp["index"], data)
        interpreter.invoke()
        scores = interpreter.get_tensor(out["index"])[0]
        correct += int(np.argmax(scores) == label)
    return correct / len(y)


def main() -> None:
    if not KERAS_MODEL_PATH.exists() or not SPLIT_PATH.exists():
        raise SystemExit("Run python/train.py first.")

    model = tf.keras.models.load_model(KERAS_MODEL_PATH)
    split = np.load(SPLIT_PATH)
    x_rep, x_val, y_val = split["x_rep"], split["x_val"], split["y_val"]

    float_bytes = convert_float(model)
    FLOAT_TFLITE_PATH.write_bytes(float_bytes)

    int8_bytes = convert_int8(model, x_rep)
    INT8_TFLITE_PATH.write_bytes(int8_bytes)

    float_acc = evaluate_tflite(FLOAT_TFLITE_PATH, x_val, y_val)
    int8_acc = evaluate_tflite(INT8_TFLITE_PATH, x_val, y_val)

    inp = tf.lite.Interpreter(model_path=str(INT8_TFLITE_PATH)).get_input_details()[0]
    scale, zero_point = inp["quantization"]

    print()
    print(f"| {'':<11}| {'Float32':>10} | {'Int8':>10} |")
    print(f"|{'-' * 12}|{'-' * 12}|{'-' * 12}|")
    print(f"| {'Model size':<11}| {len(float_bytes) / 1024:>7.1f} KB | "
          f"{len(int8_bytes) / 1024:>7.1f} KB |")
    print(f"| {'Accuracy':<11}| {float_acc * 100:>9.1f}% | {int8_acc * 100:>9.1f}% |")
    print()
    print(f"Int8 input quantization: scale={scale:.6f}, zero_point={zero_point}")
    print("(The firmware reads these from the model at runtime.)")

    if len(int8_bytes) / 1024 > FLASH_BUDGET_KB / 4:
        print("WARNING: model uses more than a quarter of the flash budget.")
    if float_acc - int8_acc > 0.05:
        print("WARNING: int8 accuracy dropped by more than 5 points. Check that "
              "the representative data covers all classes.")

    print(f"\nSaved {FLOAT_TFLITE_PATH}\nSaved {INT8_TFLITE_PATH}")
    print("Next: python python/inspect_model.py  then  python python/export_c_array.py")


if __name__ == "__main__":
    main()
