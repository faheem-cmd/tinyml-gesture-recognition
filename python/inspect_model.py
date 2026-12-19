"""List the TFLite operations the int8 model uses.

Registering only these ops in the firmware (MicroMutableOpResolver) instead
of every op keeps flash usage down. Compare the output with the Add...()
calls in firmware/gesture_classifier/gesture_classifier.ino.

Example:
    python python/inspect_model.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import tensorflow as tf

from config import INT8_TFLITE_PATH

# TFLite op name -> MicroMutableOpResolver method
RESOLVER_METHODS = {
    "CONV_2D": "AddConv2D",
    "DEPTHWISE_CONV_2D": "AddDepthwiseConv2D",
    "MAX_POOL_2D": "AddMaxPool2D",
    "AVERAGE_POOL_2D": "AddAveragePool2D",
    "MEAN": "AddMean",
    "FULLY_CONNECTED": "AddFullyConnected",
    "SOFTMAX": "AddSoftmax",
    "RESHAPE": "AddReshape",
    "EXPAND_DIMS": "AddExpandDims",
    "SQUEEZE": "AddSqueeze",
    "QUANTIZE": "AddQuantize",
    "DEQUANTIZE": "AddDequantize",
    "RELU": "AddRelu",
}


def model_ops(path: Path) -> list[str]:
    interpreter = tf.lite.Interpreter(model_path=str(path))
    # _get_ops_details is private but has been stable across TF 2.x releases.
    ops = {op["op_name"] for op in interpreter._get_ops_details()}
    return sorted(ops)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=INT8_TFLITE_PATH)
    args = p.parse_args()
    if not args.model.exists():
        raise SystemExit(f"{args.model} not found. Run python/quantize.py first.")

    ops = model_ops(args.model)
    print(f"Ops used by {args.model.name}: {', '.join(ops)}\n")
    print(f"static tflite::MicroMutableOpResolver<{len(ops)}> resolver;")
    for op in ops:
        method = RESOLVER_METHODS.get(op)
        if method:
            print(f"resolver.{method}();")
        else:
            print(f"// TODO: find the resolver method for {op}")


if __name__ == "__main__":
    main()
