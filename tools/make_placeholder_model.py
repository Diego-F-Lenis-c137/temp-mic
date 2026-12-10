"""Build a tiny placeholder INT8 model with YAMNet's input/output shapes.

The firmware in ../src expects a model with a 1x96x64 int8 log-mel input and a
1x521 int8 score output. YAMNet's real .tflite (built with
model/esp32-yamnet/tools/convert.py) drops straight in with the same shapes.

This placeholder is intentionally untrained: it just lets the firmware boot,
run the front-end and inference, and answer /status before the real model is
available. Run it with the TensorFlow venv from model/esp32-yamnet:

    ../model/esp32-yamnet/.venv/bin/python tools/make_placeholder_model.py

    --zero    zero weights instead of small random ones (constant output)
"""
import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "model" / "model.tflite"

IN_FRAMES = 96
IN_MELS = 64
NCLASS = 521


def build_model(zero: bool) -> tf.keras.Model:
    inp = tf.keras.Input(shape=(IN_FRAMES, IN_MELS), batch_size=1, name="log_mel")
    x = tf.keras.layers.GlobalAveragePooling1D()(inp)
    x = tf.keras.layers.Dense(NCLASS, name="scores")(x)
    x = tf.keras.layers.Activation("sigmoid")(x)
    model = tf.keras.Model(inp, x)

    rng = np.random.default_rng(0)
    for weight in model.weights:
        if zero:
            weight.assign(tf.zeros_like(weight))
        else:
            weight.assign(rng.normal(0.0, 0.02, weight.shape).astype(np.float32))
    return model


def representative_data():
    rng = np.random.default_rng(1)
    for _ in range(64):
        yield [rng.normal(0.0, 0.5, (1, IN_FRAMES, IN_MELS)).astype(np.float32)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zero", action="store_true", help="all weights zero (constant output)")
    args = ap.parse_args()

    model = build_model(args.zero)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_data
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    data = converter.convert()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(data)

    interp = tf.lite.Interpreter(model_content=data)
    interp.allocate_tensors()
    i = interp.get_input_details()[0]
    o = interp.get_output_details()[0]
    print(f"wrote {OUT} ({len(data)} bytes)")
    print(f"input : shape={i['shape'].tolist()} dtype={i['dtype'].__name__} "
          f"scale={i['quantization'][0]:.6f} zero_point={i['quantization'][1]}")
    print(f"output: shape={o['shape'].tolist()} dtype={o['dtype'].__name__} "
          f"scale={o['quantization'][0]:.6f} zero_point={o['quantization'][1]}")


if __name__ == "__main__":
    main()
