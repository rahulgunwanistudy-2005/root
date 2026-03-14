import os
import tempfile

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
import hls4ml

keras = tf.keras

OUT_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(OUT_DIR, exist_ok=True)

tf.random.set_seed(42)


def _hls_config(model):
    return hls4ml.utils.config_from_keras_model(
        model, granularity="name",
        default_precision="fixed<16,6>",
        default_reuse_factor=1
    )


def build_simple_model():
    """Dense → ReLU → Dense: covers Gemm + Relu."""
    inp = keras.Input(shape=(16,), name="x_input")
    x   = keras.layers.Dense(32, use_bias=True, name="dense1")(inp)
    x   = keras.layers.Activation("relu", name="relu1")(x)
    out = keras.layers.Dense(8, use_bias=True, name="dense2")(x)
    return keras.Model(inp, out, name="simple_model")


def build_multiop_model():
    """
    Covers all 5 operators required by Exercise 5:
      Dense      → Gemm
      relu       → Relu
      elu        → Elu
      Reshape    → Reshape
      Concatenate → Concat
    """
    inp = keras.Input(shape=(16,), name="x_input")
    x   = keras.layers.Dense(32, use_bias=True, name="dense1")(inp)
    x   = keras.layers.Activation("relu", name="relu1")(x)
    x   = keras.layers.Dense(16, use_bias=True, name="dense2")(x)
    x   = keras.layers.Activation("elu",  name="elu1")(x)
    x   = keras.layers.Reshape((4, 4),    name="reshape1")(x)
    x   = keras.layers.Flatten(           name="flatten1")(x)
    x1  = keras.layers.Dense(8, use_bias=True, name="branch1")(x)
    x2  = keras.layers.Dense(8, use_bias=True, name="branch2")(x)
    out = keras.layers.Concatenate(       name="concat1")([x1, x2])
    return keras.Model(inp, out, name="multiop_model")


def save_model_and_hls(model, name, tmp_base):
    """Save Keras model as .h5 and hls4ml model as .fml."""
    keras_path = os.path.join(OUT_DIR, f"{name}.h5")
    model.save(keras_path)
    print(f"  Saved Keras model : {keras_path}")

    hls_model = hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=_hls_config(model),
        output_dir=os.path.join(tmp_base, name),
        backend="Vivado",
    )
    fml_path = os.path.join(OUT_DIR, f"{name}.fml")
    hls_model.save(fml_path)
    print(f"  Saved hls4ml model: {fml_path}")


if __name__ == "__main__":
    print("Generating test models …\n")
    with tempfile.TemporaryDirectory() as tmp:
        save_model_and_hls(build_simple_model(),  "keras_simple",  tmp)
        save_model_and_hls(build_multiop_model(), "keras_multiop", tmp)
    print("\nAll models saved.")