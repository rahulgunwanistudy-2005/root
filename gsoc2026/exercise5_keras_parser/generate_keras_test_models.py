"""
generate_keras_test_models.py
=============================
Creates small Keras models (.h5 files) containing the three bonus layer types:
  • GRU
  • LSTM
  • Conv2DTranspose

Run:
    python generate_keras_test_models.py

Output:
    models/keras_gru_model.h5
    models/keras_lstm_model.h5
    models/keras_conv2dtranspose_model.h5
"""

import os
import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
from tensorflow import keras

OUT_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(OUT_DIR, exist_ok=True)

tf.random.set_seed(42)


def build_gru_model(seq_len=20, input_dim=10, units=32, n_classes=5):
    inp = keras.Input(shape=(seq_len, input_dim), name="input")
    x   = keras.layers.GRU(units, return_sequences=False,
                            reset_after=True, name="gru")(inp)
    out = keras.layers.Dense(n_classes, activation="softmax", name="output")(x)
    model = keras.Model(inputs=inp, outputs=out, name="gru_model")
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
    return model


def build_lstm_model(seq_len=20, input_dim=10, units=32, n_classes=5):
    inp = keras.Input(shape=(seq_len, input_dim), name="input")
    x   = keras.layers.LSTM(units, return_sequences=False, name="lstm")(inp)
    out = keras.layers.Dense(n_classes, activation="softmax", name="output")(x)
    model = keras.Model(inputs=inp, outputs=out, name="lstm_model")
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
    return model


def build_conv2dtranspose_model(img_h=14, img_w=14, channels=1, filters=16):
    """Simple encoder-decoder with Conv2DTranspose for up-sampling."""
    inp = keras.Input(shape=(img_h, img_w, channels), name="input")
    x   = keras.layers.Conv2D(filters, 3, padding="same",
                              activation="relu", name="enc_conv")(inp)
    x   = keras.layers.MaxPooling2D(2, name="enc_pool")(x)
    x   = keras.layers.Conv2DTranspose(channels, 3, strides=2,
                                       padding="same", activation="sigmoid",
                                       name="conv2d_transpose")(x)
    model = keras.Model(inputs=inp, outputs=x, name="conv2dtranspose_model")
    model.compile(optimizer="adam", loss="mse")
    return model


def dummy_train_and_save(model, filepath, dummy_x, dummy_y):
    model.fit(dummy_x, dummy_y, epochs=1, verbose=0)
    model.save(filepath)
    print(f"  Saved: {filepath}")


if __name__ == "__main__":
    print("Generating Keras test models …\n")

    x_seq = np.random.randn(8, 20, 10).astype("float32")
    y_cls = np.random.randint(0, 5, 8).astype("int32")
    x_img = np.random.randn(4, 14, 14, 1).astype("float32")
    y_img = np.random.randn(4, 14, 14, 1).astype("float32")

    dummy_train_and_save(build_gru_model(),
                         os.path.join(OUT_DIR, "keras_gru_model.h5"),
                         x_seq, y_cls)
    dummy_train_and_save(build_lstm_model(),
                         os.path.join(OUT_DIR, "keras_lstm_model.h5"),
                         x_seq, y_cls)
    dummy_train_and_save(build_conv2dtranspose_model(),
                         os.path.join(OUT_DIR, "keras_conv2dtranspose_model.h5"),
                         x_img, y_img)

    print("\nAll Keras models saved.")