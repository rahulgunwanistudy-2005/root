"""
test_keras_parser.py
====================
GSoC 2026 - CERN-HSF / ROOT TMVA SOFIE
Comprehensive test suite for Exercise 5 Keras parser extensions.

Test categories:
  1. Unit tests  - each parse_keras_XYZ() function in isolation
  2. ONNX        - verify weight reordering/transposition is correct
  3. Integration - parse_keras_model() on full Keras models
  4. Round-trip  - save .h5 → load → parse → verify numeric values preserved

Run:
    pytest tests/test_keras_parser.py -v

Author: Rahul Gunwani (GSoC 2026 candidate)
"""

import os
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

tf = pytest.importorskip("tensorflow", reason="TensorFlow not installed")
keras = tf.keras

from exercise5_keras_parser.keras_parser_extensions import (
    _keras_conv2dt_kernel_to_onnx,
    _reorder_keras_lstm_bias_to_onnx,
    _reorder_keras_lstm_to_onnx,
    export_to_json,
    parse_keras_conv2dtranspose,
    parse_keras_gru,
    parse_keras_layer,
    parse_keras_lstm,
    parse_keras_model,
    summarise_keras_layers,
)


# Fixtures
@pytest.fixture(scope="module")
def gru_layer():
    layer = keras.layers.GRU(32, reset_after=True, name="test_gru")
    layer(tf.zeros([1, 10, 8]))
    return layer

@pytest.fixture(scope="module")
def gru_no_reset_after():
    layer = keras.layers.GRU(16, reset_after=False, name="gru_no_ra")
    layer(tf.zeros([1, 5, 4]))
    return layer

@pytest.fixture(scope="module")
def lstm_layer():
    layer = keras.layers.LSTM(32, name="test_lstm")
    layer(tf.zeros([1, 10, 8]))
    return layer

@pytest.fixture(scope="module")
def lstm_return_seq():
    layer = keras.layers.LSTM(16, return_sequences=True, name="lstm_seq")
    layer(tf.zeros([1, 5, 4]))
    return layer

@pytest.fixture(scope="module")
def conv2dt_layer():
    layer = keras.layers.Conv2DTranspose(
        filters=16, kernel_size=(3, 3), strides=(2, 2),
        padding="same", name="test_conv2dt"
    )
    layer(tf.zeros([1, 14, 14, 8]))
    return layer

@pytest.fixture(scope="module")
def conv2dt_valid():
    layer = keras.layers.Conv2DTranspose(
        filters=8, kernel_size=(2, 2), strides=(2, 2),
        padding="valid", name="conv2dt_valid"
    )
    layer(tf.zeros([1, 7, 7, 4]))
    return layer


# Unit tests – GRU
class TestKerasGRU:
    def test_type(self, gru_layer):
        assert parse_keras_gru(gru_layer)["type"] == "GRU"

    def test_units(self, gru_layer):
        assert parse_keras_gru(gru_layer)["units"] == 32

    def test_keras_gate_order(self, gru_layer):
        assert parse_keras_gru(gru_layer)["gate_order_keras"] == ["update", "reset", "new"]

    def test_onnx_gate_order(self, gru_layer):
        assert parse_keras_gru(gru_layer)["gate_order_onnx"] == ["update", "reset", "hidden"]

    def test_kernel_shape(self, gru_layer):
        ks = parse_keras_gru(gru_layer)["kernel_shape"]
        assert ks[0] == 8 and ks[1] == 3*32

    def test_rec_kernel_shape(self, gru_layer):
        assert parse_keras_gru(gru_layer)["rec_kernel_shape"] == [32, 96]

    def test_bias_present_reset_after_true(self, gru_layer):
        info = parse_keras_gru(gru_layer)
        assert info["bias"] is not None and info["recurrent_bias"] is not None

    def test_bias_single_vector_reset_after_false(self, gru_no_reset_after):
        info = parse_keras_gru(gru_no_reset_after)
        assert info["bias"] is not None and info["recurrent_bias"] is None

    def test_no_bias(self):
        layer = keras.layers.GRU(8, use_bias=False, name="gru_nb")
        layer(tf.zeros([1, 3, 4]))
        info = parse_keras_gru(layer)
        assert info["bias"] is None and info["recurrent_bias"] is None

    def test_onnx_W_shape(self, gru_layer):
        assert np.array(parse_keras_gru(gru_layer)["onnx_W"]).shape == (1, 3*32, 8)

    def test_onnx_R_shape(self, gru_layer):
        assert np.array(parse_keras_gru(gru_layer)["onnx_R"]).shape == (1, 3*32, 32)

    def test_onnx_B_shape(self, gru_layer):
        assert np.array(parse_keras_gru(gru_layer)["onnx_B"]).shape == (1, 6*32)

    def test_onnx_op(self, gru_layer):
        assert parse_keras_gru(gru_layer)["onnx_op"] == "GRU"

    def test_onnx_linear_before_reset_true(self, gru_layer):
        assert parse_keras_gru(gru_layer)["onnx_linear_before_reset"] == 1

    def test_onnx_linear_before_reset_false(self, gru_no_reset_after):
        assert parse_keras_gru(gru_no_reset_after)["onnx_linear_before_reset"] == 0


# Unit tests – LSTM
class TestKerasLSTM:
    def test_type(self, lstm_layer):
        assert parse_keras_lstm(lstm_layer)["type"] == "LSTM"

    def test_units(self, lstm_layer):
        assert parse_keras_lstm(lstm_layer)["units"] == 32

    def test_keras_gate_order(self, lstm_layer):
        assert parse_keras_lstm(lstm_layer)["gate_order_keras"] == ["input", "forget", "cell", "output"]

    def test_onnx_gate_order(self, lstm_layer):
        assert parse_keras_lstm(lstm_layer)["gate_order_onnx"] == ["input", "output", "forget", "cell"]

    def test_kernel_shape(self, lstm_layer):
        assert parse_keras_lstm(lstm_layer)["kernel_shape"] == [8, 4*32]

    def test_rec_kernel_shape(self, lstm_layer):
        assert parse_keras_lstm(lstm_layer)["rec_kernel_shape"] == [32, 4*32]

    def test_bias_shape(self, lstm_layer):
        assert len(parse_keras_lstm(lstm_layer)["bias"]) == 4 * 32

    def test_no_bias(self):
        layer = keras.layers.LSTM(8, use_bias=False, name="lstm_nb")
        layer(tf.zeros([1, 3, 4]))
        info = parse_keras_lstm(layer)
        assert info["bias"] is None and info["bias_onnx"] is None

    def test_unit_forget_bias_default_true(self, lstm_layer):
        assert parse_keras_lstm(lstm_layer)["unit_forget_bias"] is True

    def test_return_sequences(self, lstm_return_seq):
        assert parse_keras_lstm(lstm_return_seq)["return_sequences"] is True

    def test_onnx_kernel_same_values_diff_order(self, lstm_layer):
        """kernel_onnx should contain the same values as kernel, just reordered."""
        info   = parse_keras_lstm(lstm_layer)
        k      = np.array(info["kernel"]).flatten()
        k_onnx = np.array(info["kernel_onnx"]).flatten()
        assert np.allclose(sorted(k), sorted(k_onnx), atol=1e-6)

    def test_onnx_W_shape(self, lstm_layer):
        assert np.array(parse_keras_lstm(lstm_layer)["onnx_W"]).shape == (1, 4*32, 8)

    def test_onnx_R_shape(self, lstm_layer):
        assert np.array(parse_keras_lstm(lstm_layer)["onnx_R"]).shape == (1, 4*32, 32)

    def test_onnx_B_shape(self, lstm_layer):
        assert np.array(parse_keras_lstm(lstm_layer)["onnx_B"]).shape == (1, 8*32)

    def test_onnx_op(self, lstm_layer):
        assert parse_keras_lstm(lstm_layer)["onnx_op"] == "LSTM"


# ONNX reordering correctness – LSTM
class TestLSTMONNXReordering:
    def test_reorder_correct_column_positions(self):
        """
        Keras [i,f,c,o] → ONNX [i,o,f,c]:
            col block 0 (i) stays at 0
            col block 1 (f) moves to 2
            col block 2 (c) moves to 3
            col block 3 (o) moves to 1
        """
        U = 4
        w = np.zeros((2, 4*U), dtype=np.float32)
        w[:, 0*U:1*U] = 1.0
        w[:, 1*U:2*U] = 2.0
        w[:, 2*U:3*U] = 3.0
        w[:, 3*U:4*U] = 4.0
        w_onnx = _reorder_keras_lstm_to_onnx(w, U)
        assert np.all(w_onnx[:, 0*U:1*U] == 1.0), "i should stay at pos 0"
        assert np.all(w_onnx[:, 1*U:2*U] == 4.0), "o should move to pos 1"
        assert np.all(w_onnx[:, 2*U:3*U] == 2.0), "f should move to pos 2"
        assert np.all(w_onnx[:, 3*U:4*U] == 3.0), "c should move to pos 3"

    def test_bias_reorder_correct(self):
        U = 4
        b = np.array([1.]*U + [2.]*U + [3.]*U + [4.]*U, dtype=np.float32)
        b_onnx = _reorder_keras_lstm_bias_to_onnx(b, U)
        assert np.all(b_onnx[0*U:1*U] == 1.0)
        assert np.all(b_onnx[1*U:2*U] == 4.0)
        assert np.all(b_onnx[2*U:3*U] == 2.0)
        assert np.all(b_onnx[3*U:4*U] == 3.0)

    def test_reorder_preserves_all_values(self):
        U = 8
        w = np.random.randn(16, 4*U).astype(np.float32)
        w_onnx = _reorder_keras_lstm_to_onnx(w, U)
        assert np.allclose(sorted(w.flatten()), sorted(w_onnx.flatten()))


# Unit tests – Conv2DTranspose
class TestKerasConv2DTranspose:
    def test_type(self, conv2dt_layer):
        assert parse_keras_conv2dtranspose(conv2dt_layer)["type"] == "Conv2DTranspose"

    def test_filters(self, conv2dt_layer):
        assert parse_keras_conv2dtranspose(conv2dt_layer)["filters"] == 16

    def test_kernel_size(self, conv2dt_layer):
        assert parse_keras_conv2dtranspose(conv2dt_layer)["kernel_size"] == [3, 3]

    def test_strides(self, conv2dt_layer):
        assert parse_keras_conv2dtranspose(conv2dt_layer)["strides"] == [2, 2]

    def test_padding_same(self, conv2dt_layer):
        info = parse_keras_conv2dtranspose(conv2dt_layer)
        assert info["padding"] == "same" and info["onnx_auto_pad"] == "SAME_UPPER"

    def test_padding_valid(self, conv2dt_valid):
        info = parse_keras_conv2dtranspose(conv2dt_valid)
        assert info["padding"] == "valid" and info["onnx_auto_pad"] == "NOTSET"

    def test_keras_kernel_shape(self, conv2dt_layer):
        """Keras Conv2DTranspose kernel: [kH, kW, out_ch, in_ch]"""
        assert parse_keras_conv2dtranspose(conv2dt_layer)["kernel_shape"] == [3, 3, 16, 8]

    def test_onnx_kernel_shape(self, conv2dt_layer):
        """ONNX ConvTranspose kernel: [in_ch, out_ch, kH, kW]"""
        assert parse_keras_conv2dtranspose(conv2dt_layer)["kernel_onnx_shape"] == [8, 16, 3, 3]

    def test_kernel_transposition_correct(self, conv2dt_layer):
        """Applying the inverse transposition should recover the original Keras kernel."""
        info        = parse_keras_conv2dtranspose(conv2dt_layer)
        k_keras     = np.array(info["kernel"])
        k_recovered = np.array(info["kernel_onnx"]).transpose(2, 3, 1, 0)
        assert np.allclose(k_keras, k_recovered, atol=1e-6)

    def test_onnx_kernel_transposition_function(self):
        """Unit-test the transposition helper directly with a round-trip check."""
        w_keras = np.random.randn(3, 3, 16, 8).astype(np.float32)
        w_onnx  = _keras_conv2dt_kernel_to_onnx(w_keras)
        assert w_onnx.shape == (8, 16, 3, 3)
        assert np.allclose(w_keras, w_onnx.transpose(2, 3, 1, 0), atol=1e-7)

    def test_bias_shape(self, conv2dt_layer):
        assert len(parse_keras_conv2dtranspose(conv2dt_layer)["bias"]) == 16

    def test_onnx_op(self, conv2dt_layer):
        assert parse_keras_conv2dtranspose(conv2dt_layer)["onnx_op"] == "ConvTranspose"

    def test_onnx_group_is_one(self, conv2dt_layer):
        assert parse_keras_conv2dtranspose(conv2dt_layer)["onnx_group"] == 1


# Integration tests

class TestDispatchAndModel:
    def test_gru_dispatched(self, gru_layer):
        info = parse_keras_layer(gru_layer)
        assert info is not None and info["type"] == "GRU"

    def test_lstm_dispatched(self, lstm_layer):
        info = parse_keras_layer(lstm_layer)
        assert info is not None and info["type"] == "LSTM"

    def test_conv2dt_dispatched(self, conv2dt_layer):
        info = parse_keras_layer(conv2dt_layer)
        assert info is not None and info["type"] == "Conv2DTranspose"

    def test_dense_returns_none(self):
        layer = keras.layers.Dense(10)
        layer(tf.zeros([1, 5]))
        assert parse_keras_layer(layer) is None

    def test_full_model_gru_lstm(self):
        inp    = keras.Input(shape=(20, 8))
        x      = keras.layers.GRU(16, return_sequences=True, name="g1")(inp)
        x      = keras.layers.LSTM(16, name="l1")(x)
        out    = keras.layers.Dense(5, activation="softmax")(x)
        parsed = parse_keras_model(keras.Model(inp, out))
        types  = [p["type"] for p in parsed]
        assert "GRU" in types and "LSTM" in types and "Dense" not in types

    def test_summary_contains_types(self):
        inp    = keras.Input(shape=(10, 4))
        x      = keras.layers.GRU(8)(inp)
        out    = keras.layers.Dense(3)(x)
        parsed = parse_keras_model(keras.Model(inp, out))
        assert "GRU" in summarise_keras_layers(parsed)

    def test_export_json(self, tmp_path):
        inp    = keras.Input(shape=(10, 4))
        x      = keras.layers.LSTM(8, name="lstm_j")(inp)
        out    = keras.layers.Dense(3)(x)
        parsed = parse_keras_model(keras.Model(inp, out))
        out_path = str(tmp_path / "keras.json")
        export_to_json(parsed, out_path, include_weights=False)
        import json
        with open(out_path) as f:
            data = json.load(f)
        assert data[0]["type"] == "LSTM" and "kernel" not in data[0]


# Round-trip tests
class TestRoundTrip:
    def test_lstm_weights_preserved(self):
        inp   = keras.Input(shape=(10, 4))
        x     = keras.layers.LSTM(8, name="lstm_rt")(inp)
        out   = keras.layers.Dense(3)(x)
        model = keras.Model(inp, out)
        original_kernel = model.get_layer("lstm_rt").get_weights()[0].copy()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "model.h5")
            model.save(path)
            loaded = keras.models.load_model(path)
        parsed = parse_keras_model(loaded)
        lstm_info = [p for p in parsed if p["type"] == "LSTM"][0]
        assert np.allclose(np.array(lstm_info["kernel"]), original_kernel, atol=1e-6), \
            "LSTM kernel not preserved after save-load-parse"

    def test_gru_weights_preserved(self):
        inp   = keras.Input(shape=(10, 4))
        x     = keras.layers.GRU(8, name="gru_rt")(inp)
        out   = keras.layers.Dense(3)(x)
        model = keras.Model(inp, out)
        original_rec = model.get_layer("gru_rt").get_weights()[1].copy()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "gru_model.h5")
            model.save(path)
            loaded = keras.models.load_model(path)
        parsed = parse_keras_model(loaded)
        gru_info = [p for p in parsed if p["type"] == "GRU"][0]
        assert np.allclose(np.array(gru_info["recurrent_kernel"]), original_rec, atol=1e-6), \
            "GRU recurrent_kernel not preserved after save-load-parse"