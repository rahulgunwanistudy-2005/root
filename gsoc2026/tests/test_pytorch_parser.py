"""
test_pytorch_parser.py
======================
GSoC 2026 - CERN-HSF / ROOT TMVA SOFIE
Comprehensive test suite for Exercise 4 PyTorch layer parsers.

Test categories:
  1. Unit tests  - each parse_XYZ() function in isolation
  2. Integration - parse_model() on composite nn.Module instances
  3. ONNX        - verify gate reordering is mathematically correct
  4. Round-trip  - save .pt → load → parse → verify numeric values preserved

Run:
    pytest tests/test_pytorch_parser.py -v

Author: Rahul Gunwani (GSoC 2026 candidate)
"""

import json
import os
import sys
import tempfile

import numpy as np
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from exercise4_pytorch_parser.parse_pytorch_layers import (
    _reorder_lstm_weights_to_onnx,
    _reorder_gru_weights_to_onnx,
    parse_batchnorm2d,
    parse_elu,
    parse_gru,
    parse_lstm,
    parse_maxpool2d,
    parse_model,
    parse_model_from_file,
    parse_rnn,
    summarise_parsed_layers,
    export_to_json,
)


# Fixtures
@pytest.fixture
def elu_default():
    return nn.ELU()

@pytest.fixture
def elu_custom():
    return nn.ELU(alpha=0.5, inplace=True)

@pytest.fixture
def maxpool_sym():
    return nn.MaxPool2d(kernel_size=2, stride=2)

@pytest.fixture
def maxpool_asym():
    return nn.MaxPool2d(kernel_size=(3, 2), stride=(2, 1), padding=(1, 0))

@pytest.fixture
def bn_default():
    m = nn.BatchNorm2d(16)
    m.eval()
    return m

@pytest.fixture
def bn_no_affine():
    m = nn.BatchNorm2d(8, affine=False)
    m.eval()
    return m

@pytest.fixture
def rnn_simple():
    return nn.RNN(input_size=8, hidden_size=16, batch_first=True)

@pytest.fixture
def lstm_simple():
    return nn.LSTM(input_size=8, hidden_size=16, batch_first=True)

@pytest.fixture
def lstm_multilayer():
    return nn.LSTM(input_size=8, hidden_size=32, num_layers=3, batch_first=True)

@pytest.fixture
def lstm_bidir():
    return nn.LSTM(input_size=8, hidden_size=16, bidirectional=True, batch_first=True)

@pytest.fixture
def gru_simple():
    return nn.GRU(input_size=8, hidden_size=16, batch_first=True)

@pytest.fixture
def gru_bidir():
    return nn.GRU(input_size=8, hidden_size=16, bidirectional=True, batch_first=True)


# Unit tests – ELU
class TestELU:
    def test_type(self, elu_default):
        assert parse_elu("elu", elu_default)["type"] == "ELU"

    def test_default_alpha(self, elu_default):
        assert abs(parse_elu("elu", elu_default)["alpha"] - 1.0) < 1e-9

    def test_custom_alpha(self, elu_custom):
        assert abs(parse_elu("elu", elu_custom)["alpha"] - 0.5) < 1e-9

    def test_inplace_false(self, elu_default):
        assert parse_elu("elu", elu_default)["inplace"] is False

    def test_inplace_true(self, elu_custom):
        assert parse_elu("elu", elu_custom)["inplace"] is True

    def test_onnx_op(self, elu_default):
        assert parse_elu("elu", elu_default)["onnx_op"] == "Elu"

    def test_onnx_alpha_matches(self, elu_custom):
        info = parse_elu("elu", elu_custom)
        assert abs(info["onnx_alpha"] - info["alpha"]) < 1e-9

    def test_name_stored(self, elu_default):
        assert parse_elu("my_layer", elu_default)["name"] == "my_layer"


# Unit tests – MaxPool2D 
class TestMaxPool2D:
    def test_type(self, maxpool_sym):
        assert parse_maxpool2d("p", maxpool_sym)["type"] == "MaxPool2D"

    def test_symmetric_kernel(self, maxpool_sym):
        assert parse_maxpool2d("p", maxpool_sym)["kernel_size"] == [2, 2]

    def test_asymmetric_kernel(self, maxpool_asym):
        assert parse_maxpool2d("p", maxpool_asym)["kernel_size"] == [3, 2]

    def test_stride(self, maxpool_asym):
        assert parse_maxpool2d("p", maxpool_asym)["stride"] == [2, 1]

    def test_padding(self, maxpool_asym):
        assert parse_maxpool2d("p", maxpool_asym)["padding"] == [1, 0]

    def test_stride_defaults_to_kernel(self):
        m = nn.MaxPool2d(kernel_size=3)
        assert parse_maxpool2d("p", m)["stride"] == [3, 3]

    def test_ceil_mode(self):
        m = nn.MaxPool2d(2, ceil_mode=True)
        assert parse_maxpool2d("p", m)["ceil_mode"] is True

    def test_onnx_op(self, maxpool_sym):
        assert parse_maxpool2d("p", maxpool_sym)["onnx_op"] == "MaxPool"

    def test_onnx_pads_symmetric(self, maxpool_sym):
        assert parse_maxpool2d("p", maxpool_sym)["onnx_pads"] == [0, 0, 0, 0]

    def test_onnx_pads_asymmetric(self, maxpool_asym):
        assert parse_maxpool2d("p", maxpool_asym)["onnx_pads"] == [1, 0, 1, 0]

    def test_onnx_kernel_matches(self, maxpool_asym):
        info = parse_maxpool2d("p", maxpool_asym)
        assert info["onnx_kernel_shape"] == info["kernel_size"]


# Unit tests – BatchNorm2D
class TestBatchNorm2D:
    def test_type(self, bn_default):
        assert parse_batchnorm2d("bn", bn_default)["type"] == "BatchNorm2D"

    def test_num_features(self, bn_default):
        assert parse_batchnorm2d("bn", bn_default)["num_features"] == 16

    def test_eps(self, bn_default):
        assert abs(parse_batchnorm2d("bn", bn_default)["eps"] - 1e-5) < 1e-12

    def test_weight_shape(self, bn_default):
        assert len(parse_batchnorm2d("bn", bn_default)["weight"]) == 16

    def test_bias_shape(self, bn_default):
        assert len(parse_batchnorm2d("bn", bn_default)["bias"]) == 16

    def test_running_mean_shape(self, bn_default):
        assert len(parse_batchnorm2d("bn", bn_default)["running_mean"]) == 16

    def test_running_var_shape(self, bn_default):
        assert len(parse_batchnorm2d("bn", bn_default)["running_var"]) == 16

    def test_running_mean_initial_zeros(self, bn_default):
        assert all(abs(v) < 1e-9 for v in parse_batchnorm2d("bn", bn_default)["running_mean"])

    def test_running_var_initial_ones(self, bn_default):
        assert all(abs(v - 1.0) < 1e-6 for v in parse_batchnorm2d("bn", bn_default)["running_var"])

    def test_weight_none_when_no_affine(self, bn_no_affine):
        info = parse_batchnorm2d("bn", bn_no_affine)
        assert info["weight"] is None and info["bias"] is None

    def test_onnx_op(self, bn_default):
        assert parse_batchnorm2d("bn", bn_default)["onnx_op"] == "BatchNormalization"

    def test_onnx_training_mode_is_inference(self, bn_default):
        assert parse_batchnorm2d("bn", bn_default)["onnx_training_mode"] == 0

    def test_onnx_epsilon_matches(self, bn_default):
        info = parse_batchnorm2d("bn", bn_default)
        assert abs(info["onnx_epsilon"] - info["eps"]) < 1e-12

    def test_running_buffers_not_parameters(self, bn_default):
        """running_mean/var are buffers, not parameters — verify they're still extracted."""
        param_names = [n for n, _ in bn_default.named_parameters()]
        assert "running_mean" not in param_names
        assert "running_var"  not in param_names
        info = parse_batchnorm2d("bn", bn_default)
        assert info["running_mean"] is not None
        assert info["running_var"]  is not None


# Unit tests – RNN
class TestRNN:
    def test_type(self, rnn_simple):
        assert parse_rnn("rnn", rnn_simple)["type"] == "RNN"

    def test_input_size(self, rnn_simple):
        assert parse_rnn("rnn", rnn_simple)["input_size"] == 8

    def test_hidden_size(self, rnn_simple):
        assert parse_rnn("rnn", rnn_simple)["hidden_size"] == 16

    def test_default_nonlinearity(self, rnn_simple):
        assert parse_rnn("rnn", rnn_simple)["nonlinearity"] == "tanh"

    def test_relu_nonlinearity(self):
        m = nn.RNN(4, 8, nonlinearity="relu")
        assert parse_rnn("rnn", m)["nonlinearity"] == "relu"

    def test_weight_ih_shape(self, rnn_simple):
        wih = parse_rnn("rnn", rnn_simple)["weights"]["weight_ih_l0"]
        assert len(wih) == 16 and len(wih[0]) == 8

    def test_weight_hh_shape(self, rnn_simple):
        whh = parse_rnn("rnn", rnn_simple)["weights"]["weight_hh_l0"]
        assert len(whh) == 16 and len(whh[0]) == 16

    def test_multilayer_keys(self):
        info = parse_rnn("rnn", nn.RNN(4, 8, num_layers=3))
        for k in range(3):
            assert f"weight_ih_l{k}" in info["weights"]
            assert f"weight_hh_l{k}" in info["weights"]

    def test_bidirectional_reverse_keys(self):
        info = parse_rnn("rnn", nn.RNN(4, 8, bidirectional=True))
        assert "weight_ih_l0_reverse" in info["weights"]
        assert "weight_hh_l0_reverse" in info["weights"]

    def test_onnx_op(self, rnn_simple):
        assert parse_rnn("rnn", rnn_simple)["onnx_op"] == "RNN"

    def test_onnx_direction_forward(self, rnn_simple):
        assert parse_rnn("rnn", rnn_simple)["onnx_direction"] == "forward"

    def test_onnx_direction_bidir(self):
        assert parse_rnn("rnn", nn.RNN(4, 8, bidirectional=True))["onnx_direction"] == "bidirectional"


# Unit tests – LSTM
class TestLSTM:
    def test_type(self, lstm_simple):
        assert parse_lstm("lstm", lstm_simple)["type"] == "LSTM"

    def test_pytorch_gate_order(self, lstm_simple):
        assert parse_lstm("lstm", lstm_simple)["gate_order_pytorch"] == ["input", "forget", "cell", "output"]

    def test_onnx_gate_order(self, lstm_simple):
        assert parse_lstm("lstm", lstm_simple)["gate_order_onnx"] == ["input", "output", "forget", "cell"]

    def test_weight_ih_shape(self, lstm_simple):
        wih = parse_lstm("lstm", lstm_simple)["weights"]["weight_ih_l0"]
        assert len(wih) == 4 * 16 and len(wih[0]) == 8

    def test_onnx_weight_ih_shape(self, lstm_simple):
        assert len(parse_lstm("lstm", lstm_simple)["weights_onnx"]["weight_ih_l0"]) == 4 * 16

    def test_multilayer_keys(self, lstm_multilayer):
        info = parse_lstm("lstm", lstm_multilayer)
        for k in range(3):
            assert f"weight_ih_l{k}" in info["weights"]

    def test_bidirectional_reverse_keys(self, lstm_bidir):
        info = parse_lstm("lstm", lstm_bidir)
        assert "weight_ih_l0_reverse" in info["weights"]
        assert "weight_ih_l0_reverse" in info["weights_onnx"]

    def test_proj_size_default_zero(self, lstm_simple):
        assert parse_lstm("lstm", lstm_simple)["proj_size"] == 0

    def test_onnx_op(self, lstm_simple):
        assert parse_lstm("lstm", lstm_simple)["onnx_op"] == "LSTM"


# Unit tests – GRU
class TestGRU:
    def test_type(self, gru_simple):
        assert parse_gru("gru", gru_simple)["type"] == "GRU"

    def test_pytorch_gate_order(self, gru_simple):
        assert parse_gru("gru", gru_simple)["gate_order_pytorch"] == ["reset", "update", "new"]

    def test_onnx_gate_order(self, gru_simple):
        assert parse_gru("gru", gru_simple)["gate_order_onnx"] == ["update", "reset", "hidden"]

    def test_weight_ih_shape(self, gru_simple):
        wih = parse_gru("gru", gru_simple)["weights"]["weight_ih_l0"]
        assert len(wih) == 3 * 16 and len(wih[0]) == 8

    def test_onnx_weight_ih_shape(self, gru_simple):
        assert len(parse_gru("gru", gru_simple)["weights_onnx"]["weight_ih_l0"]) == 3 * 16

    def test_bidirectional(self, gru_bidir):
        info = parse_gru("gru", gru_bidir)
        assert info["bidirectional"] is True
        assert "weight_ih_l0_reverse" in info["weights"]

    def test_onnx_op(self, gru_simple):
        assert parse_gru("gru", gru_simple)["onnx_op"] == "GRU"

    def test_onnx_linear_before_reset(self, gru_simple):
        assert parse_gru("gru", gru_simple)["onnx_linear_before_reset"] == 1


# ONNX reordering correctness
class TestONNXReordering:
    """
    Verify gate-reordering functions are mathematically correct.
    A wrong reordering produces completely incorrect inference results.
    """

    def test_lstm_reorder_preserves_row_values(self):
        H = 16
        w = np.random.randn(4 * H, 8).astype(np.float32)
        w_onnx = _reorder_lstm_weights_to_onnx(w, H)
        assert set(map(tuple, w.tolist())) == set(map(tuple, w_onnx.tolist()))

    def test_lstm_reorder_correct_block_positions(self):
        """
        PyTorch [i,f,g,o] → ONNX [i,o,f,c]:
            block 0 (i) stays at 0
            block 1 (f) moves to 2
            block 2 (g) moves to 3
            block 3 (o) moves to 1
        """
        H = 4
        w = np.zeros((4*H, 2), dtype=np.float32)
        w[0*H:1*H] = 1.0
        w[1*H:2*H] = 2.0
        w[2*H:3*H] = 3.0
        w[3*H:4*H] = 4.0
        w_onnx = _reorder_lstm_weights_to_onnx(w, H)
        assert np.all(w_onnx[0*H:1*H] == 1.0), "i block should stay at position 0"
        assert np.all(w_onnx[1*H:2*H] == 4.0), "o block should move to position 1"
        assert np.all(w_onnx[2*H:3*H] == 2.0), "f block should move to position 2"
        assert np.all(w_onnx[3*H:4*H] == 3.0), "g(c) block should move to position 3"

    def test_gru_reorder_correct_block_positions(self):
        """
        PyTorch [r,z,n] → ONNX [z,r,h]:
            block 0 (r) moves to 1
            block 1 (z) moves to 0
            block 2 (n) stays at 2
        """
        H = 4
        w = np.zeros((3*H, 2), dtype=np.float32)
        w[0*H:1*H] = 1.0
        w[1*H:2*H] = 2.0
        w[2*H:3*H] = 3.0
        w_onnx = _reorder_gru_weights_to_onnx(w, H)
        assert np.all(w_onnx[0*H:1*H] == 2.0), "z block should move to position 0"
        assert np.all(w_onnx[1*H:2*H] == 1.0), "r block should move to position 1"
        assert np.all(w_onnx[2*H:3*H] == 3.0), "n(h) block should stay at position 2"

    def test_lstm_onnx_weights_present_in_parsed(self, lstm_simple):
        info = parse_lstm("lstm", lstm_simple)
        assert "weights_onnx" in info
        assert "weight_ih_l0" in info["weights_onnx"]
        assert "weight_hh_l0" in info["weights_onnx"]

    def test_gru_onnx_weights_present_in_parsed(self, gru_simple):
        info = parse_gru("gru", gru_simple)
        assert "weights_onnx" in info
        assert "weight_ih_l0" in info["weights_onnx"]

    def test_lstm_onnx_bias_reordered(self, lstm_simple):
        """ONNX bias should have same values as PyTorch bias, just reordered."""
        info   = parse_lstm("lstm", lstm_simple)
        b_pt   = np.array(info["weights"]["bias_ih_l0"])
        b_onnx = np.array(info["weights_onnx"]["bias_ih_l0"])
        assert np.allclose(sorted(b_pt), sorted(b_onnx))


# Integration tests
class TestParseModel:
    def _cnn_model(self):
        return nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1),
            nn.BatchNorm2d(8),
            nn.ELU(),
            nn.MaxPool2d(2, 2),
            nn.Flatten(),
            nn.Linear(8 * 14 * 14, 10),
        )

    def _rnn_model(self):
        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.rnn  = nn.RNN(10, 20, batch_first=True)
                self.lstm = nn.LSTM(20, 32, batch_first=True)
                self.gru  = nn.GRU(32, 16, batch_first=True)
            def forward(self, x):
                x, _ = self.rnn(x); x, _ = self.lstm(x); x, _ = self.gru(x)
                return x
        return M()

    def test_cnn_finds_bn_elu_maxpool(self):
        types = [p["type"] for p in parse_model(self._cnn_model())]
        assert "BatchNorm2D" in types and "ELU" in types and "MaxPool2D" in types

    def test_cnn_excludes_conv_linear(self):
        types = [p["type"] for p in parse_model(self._cnn_model())]
        assert "Conv2d" not in types and "Linear" not in types

    def test_rnn_model_finds_all_three(self):
        types = [p["type"] for p in parse_model(self._rnn_model())]
        assert "RNN" in types and "LSTM" in types and "GRU" in types

    def test_empty_model_returns_empty(self):
        assert parse_model(nn.Sequential()) == []

    def test_unsupported_only_returns_empty(self):
        assert parse_model(nn.Sequential(nn.Linear(4, 4), nn.ReLU())) == []

    def test_summary_output_contains_types(self):
        s = summarise_parsed_layers(parse_model(self._rnn_model()))
        assert "RNN" in s and "LSTM" in s and "GRU" in s

    def test_export_json(self, tmp_path):
        parsed = parse_model(self._rnn_model())
        out = str(tmp_path / "test.json")
        export_to_json(parsed, out, include_weights=False)
        with open(out) as f:
            data = json.load(f)
        assert len(data) == 3 and data[0]["type"] == "RNN"


# Round-trip tests
# Model classes must be at module level so pickle can serialise them.
class _ELUModel(nn.Module):
    def __init__(self): super().__init__(); self.elu = nn.ELU(alpha=2.5)
    def forward(self, x): return self.elu(x)

class _BNWrapper(nn.Module):
    def __init__(self, bn): super().__init__(); self.bn = bn
    def forward(self, x): return self.bn(x)

class _LSTMModel(nn.Module):
    def __init__(self): super().__init__(); self.lstm = nn.LSTM(4, 8, batch_first=True)
    def forward(self, x): out, _ = self.lstm(x); return out

class _GRUBidirModel(nn.Module):
    def __init__(self): super().__init__(); self.gru = nn.GRU(4, 8, bidirectional=True, batch_first=True)
    def forward(self, x): out, _ = self.gru(x); return out


class TestRoundTrip:
    def _save(self, model, tmp_dir, name):
        path = os.path.join(tmp_dir, name)
        torch.save(model.eval(), path)
        return path

    def test_elu_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            parsed = parse_model_from_file(self._save(_ELUModel(), tmp, "elu.pt"))
        assert len(parsed) == 1
        assert abs(parsed[0]["alpha"] - 2.5) < 1e-6

    def test_batchnorm_running_stats_preserved(self):
        bn = nn.BatchNorm2d(4)
        bn.train(); bn(torch.randn(8, 4, 7, 7)); bn.eval()
        original_mean = bn.running_mean.numpy().tolist()
        original_var  = bn.running_var.numpy().tolist()
        with tempfile.TemporaryDirectory() as tmp:
            parsed = parse_model_from_file(self._save(_BNWrapper(bn), tmp, "bn.pt"))
        bn_info = [p for p in parsed if p["type"] == "BatchNorm2D"][0]
        assert np.allclose(bn_info["running_mean"], original_mean, atol=1e-5)
        assert np.allclose(bn_info["running_var"],  original_var,  atol=1e-5)

    def test_lstm_weights_preserved(self):
        m = _LSTMModel()
        original_w = m.lstm.weight_ih_l0.detach().numpy().copy()
        with tempfile.TemporaryDirectory() as tmp:
            parsed = parse_model_from_file(self._save(m, tmp, "lstm.pt"))
        lstm_info = [p for p in parsed if p["type"] == "LSTM"][0]
        assert np.allclose(np.array(lstm_info["weights"]["weight_ih_l0"]), original_w, atol=1e-6)

    def test_gru_bidir_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            parsed = parse_model_from_file(self._save(_GRUBidirModel(), tmp, "gru.pt"))
        gru_info = [p for p in parsed if p["type"] == "GRU"][0]
        assert gru_info["bidirectional"] is True
        assert "weight_ih_l0_reverse" in gru_info["weights"]
        assert "weight_ih_l0_reverse" in gru_info["weights_onnx"]