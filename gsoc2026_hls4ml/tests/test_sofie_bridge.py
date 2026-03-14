"""
test_sofie_bridge.py
====================
Tests for hls4ml_to_sofie_rmodel() and generate_inference_code() — Exercise 5.

Coverage
--------
  Smoke       : RModel is returned without error for simple and multi-op models
  Operators   : all 5 required operators produce a valid RModel
  Generate    : model.Initialize() and model.Generate() run without error
  Output      : generate_inference_code() writes a .hxx file to disk
  Content     : generated header contains expected SOFIE namespace and infer()
  Robustness  : unsupported ops emit a warning, not an exception
"""

import os
import warnings

import pytest

from conftest import requires_hls4ml, requires_root, requires_tf

pytestmark = [requires_tf, requires_hls4ml, requires_root]


# Smoke tests
class TestRModelSmoke:
    def test_simple_model_returns_rmodel(self, config_simple):
        from hls4ml_sofie_bridge import hls4ml_to_sofie_rmodel
        model = hls4ml_to_sofie_rmodel(config_simple)
        assert model is not None

    def test_multiop_model_returns_rmodel(self, config_multiop):
        from hls4ml_sofie_bridge import hls4ml_to_sofie_rmodel
        model = hls4ml_to_sofie_rmodel(config_multiop)
        assert model is not None

    def test_rmodel_has_correct_type(self, config_simple):
        import ROOT
        from hls4ml_sofie_bridge import hls4ml_to_sofie_rmodel
        model = hls4ml_to_sofie_rmodel(config_simple)
        assert isinstance(model, ROOT.TMVA.Experimental.SOFIE.RModel)


# Operator coverage
class TestOperatorCoverage:
    """Verify each of the 5 required operators builds cleanly."""

    def _make_single_op_config(self, layer_dict, input_shape=(1, 16)):
        """Wrap a single operator layer in a minimal config dict."""
        return {
            "model_name":   f"test_{layer_dict['name']}",
            "backend":      "Vivado",
            "precision":    "fixed<16,6>",
            "input_shape":  list(input_shape[1:]),
            "output_shape": [],
            "layers": [
                {
                    "type":        "Input",
                    "name":        "input",
                    "onnx_op":     None,
                    "inputs":      [],
                    "outputs":     ["input_tensor"],
                    "input_shape": list(input_shape[1:]),
                    "hyperparams": {},
                    "weights":     {},
                    "precision":   "fixed<16,6>",
                },
                layer_dict,
            ],
            "unsupported": [],
        }

    def test_gemm_operator(self):
        import numpy as np
        from hls4ml_sofie_bridge import hls4ml_to_sofie_rmodel
        w = np.random.randn(8, 16).astype(np.float32)
        b = np.random.randn(8).astype(np.float32)
        layer = {
            "type":    "Dense",
            "name":    "dense1",
            "onnx_op": "Gemm",
            "inputs":  ["input_tensor", "dense1_weight", "dense1_bias"],
            "outputs": ["dense1_out"],
            "hyperparams": {"n_in": 16, "n_out": 8,
                            "transA": 0, "transB": 1,
                            "alpha": 1.0, "beta": 1.0},
            "weights":   {"dense1_weight": w, "dense1_bias": b},
            "precision": "fixed<16,6>",
        }
        config = self._make_single_op_config(layer, input_shape=(1, 16))
        model = hls4ml_to_sofie_rmodel(config)
        assert model is not None

    def test_relu_operator(self):
        from hls4ml_sofie_bridge import hls4ml_to_sofie_rmodel
        layer = {
            "type": "Activation", "name": "relu1",
            "onnx_op": "Relu",
            "inputs": ["input_tensor"], "outputs": ["relu1_out"],
            "hyperparams": {"activation": "relu"}, "weights": {},
            "precision": "fixed<16,6>",
        }
        config = self._make_single_op_config(layer)
        model = hls4ml_to_sofie_rmodel(config)
        assert model is not None

    def test_elu_operator(self):
        from hls4ml_sofie_bridge import hls4ml_to_sofie_rmodel
        layer = {
            "type": "Activation", "name": "elu1",
            "onnx_op": "Elu",
            "inputs": ["input_tensor"], "outputs": ["elu1_out"],
            "hyperparams": {"activation": "elu", "alpha": 1.0},
            "weights": {}, "precision": "fixed<16,6>",
        }
        config = self._make_single_op_config(layer)
        model = hls4ml_to_sofie_rmodel(config)
        assert model is not None

    def test_elu_alpha_is_passed(self):
        """Verify that a non-default alpha (e.g. 0.5) is accepted."""
        from hls4ml_sofie_bridge import hls4ml_to_sofie_rmodel
        layer = {
            "type": "Activation", "name": "elu_custom",
            "onnx_op": "Elu",
            "inputs": ["input_tensor"], "outputs": ["elu_custom_out"],
            "hyperparams": {"activation": "elu", "alpha": 0.5},
            "weights": {}, "precision": "fixed<16,6>",
        }
        config = self._make_single_op_config(layer)
        model = hls4ml_to_sofie_rmodel(config)
        assert model is not None

    def test_reshape_operator(self):
        import numpy as np
        from hls4ml_sofie_bridge import hls4ml_to_sofie_rmodel
        target = np.array([1, 4, 4], dtype=np.int64)
        layer = {
            "type": "Reshape", "name": "reshape1",
            "onnx_op": "Reshape",
            "inputs": ["input_tensor", "reshape1_shape"],
            "outputs": ["reshape1_out"],
            "hyperparams": {"target_shape": [4, 4], "allowzero": 0,
                            "input_shape": [16], "output_shape": [4, 4]},
            "weights": {"reshape1_shape": target},
            "precision": "fixed<16,6>",
        }
        config = self._make_single_op_config(layer)
        model = hls4ml_to_sofie_rmodel(config)
        assert model is not None

    def test_concat_operator(self):
        import numpy as np
        from hls4ml_sofie_bridge import hls4ml_to_sofie_rmodel
        # Build a config with two input branches merging into Concat
        config = {
            "model_name":   "test_concat",
            "backend":      "Vivado",
            "precision":    "fixed<16,6>",
            "input_shape":  [8],
            "output_shape": [16],
            "layers": [
                {
                    "type": "Input", "name": "input",
                    "onnx_op": None, "inputs": [],
                    "outputs": ["input_tensor"],
                    "input_shape": [8], "hyperparams": {},
                    "weights": {}, "precision": "fixed<16,6>",
                },
                {
                    "type": "Dense", "name": "branch1",
                    "onnx_op": "Gemm",
                    "inputs": ["input_tensor", "b1_w", "b1_b"],
                    "outputs": ["b1_out"],
                    "hyperparams": {"n_in": 8, "n_out": 8,
                                    "transA": 0, "transB": 1,
                                    "alpha": 1.0, "beta": 1.0},
                    "weights": {
                        "b1_w": np.random.randn(8, 8).astype(np.float32),
                        "b1_b": np.random.randn(8).astype(np.float32),
                    },
                    "precision": "fixed<16,6>",
                },
                {
                    "type": "Dense", "name": "branch2",
                    "onnx_op": "Gemm",
                    "inputs": ["input_tensor", "b2_w", "b2_b"],
                    "outputs": ["b2_out"],
                    "hyperparams": {"n_in": 8, "n_out": 8,
                                    "transA": 0, "transB": 1,
                                    "alpha": 1.0, "beta": 1.0},
                    "weights": {
                        "b2_w": np.random.randn(8, 8).astype(np.float32),
                        "b2_b": np.random.randn(8).astype(np.float32),
                    },
                    "precision": "fixed<16,6>",
                },
                {
                    "type": "Concatenate", "name": "concat1",
                    "onnx_op": "Concat",
                    "inputs": ["b1_out", "b2_out"],
                    "outputs": ["concat_out"],
                    "hyperparams": {"axis": 1},
                    "weights": {}, "precision": "fixed<16,6>",
                },
            ],
            "unsupported": [],
        }
        model = hls4ml_to_sofie_rmodel(config)
        assert model is not None


# Initialize and Generate
class TestGenerateInferenceCode:
    def test_generate_runs_without_error(self, config_simple, tmp_path):
        from hls4ml_sofie_bridge import hls4ml_to_sofie_rmodel
        model = hls4ml_to_sofie_rmodel(config_simple)
        model.Initialize()
        model.Generate()

    def test_output_generated_writes_file(self, config_simple, tmp_path):
        from hls4ml_sofie_bridge import hls4ml_to_sofie_rmodel
        model = hls4ml_to_sofie_rmodel(config_simple)
        model.Initialize()
        model.Generate()
        hxx = str(tmp_path / "test_output.hxx")
        model.OutputGenerated(hxx)
        assert os.path.exists(hxx)

    def test_generate_inference_code_convenience(self, config_simple, tmp_path):
        from hls4ml_sofie_bridge import generate_inference_code
        hxx = generate_inference_code(config_simple, output_dir=str(tmp_path))
        assert os.path.exists(hxx)

    def test_generated_header_contains_namespace(self, config_simple, tmp_path):
        from hls4ml_sofie_bridge import generate_inference_code
        hxx = generate_inference_code(config_simple, output_dir=str(tmp_path))
        content = open(hxx).read()
        assert "TMVA_SOFIE" in content

    def test_generated_header_contains_infer(self, config_simple, tmp_path):
        from hls4ml_sofie_bridge import generate_inference_code
        hxx = generate_inference_code(config_simple, output_dir=str(tmp_path))
        content = open(hxx).read()
        assert "infer" in content


# Robustness
class TestRobustness:
    def test_unsupported_op_warns_not_raises(self, config_simple):
        from hls4ml_sofie_bridge import hls4ml_to_sofie_rmodel
        import copy
        config = copy.deepcopy(config_simple)
        config["layers"].append({
            "type": "Unknown", "name": "unknown1",
            "onnx_op": "NonExistentOp",
            "inputs": ["x"], "outputs": ["y"],
            "hyperparams": {}, "weights": {}, "precision": "fixed<16,6>",
        })
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            model = hls4ml_to_sofie_rmodel(config)
        assert model is not None
        assert any("NonExistentOp" in str(warning.message) for warning in w)