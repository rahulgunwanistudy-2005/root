"""
test_parser.py
==============
Tests for parse_hls4ml_model() — Exercise 4.

Coverage
--------
  Unit        : config structure, layer counts, field presence
  Type        : correct onnx_op for each layer type
  Shapes      : weight array shapes match expected dimensions
  Values      : weight dtype is float32 (ONNX standard)
  IO          : input/output tensor names are non-empty strings
  Hyperparams : n_in/n_out for Dense, axis for Concat, alpha for Elu
  Robustness  : unsupported layers are reported, not raised
  JSON        : export_config_to_json round-trips without loss
  Summary     : summarise_config returns a non-empty string
"""

import json
import os

import numpy as np
import pytest

from conftest import requires_hls4ml, requires_tf

pytestmark = [requires_tf, requires_hls4ml]


# Config structure
class TestConfigStructure:
    def test_top_level_keys(self, config_simple):
        for key in ("model_name", "backend", "precision",
                    "input_shape", "output_shape", "layers", "unsupported"):
            assert key in config_simple

    def test_layers_is_list(self, config_simple):
        assert isinstance(config_simple["layers"], list)

    def test_at_least_one_layer(self, config_simple):
        assert len(config_simple["layers"]) >= 1

    def test_unsupported_is_list(self, config_simple):
        assert isinstance(config_simple["unsupported"], list)

    def test_input_shape_nonempty(self, config_simple):
        assert len(config_simple["input_shape"]) > 0

    def test_output_shape_nonempty(self, config_simple):
        assert len(config_simple["output_shape"]) > 0

    def test_model_name_is_string(self, config_simple):
        assert isinstance(config_simple["model_name"], str)

    def test_precision_is_string(self, config_simple):
        assert isinstance(config_simple["precision"], str)


# Layer field completeness
class TestLayerFields:
    def test_required_fields_present(self, config_simple):
        for layer in config_simple["layers"]:
            for field in ("type", "name", "onnx_op", "inputs",
                          "outputs", "hyperparams", "weights", "precision"):
                assert field in layer, f"Missing '{field}' in layer {layer.get('name')}"

    def test_name_is_string(self, config_simple):
        for layer in config_simple["layers"]:
            assert isinstance(layer["name"], str) and layer["name"]

    def test_inputs_is_list(self, config_simple):
        for layer in config_simple["layers"]:
            assert isinstance(layer["inputs"], list)

    def test_outputs_is_list(self, config_simple):
        for layer in config_simple["layers"]:
            assert isinstance(layer["outputs"], list)

    def test_hyperparams_is_dict(self, config_simple):
        for layer in config_simple["layers"]:
            assert isinstance(layer["hyperparams"], dict)

    def test_weights_is_dict(self, config_simple):
        for layer in config_simple["layers"]:
            assert isinstance(layer["weights"], dict)


# ONNX operator types
class TestOnnxOpMapping:
    def _get_layers_of_type(self, config, layer_type):
        return [l for l in config["layers"] if l["type"] == layer_type]

    def test_dense_maps_to_gemm(self, config_simple):
        dense_layers = self._get_layers_of_type(config_simple, "Dense")
        assert len(dense_layers) >= 1
        for l in dense_layers:
            assert l["onnx_op"] == "Gemm"

    def test_relu_maps_to_relu(self, config_simple):
        act_layers = [l for l in config_simple["layers"]
                      if l["type"] == "Activation"
                      and l["hyperparams"].get("activation") == "relu"]
        assert len(act_layers) >= 1
        for l in act_layers:
            assert l["onnx_op"] == "Relu"

    def test_elu_maps_to_elu(self, config_multiop):
        elu_layers = [l for l in config_multiop["layers"]
                      if l["type"] == "Activation"
                      and l["hyperparams"].get("activation") == "elu"]
        assert len(elu_layers) >= 1
        for l in elu_layers:
            assert l["onnx_op"] == "Elu"

    def test_reshape_maps_to_reshape(self, config_multiop):
        reshape_layers = [l for l in config_multiop["layers"]
                          if l["type"] in ("Reshape", "Flatten")]
        assert len(reshape_layers) >= 1
        for l in reshape_layers:
            assert l["onnx_op"] == "Reshape"

    def test_concat_maps_to_concat(self, config_multiop):
        concat_layers = [l for l in config_multiop["layers"]
                         if l["type"] == "Concatenate"]
        assert len(concat_layers) >= 1
        for l in concat_layers:
            assert l["onnx_op"] == "Concat"

    def test_input_layer_has_no_onnx_op(self, config_simple):
        input_layers = [l for l in config_simple["layers"] if l["type"] == "Input"]
        assert len(input_layers) >= 1
        for l in input_layers:
            assert l["onnx_op"] is None


# Dense or Gemm layer specifics
class TestDenseLayer:
    def _first_dense(self, config):
        return next(l for l in config["layers"] if l["type"] == "Dense")

    def test_n_in_positive(self, config_simple):
        l = self._first_dense(config_simple)
        assert l["hyperparams"]["n_in"] > 0

    def test_n_out_positive(self, config_simple):
        l = self._first_dense(config_simple)
        assert l["hyperparams"]["n_out"] > 0

    def test_transB_is_one(self, config_simple):
        l = self._first_dense(config_simple)
        assert l["hyperparams"]["transB"] == 1

    def test_weight_key_present(self, config_simple):
        l = self._first_dense(config_simple)
        w_keys = [k for k in l["weights"] if "weight" in k.lower()]
        assert len(w_keys) >= 1

    def test_bias_key_present(self, config_simple):
        l = self._first_dense(config_simple)
        b_keys = [k for k in l["weights"] if "bias" in k.lower()]
        assert len(b_keys) >= 1

    def test_weight_shape_nout_nin(self, config_simple):
        l = self._first_dense(config_simple)
        n_in  = l["hyperparams"]["n_in"]
        n_out = l["hyperparams"]["n_out"]
        w_key = next(k for k in l["weights"] if "weight" in k.lower())
        w     = l["weights"][w_key]
        assert w is not None
        assert w.shape == (n_out, n_in), \
            f"Expected ({n_out},{n_in}), got {w.shape}"

    def test_weight_dtype_float32(self, config_simple):
        l = self._first_dense(config_simple)
        w_key = next(k for k in l["weights"] if "weight" in k.lower())
        assert l["weights"][w_key].dtype == np.float32

    def test_bias_shape_nout(self, config_simple):
        l = self._first_dense(config_simple)
        n_out = l["hyperparams"]["n_out"]
        b_key = next(k for k in l["weights"] if "bias" in k.lower())
        b = l["weights"][b_key]
        assert b is not None
        assert b.shape == (n_out,)


# Activation layer specifics
class TestActivationLayer:
    def test_elu_alpha_default_one(self, config_multiop):
        elu = next(l for l in config_multiop["layers"]
                   if l["hyperparams"].get("activation") == "elu")
        assert elu["hyperparams"]["alpha"] == pytest.approx(1.0)

    def test_relu_no_extra_hyperparams(self, config_simple):
        relu = next(l for l in config_simple["layers"]
                    if l["hyperparams"].get("activation") == "relu")
        assert len(relu["weights"]) == 0

    def test_activation_has_one_input(self, config_simple):
        for l in config_simple["layers"]:
            if l["type"] == "Activation":
                assert len(l["inputs"]) == 1

    def test_activation_has_one_output(self, config_simple):
        for l in config_simple["layers"]:
            if l["type"] == "Activation":
                assert len(l["outputs"]) == 1


# Reshape layer specifics
class TestReshapeLayer:
    def _first_reshape(self, config):
        return next(l for l in config["layers"]
                    if l["type"] in ("Reshape", "Flatten"))

    def test_target_shape_present(self, config_multiop):
        l = self._first_reshape(config_multiop)
        assert "target_shape" in l["hyperparams"]

    def test_target_shape_is_list(self, config_multiop):
        l = self._first_reshape(config_multiop)
        assert isinstance(l["hyperparams"]["target_shape"], list)

    def test_shape_initializer_present(self, config_multiop):
        l = self._first_reshape(config_multiop)
        shape_key = next((k for k in l["weights"] if "shape" in k.lower()), None)
        assert shape_key is not None

    def test_shape_initializer_dtype_int64(self, config_multiop):
        l = self._first_reshape(config_multiop)
        shape_key = next(k for k in l["weights"] if "shape" in k.lower())
        assert l["weights"][shape_key].dtype == np.int64

    def test_reshape_has_two_inputs(self, config_multiop):
        l = self._first_reshape(config_multiop)
        assert len(l["inputs"]) == 2


# Concat layer specifics
class TestConcatLayer:
    def _first_concat(self, config):
        return next(l for l in config["layers"] if l["type"] == "Concatenate")

    def test_axis_present(self, config_multiop):
        l = self._first_concat(config_multiop)
        assert "axis" in l["hyperparams"]

    def test_axis_is_int(self, config_multiop):
        l = self._first_concat(config_multiop)
        assert isinstance(l["hyperparams"]["axis"], int)

    def test_concat_has_multiple_inputs(self, config_multiop):
        l = self._first_concat(config_multiop)
        assert len(l["inputs"]) >= 2

    def test_concat_has_one_output(self, config_multiop):
        l = self._first_concat(config_multiop)
        assert len(l["outputs"]) == 1

    def test_no_weights(self, config_multiop):
        l = self._first_concat(config_multiop)
        assert len(l["weights"]) == 0


# IO tensor names
class TestTensorNames:
    def test_output_tensor_names_nonempty(self, config_simple):
        for layer in config_simple["layers"]:
            for name in layer["outputs"]:
                assert isinstance(name, str) and name, \
                    f"Empty output name in {layer['name']}"

    def test_no_duplicate_output_names(self, config_simple):
        all_outputs = [n for l in config_simple["layers"] for n in l["outputs"]]
        assert len(all_outputs) == len(set(all_outputs)), \
            "Duplicate output tensor names detected"

    def test_weight_names_match_input_refs(self, config_simple):
        for layer in config_simple["layers"]:
            for wname, warr in layer["weights"].items():
                if warr is not None and "shape" not in wname.lower():
                    assert wname in layer["inputs"], \
                        f"Weight '{wname}' not referenced in inputs of {layer['name']}"


# JSON export
class TestJsonExport:
    def test_export_creates_file(self, config_simple, tmp_path):
        from parse_hls4ml_model import export_config_to_json
        path = str(tmp_path / "config.json")
        export_config_to_json(config_simple, path)
        assert os.path.exists(path)

    def test_exported_json_is_valid(self, config_simple, tmp_path):
        from parse_hls4ml_model import export_config_to_json
        path = str(tmp_path / "config.json")
        export_config_to_json(config_simple, path)
        with open(path) as f:
            data = json.load(f)
        assert "model_name" in data
        assert "layers" in data

    def test_exported_layer_count_matches(self, config_simple, tmp_path):
        from parse_hls4ml_model import export_config_to_json
        path = str(tmp_path / "config.json")
        export_config_to_json(config_simple, path)
        with open(path) as f:
            data = json.load(f)
        assert len(data["layers"]) == len(config_simple["layers"])

    def test_export_with_weights_serialises_arrays(self, config_simple, tmp_path):
        from parse_hls4ml_model import export_config_to_json
        path = str(tmp_path / "config_w.json")
        export_config_to_json(config_simple, path, include_weights=True)
        with open(path) as f:
            data = json.load(f)
        dense = next(l for l in data["layers"] if l["type"] == "Dense")
        w_key = next(k for k in dense["weights"] if "weight" in k.lower())
        assert isinstance(dense["weights"][w_key], list)


# Summary
class TestSummary:
    def test_summary_nonempty(self, config_simple):
        from parse_hls4ml_model import summarise_config
        s = summarise_config(config_simple)
        assert isinstance(s, str) and len(s) > 0

    def test_summary_contains_model_name(self, config_simple):
        from parse_hls4ml_model import summarise_config
        s = summarise_config(config_simple)
        assert config_simple["model_name"] in s

    def test_summary_contains_gemm(self, config_simple):
        from parse_hls4ml_model import summarise_config
        s = summarise_config(config_simple)
        assert "Gemm" in s


# Convenience wrapper
class TestKeracWrapper:
    def test_from_keras_returns_valid_config(self, keras_simple):
        from parse_hls4ml_model import parse_hls4ml_model_from_keras
        config = parse_hls4ml_model_from_keras(keras_simple)
        assert "layers" in config
        assert len(config["layers"]) >= 1

    def test_from_keras_finds_gemm(self, keras_simple):
        from parse_hls4ml_model import parse_hls4ml_model_from_keras
        config = parse_hls4ml_model_from_keras(keras_simple)
        ops = [l["onnx_op"] for l in config["layers"]]
        assert "Gemm" in ops