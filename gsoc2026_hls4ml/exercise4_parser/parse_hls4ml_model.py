"""
parse_hls4ml_model.py
"""

from __future__ import annotations

import json
import tempfile
from typing import Any, Dict, List, Optional

import numpy as np


# Helpers
def _get_attr(layer, key: str, default=None):
    """Safely retrieve a layer attribute; return default if absent."""
    try:
        v = layer.get_attr(key)
        return v if v is not None else default
    except Exception:
        return default


def _get_weights(layer) -> Dict[str, np.ndarray]:
    """
    Extract weight arrays from a layer.
    """
    weights = {}
    w_data = _get_attr(layer, "weight_data", None)
    b_data = _get_attr(layer, "bias_data",   None)
    if w_data is not None:
        weights[f"{layer.name}_weight"] = np.array(w_data, dtype=np.float32)
    if b_data is not None:
        weights[f"{layer.name}_bias"] = np.array(b_data, dtype=np.float32)
    if not weights:
        try:
            for wvar in layer.get_weights_list():
                weights[wvar.name] = np.array(wvar.data)
        except Exception:
            pass
    return weights


def _tensor_name(var) -> str:
    """Return the tensor name from a Variable, or empty string on failure."""
    try:
        return var.name
    except Exception:
        return ""


def _input_name(layer) -> str:
    try:
        return _tensor_name(layer.get_input_variable())
    except Exception:
        return ""


def _output_name(layer) -> str:
    try:
        return _tensor_name(layer.get_output_variable())
    except Exception:
        return ""


def _input_shape(layer) -> List[int]:
    try:
        return list(layer.get_input_variable().shape)
    except Exception:
        return []


def _output_shape(layer) -> List[int]:
    try:
        return list(layer.get_output_variable().shape)
    except Exception:
        return []


def _precision(layer) -> str:
    wt = _get_attr(layer, "weight_t", None)
    if wt is not None:
        return str(wt)
    try:
        wlist = layer.get_weights_list()
        if wlist:
            return str(wlist[0].type.precision)
    except Exception:
        pass
    return "fixed<16,6>"


# Layer handlers
def _handle_input(layer) -> Dict[str, Any]:
    return {
        "type":        "Input",
        "name":        layer.name,
        "onnx_op":     None,
        "inputs":      [],
        "outputs":     [_output_name(layer)],
        "input_shape": _output_shape(layer),
        "hyperparams": {},
        "weights":     {},
        "precision":   _precision(layer),
    }


def _handle_dense(layer) -> Dict[str, Any]:
    """
    Dense → ONNX Gemm.
    """
    n_in  = int(_get_attr(layer, "n_in",  0))
    n_out = int(_get_attr(layer, "n_out", 0))
    weights = _get_weights(layer)

    w_key  = next((k for k in weights if "weight" in k.lower()), None)
    b_key  = next((k for k in weights if "bias"   in k.lower()), None)
    w = weights.get(w_key) if w_key else None
    b = weights.get(b_key) if b_key else None

    if w is not None and w.shape == (n_in, n_out):
        w = w.T

    out_name = _output_name(layer)
    in_name  = _input_name(layer)
    w_name   = f"{layer.name}_weight"
    b_name   = f"{layer.name}_bias"

    weight_dict = {w_name: w}
    if b is not None:
        weight_dict[b_name] = b

    return {
        "type":    "Dense",
        "name":    layer.name,
        "onnx_op": "Gemm",
        "inputs":  [in_name, w_name] + ([b_name] if b is not None else []),
        "outputs": [out_name],
        "hyperparams": {
            "n_in":   n_in,
            "n_out":  n_out,
            "transA": 0,
            "transB": 1,
            "alpha":  1.0,
            "beta":   1.0,
        },
        "weights": weight_dict,
        "precision": _precision(layer),
    }

# ONNX activation op names for supported activations
_ACTIVATION_OPS: Dict[str, str] = {
    "relu":    "Relu",
    "elu":     "Elu",
    "sigmoid": "Sigmoid",
    "tanh":    "Tanh",
    "softmax": "Softmax",
    "selu":    "Selu",
    "linear":  "Identity",
}

def _handle_activation(layer) -> Dict[str, Any]:
    """
    Activation → ONNX Relu / Elu / Sigmoid / Tanh / Softmax.
    ELU carries an alpha hyperparameter (default 1.0).
    """
    act      = str(_get_attr(layer, "activation", "linear")).lower()
    onnx_op  = _ACTIVATION_OPS.get(act, "Relu")
    in_name  = _input_name(layer)
    out_name = _output_name(layer)

    hyperparams: Dict[str, Any] = {"activation": act}
    if act == "elu":
        hyperparams["alpha"] = float(_get_attr(layer, "activ_param",
                               _get_attr(layer, "elu_alpha", 1.0)))
    if act == "softmax":
        hyperparams["axis"] = int(_get_attr(layer, "axis", -1))

    return {
        "type":        "Activation",
        "name":        layer.name,
        "onnx_op":     onnx_op,
        "inputs":      [in_name],
        "outputs":     [out_name],
        "hyperparams": hyperparams,
        "weights":     {},
        "precision":   _precision(layer),
    }

def _handle_reshape(layer) -> Dict[str, Any]:
    """
    Reshape / Flatten → ONNX Reshape.
    target_shape is stored as a layer attribute; it becomes the second
    input tensor 'shape' in ONNX Reshape (a 1-D int64 initialised tensor).
    """
    in_shape  = _input_shape(layer)
    out_shape = _output_shape(layer)

    # target_shape from attribute; fall back to output shape
    target = _get_attr(layer, "target_shape", None)
    if target is None:
        target = out_shape

    shape_name = f"{layer.name}_shape"
    shape_arr  = np.array(target, dtype=np.int64)

    return {
        "type":    "Reshape",
        "name":    layer.name,
        "onnx_op": "Reshape",
        "inputs":  [_input_name(layer), shape_name],
        "outputs": [_output_name(layer)],
        "hyperparams": {
            "input_shape":  in_shape,
            "target_shape": list(target),
            "allowzero":    0,
        },
        "weights":   {shape_name: shape_arr},
        "precision": _precision(layer),
    }


def _handle_concatenate(layer) -> Dict[str, Any]:
    """
    Concatenate → ONNX Concat.
    hls4ml stores the concatenation axis as 'axis' and input layer names
    as the 'inputs' attribute (list of layer name strings).
    We convert layer names to output tensor names by appending '_out'.
    """
    axis = int(_get_attr(layer, "axis", 1))

    in_names: List[str] = []
    upstream = _get_attr(layer, "inputs", None)
    if upstream and len(upstream) > 1:
        for lname in upstream:
            in_names.append(f"{lname}_out")
    else:
        try:
            for var in layer.get_input_variables():
                in_names.append(_tensor_name(var))
        except Exception:
            in_names = [_input_name(layer)]

    return {
        "type":    "Concatenate",
        "name":    layer.name,
        "onnx_op": "Concat",
        "inputs":  in_names,
        "outputs": [_output_name(layer)],
        "hyperparams": {"axis": axis},
        "weights":     {},
        "precision":   _precision(layer),
    }


def _handle_batchnorm(layer) -> Dict[str, Any]:
    weights  = _get_weights(layer)
    in_name  = _input_name(layer)
    out_name = _output_name(layer)

    scale_key = next((k for k in weights if "scale"  in k.lower()), None)
    bias_key  = next((k for k in weights if "bias"   in k.lower()), None)
    mean_key  = next((k for k in weights if "mean"   in k.lower()), None)
    var_key   = next((k for k in weights if "var"    in k.lower()), None)

    scale_name = f"{layer.name}_scale"
    bias_name  = f"{layer.name}_bias"
    mean_name  = f"{layer.name}_mean"
    var_name   = f"{layer.name}_var"

    eps      = float(_get_attr(layer, "epsilon", 1e-5))
    momentum = float(_get_attr(layer, "momentum", 0.9))

    return {
        "type":    "BatchNorm",
        "name":    layer.name,
        "onnx_op": "BatchNormalization",
        "inputs":  [in_name, scale_name, bias_name, mean_name, var_name],
        "outputs": [out_name],
        "hyperparams": {
            "epsilon":       eps,
            "momentum":      momentum,
            "training_mode": 0,
        },
        "weights": {
            scale_name: weights.get(scale_key),
            bias_name:  weights.get(bias_key),
            mean_name:  weights.get(mean_key),
            var_name:   weights.get(var_key),
        },
        "precision": _precision(layer),
    }


# Dispatch table
_LAYER_HANDLERS = {
    # Generic names
    "InputLayer":           _handle_input,
    "Input":                _handle_input,
    "Dense":                _handle_dense,
    "Activation":           _handle_activation,
    "ReLU":                 _handle_activation,
    "Reshape":              _handle_reshape,
    "Flatten":              _handle_reshape,
    "Concatenate":          _handle_concatenate,
    "Merge":                _handle_concatenate,
    "BatchNormalization":   _handle_batchnorm,
    "BatchNorm":            _handle_batchnorm,
    # Vivado backend
    "VivadoInput":                  _handle_input,
    "VivadoDense":                  _handle_dense,
    "VivadoActivation":             _handle_activation,
    "VivadoParametrizedActivation": _handle_activation,
    "VivadoReLU":                   _handle_activation,
    "VivadoReshape":                _handle_reshape,
    "VivadoFlatten":                _handle_reshape,
    "VivadoConcatenate":            _handle_concatenate,
    "VivadoBatchNorm":              _handle_batchnorm,
    "VivadoBatchNormalization":     _handle_batchnorm,
    # Vitis backend
    "VitisInput":           _handle_input,
    "VitisDense":           _handle_dense,
    "VitisActivation":      _handle_activation,
    # Quartus backend
    "QuartusInput":         _handle_input,
    "QuartusDense":         _handle_dense,
    "QuartusActivation":    _handle_activation,
}


# Public API
def parse_hls4ml_model(hls_model) -> Dict[str, Any]:
    """
    Parse an hls4ml ModelGraph into a model configuration dict.
    """
    layers      : List[Dict[str, Any]] = []
    unsupported : List[str]            = []

    for layer in hls_model.get_layers():
        cls        = type(layer).__name__
        handler_fn = _LAYER_HANDLERS.get(cls)

        if handler_fn is not None:
            layers.append(handler_fn(layer))
        else:
            unsupported.append(f"{layer.name} ({cls})")

    input_shape  = layers[0]["input_shape"] if layers else []
    output_shape: List[int] = []
    hls_layers = list(hls_model.get_layers())
    for last_layer in reversed(hls_layers):
        try:
            s = list(last_layer.get_output_variable().shape)
            if s:
                output_shape = s
                break
        except Exception:
            pass
        try:
            n_out = _get_attr(last_layer, "n_out", None)
            if n_out:
                output_shape = [int(n_out)]
                break
        except Exception:
            pass

    return {
        "model_name":   getattr(hls_model, "project_name", "hls4ml_model"),
        "backend":      getattr(hls_model.config, "_backend", "Vivado"),
        "precision":    "fixed<16,6>",
        "input_shape":  input_shape,
        "output_shape": output_shape,
        "layers":       layers,
        "unsupported":  unsupported,
    }

def parse_hls4ml_model_from_keras(keras_model,
                                   output_dir: Optional[str] = None,
                                   precision: str = "fixed<16,6>",
                                   reuse_factor: int = 1) -> Dict[str, Any]:
    """
    Convenience wrapper: Keras model → hls4ml ModelGraph → config dict.
    """
    try:
        import hls4ml
    except ImportError as e:
        raise ImportError("hls4ml required: pip install hls4ml") from e

    config = hls4ml.utils.config_from_keras_model(
        keras_model,
        granularity="name",
        default_precision=precision,
        default_reuse_factor=reuse_factor,
    )

    _tmp = None
    if output_dir is None:
        _tmp = tempfile.TemporaryDirectory()
        output_dir = _tmp.name

    try:
        hls_model = hls4ml.converters.convert_from_keras_model(
            keras_model,
            hls_config=config,
            output_dir=output_dir,
            backend="Vivado",
        )
        return parse_hls4ml_model(hls_model)
    finally:
        if _tmp is not None:
            _tmp.cleanup()


def parse_hls4ml_model_from_file(filepath: str) -> Dict[str, Any]:
    """
    Load a saved hls4ml model (.fml) from disk and parse it.
    """
    try:
        from hls4ml.converters import load_saved_model
    except ImportError as e:
        raise ImportError("hls4ml required: pip install hls4ml") from e
    hls_model = load_saved_model(filepath)
    return parse_hls4ml_model(hls_model)


def export_config_to_json(config: Dict[str, Any],
                          filepath: str,
                          include_weights: bool = False) -> None:
    """Export the parsed config dict to a JSON file."""
    def _serialise(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        return str(obj)

    data = config if include_weights else {
        k: (v if k != "layers" else
            [{lk: lv for lk, lv in layer.items() if lk != "weights"}
             for layer in v])
        for k, v in config.items()
    }
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2, default=_serialise)


def summarise_config(config: Dict[str, Any]) -> str:
    """Return a human-readable table of the parsed model configuration."""
    lines = [
        f"Model    : {config['model_name']}",
        f"Backend  : {config['backend']}",
        f"Precision: {config['precision']}",
        f"Input    : {config['input_shape']}",
        f"Output   : {config['output_shape']}",
        "",
        f"{'#':<4} {'Type':<18} {'Name':<28} {'ONNX Op':<24} Hyperparams",
        "-" * 90,
    ]
    for i, layer in enumerate(config["layers"]):
        hp_str = "  ".join(
            f"{k}={v}" for k, v in layer["hyperparams"].items()
            if v is not None and k not in ("input_shape", "target_shape")
        )
        lines.append(
            f"{i:<4} {layer['type']:<18} {layer['name']:<28} "
            f"{(layer['onnx_op'] or '-'):<24} {hp_str}"
        )
    if config["unsupported"]:
        lines += ["", "Unsupported layers (no handler):"]
        for u in config["unsupported"]:
            lines.append(f"  - {u}")
    return "\n".join(lines)