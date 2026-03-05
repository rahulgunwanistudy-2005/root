"""
keras_parser_extensions.py
===========================
GSoC 2026 - CERN-HSF / ROOT TMVA SOFIE
Exercise 5 (BONUS): Enhancing the SOFIE Keras Parser

Adds parsing support for three operators missing from RModelParser_Keras.cxx:
  • GRU            - ONNX GRU operator
  • LSTM           - ONNX LSTM operator
  • Conv2DTranspose - ONNX ConvTranspose operator

Gate ordering reference
-----------------------
  Framework   LSTM gate order    GRU gate order
  ---------   ---------------    --------------
  Keras       i, f, c, o         z, r, h
  PyTorch     i, f, g, o         r, z, n
  ONNX        i, o, f, c  -      z, r, h  - (Keras GRU == ONNX GRU)

Conv2DTranspose weight layout
------------------------------
  Keras: [kH, kW, out_channels, in_channels]  - reversed vs Conv2D
  ONNX:  [in_channels, out_channels, kH, kW]
  Transposition: np.transpose(w, (3, 2, 0, 1))

Author  : Rahul Gunwani (GSoC 2026 candidate)
Mentors : Lorenzo Moneta, Sanjiban Sengupta (CERN-HSF)
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import numpy as np

# Helpers
def _w(arr: np.ndarray) -> List:
    return arr.tolist()

def _cfg(layer) -> Dict[str, Any]:
    return layer.get_config()

def _pair(v) -> List[int]:
    if isinstance(v, (list, tuple)):
        return [int(v[0]), int(v[1])]
    return [int(v), int(v)]


def _reorder_keras_lstm_to_onnx(w: np.ndarray, units: int) -> np.ndarray:
    """
    Reorder LSTM weight matrix columns from Keras [i,f,c,o] to ONNX [i,o,f,c].
    w has shape [*, 4*units].
    """
    U = units
    return np.concatenate([w[:, 0*U:1*U], w[:, 3*U:4*U],
                            w[:, 1*U:2*U], w[:, 2*U:3*U]], axis=1)


def _reorder_keras_lstm_bias_to_onnx(b: np.ndarray, units: int) -> np.ndarray:
    """Reorder LSTM bias vector from Keras [i,f,c,o] to ONNX [i,o,f,c]."""
    U = units
    return np.concatenate([b[0*U:1*U], b[3*U:4*U], b[1*U:2*U], b[2*U:3*U]])


def _keras_conv2dt_kernel_to_onnx(w: np.ndarray) -> np.ndarray:
    """
    Transpose Conv2DTranspose kernel from Keras [kH,kW,C_out,C_in]
    to ONNX [C_in, C_out, kH, kW].
    """
    return w.transpose(3, 2, 0, 1)

# GRU parser
def parse_keras_gru(layer) -> Dict[str, Any]:
    """
    Parse a tf.keras.layers.GRU layer.

    Keras GRU gate order [z,r,h] matches ONNX [z,r,h] — no column reordering
    needed. However PyTorch GRU uses [r,z,n] which differs from both.

    Weight tensors (reset_after=True, default):
      [0] kernel           [input_dim, 3*units]  cols: z,r,h
      [1] recurrent_kernel [units,     3*units]  cols: z,r,h
      [2] bias             [2, 3*units]  row0=input_bias, row1=recurrent_bias

    Weight tensors (reset_after=False):
      [0] kernel, [1] recurrent_kernel, [2] bias [3*units]
    """
    cfg     = _cfg(layer)
    weights = layer.get_weights()

    units       = int(cfg["units"])
    use_bias    = bool(cfg.get("use_bias", True))
    reset_after = bool(cfg.get("reset_after", True))
    go_bwd      = bool(cfg.get("go_backwards", False))

    kernel     = weights[0]
    rec_kernel = weights[1]

    bias_inp = bias_rec = None
    if use_bias:
        if reset_after:
            bias_inp, bias_rec = weights[2][0], weights[2][1]
        else:
            bias_inp = weights[2]

    # ONNX tensors: W[1,3H,input_dim], R[1,3H,H], B[1,6H]
    onnx_W = kernel.T[np.newaxis]
    onnx_R = rec_kernel.T[np.newaxis]
    if use_bias and bias_inp is not None:
        rb = bias_rec if bias_rec is not None else np.zeros(units)
        onnx_B = np.concatenate([bias_inp, rb])[np.newaxis]
    else:
        onnx_B = None

    return {
        "type":              "GRU",
        "name":              layer.name,
        "units":             units,
        "activation":        cfg.get("activation", "tanh"),
        "recurrent_activation": cfg.get("recurrent_activation", "sigmoid"),
        "use_bias":          use_bias,
        "reset_after":       reset_after,
        "go_backwards":      go_bwd,
        "return_sequences":  bool(cfg.get("return_sequences", False)),
        "return_state":      bool(cfg.get("return_state", False)),
        "dropout":           float(cfg.get("dropout", 0.0)),
        "recurrent_dropout": float(cfg.get("recurrent_dropout", 0.0)),
        # Keras GRU [z,r,h] == ONNX GRU [z,r,h]
        "gate_order_keras":  ["update", "reset", "new"],
        "gate_order_onnx":   ["update", "reset", "hidden"],
        "kernel":            _w(kernel),
        "recurrent_kernel":  _w(rec_kernel),
        "bias":              _w(bias_inp) if bias_inp is not None else None,
        "recurrent_bias":    _w(bias_rec) if bias_rec is not None else None,
        # ONNX-formatted tensors — use these for ROperator_GRU
        "onnx_W":            _w(onnx_W),
        "onnx_R":            _w(onnx_R),
        "onnx_B":            _w(onnx_B) if onnx_B is not None else None,
        "input_dim":         int(kernel.shape[0]),
        "kernel_shape":      list(kernel.shape),
        "rec_kernel_shape":  list(rec_kernel.shape),
        "onnx_op":                  "GRU",
        "onnx_hidden_size":         units,
        "onnx_direction":           "reverse" if go_bwd else "forward",
        "onnx_activations":         ["Sigmoid", "Tanh"],
        "onnx_linear_before_reset": int(reset_after),
    }

# LSTM parser
def parse_keras_lstm(layer) -> Dict[str, Any]:
    """
    Parse a tf.keras.layers.LSTM layer.

    Keras gate order [i,f,c,o] differs from ONNX [i,o,f,c].
    Both orderings are provided; use *_onnx fields for ROperator_LSTM.

    Weight tensors:
      [0] kernel           [input_dim, 4*units]  cols: i,f,c,o
      [1] recurrent_kernel [units,     4*units]  cols: i,f,c,o
      [2] bias             [4*units]             (when use_bias=True)
    """
    cfg     = _cfg(layer)
    weights = layer.get_weights()

    units    = int(cfg["units"])
    use_bias = bool(cfg.get("use_bias", True))
    go_bwd   = bool(cfg.get("go_backwards", False))

    kernel     = weights[0]
    rec_kernel = weights[1]
    bias       = weights[2] if use_bias else None

    kernel_onnx     = _reorder_keras_lstm_to_onnx(kernel,     units)
    rec_kernel_onnx = _reorder_keras_lstm_to_onnx(rec_kernel, units)
    bias_onnx       = _reorder_keras_lstm_bias_to_onnx(bias, units) if bias is not None else None

    # ONNX B = [Wb (4H) | Rb (4H)]; Keras only stores Wb, Rb is zeroed.
    onnx_W = kernel_onnx.T[np.newaxis]
    onnx_R = rec_kernel_onnx.T[np.newaxis]
    onnx_B = np.concatenate([bias_onnx, np.zeros(4*units, dtype=np.float32)])[np.newaxis] \
             if bias_onnx is not None else None

    return {
        "type":              "LSTM",
        "name":              layer.name,
        "units":             units,
        "activation":        cfg.get("activation", "tanh"),
        "recurrent_activation": cfg.get("recurrent_activation", "sigmoid"),
        "use_bias":          use_bias,
        "unit_forget_bias":  bool(cfg.get("unit_forget_bias", True)),
        "go_backwards":      go_bwd,
        "return_sequences":  bool(cfg.get("return_sequences", False)),
        "return_state":      bool(cfg.get("return_state", False)),
        "dropout":           float(cfg.get("dropout", 0.0)),
        "recurrent_dropout": float(cfg.get("recurrent_dropout", 0.0)),
        # Keras [i,f,c,o] vs ONNX [i,o,f,c] — reordering is critical
        "gate_order_keras":  ["input", "forget", "cell", "output"],
        "gate_order_onnx":   ["input", "output", "forget", "cell"],
        "kernel":            _w(kernel),
        "recurrent_kernel":  _w(rec_kernel),
        "bias":              _w(bias) if bias is not None else None,
        # ONNX-reordered weights — use these for ROperator_LSTM
        "kernel_onnx":           _w(kernel_onnx),
        "recurrent_kernel_onnx": _w(rec_kernel_onnx),
        "bias_onnx":             _w(bias_onnx) if bias_onnx is not None else None,
        "onnx_W":            _w(onnx_W),
        "onnx_R":            _w(onnx_R),
        "onnx_B":            _w(onnx_B) if onnx_B is not None else None,
        "input_dim":         int(kernel.shape[0]),
        "kernel_shape":      list(kernel.shape),
        "rec_kernel_shape":  list(rec_kernel.shape),
        "onnx_op":           "LSTM",
        "onnx_hidden_size":  units,
        "onnx_direction":    "reverse" if go_bwd else "forward",
        "onnx_activations":  ["Sigmoid", "Tanh", "Tanh"],
    }

# Conv2DTranspose parser
def parse_keras_conv2dtranspose(layer) -> Dict[str, Any]:
    """
    Parse a tf.keras.layers.Conv2DTranspose layer.

    Keras kernel shape: [kH, kW, out_ch, in_ch]  (reversed vs Conv2D)
    ONNX kernel shape:  [in_ch, out_ch, kH, kW]
    Transposition: np.transpose(w, (3, 2, 0, 1))

    Both layouts are provided; use kernel_onnx for ROperator_ConvTranspose.
    """
    cfg     = _cfg(layer)
    weights = layer.get_weights()

    padding      = str(cfg.get("padding", "valid")).lower()
    use_bias     = bool(cfg.get("use_bias", True))
    kernel_keras = weights[0]
    kernel_onnx  = _keras_conv2dt_kernel_to_onnx(kernel_keras)

    return {
        "type":            "Conv2DTranspose",
        "name":            layer.name,
        "filters":         int(cfg["filters"]),
        "kernel_size":     _pair(cfg["kernel_size"]),
        "strides":         _pair(cfg["strides"]),
        "padding":         padding,
        "output_padding":  _pair(cfg.get("output_padding") or [0, 0]),
        "data_format":     str(cfg.get("data_format", "channels_last")).lower(),
        "dilation_rate":   _pair(cfg.get("dilation_rate", [1, 1])),
        "activation":      str(cfg.get("activation", "linear")),
        "use_bias":        use_bias,
        # Keras layout [kH,kW,C_out,C_in]
        "kernel":          _w(kernel_keras),
        "kernel_shape":    list(kernel_keras.shape),
        "bias":            _w(weights[1]) if use_bias else None,
        # ONNX layout [C_in,C_out,kH,kW] — use for ROperator_ConvTranspose
        "kernel_onnx":       _w(kernel_onnx),
        "kernel_onnx_shape": list(kernel_onnx.shape),
        "onnx_op":             "ConvTranspose",
        "onnx_kernel_shape":   _pair(cfg["kernel_size"]),
        "onnx_strides":        _pair(cfg["strides"]),
        "onnx_pads":           [0, 0, 0, 0],
        "onnx_auto_pad":       "SAME_UPPER" if padding == "same" else "NOTSET",
        "onnx_output_padding": _pair(cfg.get("output_padding") or [0, 0]),
        "onnx_dilations":      _pair(cfg.get("dilation_rate", [1, 1])),
        "onnx_group":          1,
    }

# Dispatcher
_KERAS_PARSERS: Dict[str, Any] = {
    "GRU":             parse_keras_gru,
    "LSTM":            parse_keras_lstm,
    "Conv2DTranspose": parse_keras_conv2dtranspose,
}


def parse_keras_layer(layer) -> Optional[Dict[str, Any]]:
    """Dispatch to the correct parser. Returns None for unsupported layers."""
    parser_fn = _KERAS_PARSERS.get(type(layer).__name__)
    return parser_fn(layer) if parser_fn else None


def parse_keras_model(model) -> List[Dict[str, Any]]:
    """Parse all supported layers in a Keras model."""
    return [info for layer in model.layers
            if (info := parse_keras_layer(layer)) is not None]


def parse_keras_model_from_file(filepath: str) -> List[Dict[str, Any]]:
    """Load a Keras model from .h5 or SavedModel path and parse it."""
    try:
        import tensorflow as tf
    except ImportError as e:
        raise ImportError("TensorFlow required: pip install tensorflow") from e
    return parse_keras_model(tf.keras.models.load_model(filepath))


def export_to_json(parsed: List[Dict[str, Any]],
                   filepath: str,
                   include_weights: bool = True) -> None:
    """Export parsed layer info to JSON."""
    skip = {"kernel", "recurrent_kernel", "bias", "recurrent_bias",
            "kernel_onnx", "recurrent_kernel_onnx", "bias_onnx",
            "onnx_W", "onnx_R", "onnx_B"}
    data = parsed if include_weights else \
           [{k: v for k, v in d.items() if k not in skip} for d in parsed]
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2)


def summarise_keras_layers(parsed: List[Dict[str, Any]]) -> str:
    lines = [f"{'#':<4} {'Type':<20} {'Name':<32} Key Parameters", "-" * 82]
    for i, info in enumerate(parsed):
        ltype = info.get("type", "?")
        lname = (info.get("name") or "?")[:31]
        if ltype in ("GRU", "LSTM"):
            detail = f"units={info['units']}  return_seq={info['return_sequences']}"
        elif ltype == "Conv2DTranspose":
            detail = (f"filters={info['filters']}  kernel={info['kernel_size']}  "
                      f"stride={info['strides']}  onnx_kernel={info['kernel_onnx_shape']}")
        else:
            detail = ""
        lines.append(f"{i:<4} {ltype:<20} {lname:<32} {detail}")
    return "\n".join(lines)