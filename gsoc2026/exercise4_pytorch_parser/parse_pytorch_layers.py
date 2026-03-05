"""
parse_pytorch_layers.py
=======================
GSoC 2026 - CERN-HSF / ROOT TMVA SOFIE
Exercise 4: Python parsing functions for PyTorch layers

Implements extraction of the following layers from a PyTorch nn.Module:
  1. ELU          - activation with configurable negative slope
  2. MaxPool2D     - spatial max-pooling
  3. BatchNorm2D   - 2-D batch normalisation
  4. RNN           - vanilla recurrent network
  5. LSTM          - long short-term memory
  6. GRU           - gated recurrent unit

Design
------
Each parse_XYZ() function returns a dict with:
  - PyTorch hyperparameters and weight tensors (raw ordering)
  - ONNX-compatible attributes and reordered weight tensors (weights_onnx)

Gate ordering reference
-----------------------
  Framework   LSTM rows       GRU rows
  ---------   ---------       --------
  PyTorch     i, f, g, o      r, z, n
  ONNX        i, o, f, c  -   z, r, h  -

Both orderings are provided. The C++ ROperator_LSTM/GRU should use
weights_onnx directly without additional reordering.

Author  : Rahul Gunwani (GSoC 2026 candidate)
Mentors : Lorenzo Moneta, Sanjiban Sengupta (CERN-HSF)
"""

from __future__ import annotations

import json
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

#Helper Functions
def _tensor_to_numpy(t: Optional[torch.Tensor]) -> Optional[np.ndarray]:
    if t is None:
        return None
    return t.detach().cpu().float().numpy()

def _tensor_to_list(t: Optional[torch.Tensor]) -> Optional[List]:
    arr = _tensor_to_numpy(t)
    return arr.tolist() if arr is not None else None

def _pair(v) -> Tuple[int, int]:
    if isinstance(v, int):
        return (v, v)
    return (int(v[0]), int(v[1]))


def _reorder_lstm_weights_to_onnx(w: np.ndarray, H: int) -> np.ndarray:
    """
    Reorder LSTM weight rows from PyTorch [i,f,g,o] to ONNX [i,o,f,c].
    w has shape [4*H, ...].
    """
    return np.concatenate([w[0*H:1*H], w[3*H:4*H],
                            w[1*H:2*H], w[2*H:3*H]], axis=0)


def _reorder_gru_weights_to_onnx(w: np.ndarray, H: int) -> np.ndarray:
    """
    Reorder GRU weight rows from PyTorch [r,z,n] to ONNX [z,r,h].
    w has shape [3*H, ...].
    """
    return np.concatenate([w[1*H:2*H], w[0*H:1*H], w[2*H:3*H]], axis=0)


#Layer Parsers
def parse_elu(name: str, module: nn.ELU) -> Dict[str, Any]:
    """
    Parse nn.ELU.
    ELU(x) = x if x > 0, else alpha*(exp(x)-1).
    ONNX op: Elu
    """
    return {
        "type":       "ELU",
        "name":       name,
        "alpha":      float(module.alpha),
        "inplace":    bool(module.inplace),
        "onnx_op":    "Elu",
        "onnx_alpha": float(module.alpha),
    }


def parse_maxpool2d(name: str, module: nn.MaxPool2d) -> Dict[str, Any]:
    """
    Parse nn.MaxPool2d.
    ONNX op: MaxPool
    ONNX pads format: [H_begin, W_begin, H_end, W_end]
    """
    ks = _pair(module.kernel_size)
    st = _pair(module.stride) if module.stride is not None else ks
    pd = _pair(module.padding)
    dl = _pair(module.dilation)

    return {
        "type":           "MaxPool2D",
        "name":           name,
        "kernel_size":    list(ks),
        "stride":         list(st),
        "padding":        list(pd),
        "dilation":       list(dl),
        "ceil_mode":      bool(module.ceil_mode),
        "return_indices": bool(module.return_indices),
        "onnx_op":           "MaxPool",
        "onnx_kernel_shape": list(ks),
        "onnx_strides":      list(st),
        "onnx_pads":         [pd[0], pd[1], pd[0], pd[1]],
        "onnx_dilations":    list(dl),
        "onnx_ceil_mode":    int(module.ceil_mode),
    }


def parse_batchnorm2d(name: str, module: nn.BatchNorm2d) -> Dict[str, Any]:
    """
    Parse nn.BatchNorm2d.

    Two distinct value types:
      - Learnable parameters: weight (gamma), bias (beta) — via named_parameters()
      - Running buffers: running_mean, running_var — NOT parameters, extracted directly

    Both are required for correct inference:
      y = (x - running_mean) / sqrt(running_var + eps) * weight + bias

    ONNX op: BatchNormalization (training_mode=0 for inference)
    """
    return {
        "type":                "BatchNorm2D",
        "name":                name,
        "num_features":        int(module.num_features),
        "eps":                 float(module.eps),
        "momentum":            float(module.momentum) if module.momentum is not None else None,
        "affine":              bool(module.affine),
        "track_running_stats": bool(module.track_running_stats),
        "weight":              _tensor_to_list(module.weight),
        "bias":                _tensor_to_list(module.bias),
        "running_mean":        _tensor_to_list(module.running_mean),
        "running_var":         _tensor_to_list(module.running_var),
        "num_batches_tracked": int(module.num_batches_tracked)
                               if module.num_batches_tracked is not None else None,
        "onnx_op":             "BatchNormalization",
        "onnx_epsilon":        float(module.eps),
        "onnx_momentum":       float(module.momentum) if module.momentum is not None else 0.1,
        "onnx_training_mode":  0,
    }


def parse_rnn(name: str, module: nn.RNN) -> Dict[str, Any]:
    """
    Parse nn.RNN.
    h_t = tanh(x_t @ W_ih^T + b_ih + h_{t-1} @ W_hh^T + b_hh)
    ONNX op: RNN
    """
    raw_weights = {pn: _tensor_to_list(p) for pn, p in module.named_parameters()}

    return {
        "type":          "RNN",
        "name":          name,
        "input_size":    int(module.input_size),
        "hidden_size":   int(module.hidden_size),
        "num_layers":    int(module.num_layers),
        "nonlinearity":  str(module.nonlinearity),
        "bias":          bool(module.bias),
        "batch_first":   bool(module.batch_first),
        "dropout":       float(module.dropout),
        "bidirectional": bool(module.bidirectional),
        "num_directions": 2 if module.bidirectional else 1,
        "weights":       raw_weights,
        "onnx_op":           "RNN",
        "onnx_hidden_size":  int(module.hidden_size),
        "onnx_activations":  ["Tanh"] if module.nonlinearity == "tanh" else ["Relu"],
        "onnx_direction":    "bidirectional" if module.bidirectional else "forward",
    }


def parse_lstm(name: str, module: nn.LSTM) -> Dict[str, Any]:
    """
    Parse nn.LSTM.

    PyTorch gate order: i, f, g, o  (weight rows 0:H, H:2H, 2H:3H, 3H:4H)
    ONNX    gate order: i, o, f, c

    weights      → PyTorch order [i,f,g,o]  (for reference)
    weights_onnx → ONNX order    [i,o,f,c]  ← use for ROperator_LSTM
    ONNX op: LSTM
    """
    H = module.hidden_size
    raw_weights, onnx_weights = {}, {}
    for pn, p in module.named_parameters():
        arr = _tensor_to_numpy(p)
        raw_weights[pn] = arr.tolist()
        onnx_weights[pn] = (_reorder_lstm_weights_to_onnx(arr, H).tolist()
                            if arr.shape[0] == 4 * H else arr.tolist())

    return {
        "type":          "LSTM",
        "name":          name,
        "input_size":    int(module.input_size),
        "hidden_size":   int(module.hidden_size),
        "num_layers":    int(module.num_layers),
        "bias":          bool(module.bias),
        "batch_first":   bool(module.batch_first),
        "dropout":       float(module.dropout),
        "bidirectional": bool(module.bidirectional),
        "proj_size":     int(module.proj_size),
        "num_directions": 2 if module.bidirectional else 1,
        "gate_order_pytorch": ["input", "forget", "cell", "output"],
        "gate_order_onnx":    ["input", "output", "forget", "cell"],
        "weights":       raw_weights,
        "weights_onnx":  onnx_weights,
        "onnx_op":           "LSTM",
        "onnx_hidden_size":  int(module.hidden_size),
        "onnx_direction":    "bidirectional" if module.bidirectional else "forward",
        "onnx_activations":  ["Sigmoid", "Tanh", "Tanh"],
    }


def parse_gru(name: str, module: nn.GRU) -> Dict[str, Any]:
    """
    Parse nn.GRU.

    PyTorch gate order: r, z, n  (weight rows 0:H, H:2H, 2H:3H)
    ONNX    gate order: z, r, h

    weights      → PyTorch order [r,z,n]  (for reference)
    weights_onnx → ONNX order    [z,r,h]  ← use for ROperator_GRU

    Note: Keras GRU uses [z,r,h] which matches ONNX. PyTorch is different.
    ONNX op: GRU, linear_before_reset=1 matches PyTorch behaviour.
    """
    H = module.hidden_size
    raw_weights, onnx_weights = {}, {}
    for pn, p in module.named_parameters():
        arr = _tensor_to_numpy(p)
        raw_weights[pn] = arr.tolist()
        onnx_weights[pn] = (_reorder_gru_weights_to_onnx(arr, H).tolist()
                            if arr.shape[0] == 3 * H else arr.tolist())

    return {
        "type":          "GRU",
        "name":          name,
        "input_size":    int(module.input_size),
        "hidden_size":   int(module.hidden_size),
        "num_layers":    int(module.num_layers),
        "bias":          bool(module.bias),
        "batch_first":   bool(module.batch_first),
        "dropout":       float(module.dropout),
        "bidirectional": bool(module.bidirectional),
        "num_directions": 2 if module.bidirectional else 1,
        "gate_order_pytorch": ["reset", "update", "new"],
        "gate_order_onnx":    ["update", "reset", "hidden"],
        "weights":       raw_weights,
        "weights_onnx":  onnx_weights,
        "onnx_op":                  "GRU",
        "onnx_hidden_size":         int(module.hidden_size),
        "onnx_direction":           "bidirectional" if module.bidirectional else "forward",
        "onnx_activations":         ["Sigmoid", "Tanh"],
        "onnx_linear_before_reset": 1,
    }


# Dispatch Tables
_LAYER_PARSERS: Dict[type, Any] = {
    nn.ELU:         parse_elu,
    nn.MaxPool2d:   parse_maxpool2d,
    nn.BatchNorm2d: parse_batchnorm2d,
    nn.RNN:         parse_rnn,
    nn.LSTM:        parse_lstm,
    nn.GRU:         parse_gru,
}

# Public API
def parse_model(model: nn.Module) -> List[Dict[str, Any]]:
    """
    Walk all named modules in model and parse every supported layer.
    Returns a list of dicts in depth-first (topological) order.
    """
    results = []
    for name, module in model.named_modules():
        parser_fn = _LAYER_PARSERS.get(type(module))
        if parser_fn is not None:
            results.append(parser_fn(name, module))
    return results


def parse_model_from_file(filepath: str,
                          map_location: str = "cpu") -> List[Dict[str, Any]]:
    """
    Load a PyTorch model from filepath and parse it.
    Tries torch.load first (nn.Module saved with torch.save), falls back to
    torch.jit.load for TorchScript .pt files.
    """
    try:
        model = torch.load(filepath, map_location=map_location,
                           weights_only=False)
    except Exception:
        try:
            model = torch.jit.load(filepath, map_location=map_location)
        except Exception as e:
            raise RuntimeError(
                f"Cannot load model from '{filepath}': {e}") from e
    return parse_model(model)


def export_to_json(parsed: List[Dict[str, Any]],
                   filepath: str,
                   include_weights: bool = True) -> None:
    """Export parsed layer info to JSON."""
    skip = {"weights", "weights_onnx"}
    data = parsed if include_weights else \
           [{k: v for k, v in d.items() if k not in skip} for d in parsed]
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2)


def summarise_parsed_layers(parsed: List[Dict[str, Any]]) -> str:
    lines = [f"{'#':<4} {'Type':<14} {'Name':<32} Key Parameters", "-" * 82]
    for i, info in enumerate(parsed):
        ltype = info.get("type", "?")
        lname = (info.get("name") or "<root>")[:31]
        if ltype == "ELU":
            detail = f"alpha={info['alpha']:.4f}"
        elif ltype == "MaxPool2D":
            detail = f"kernel={info['kernel_size']}  stride={info['stride']}  pad={info['padding']}"
        elif ltype == "BatchNorm2D":
            detail = f"features={info['num_features']}  eps={info['eps']:.2e}  affine={info['affine']}"
        elif ltype in ("RNN", "LSTM", "GRU"):
            detail = (f"in={info['input_size']}  hidden={info['hidden_size']}  "
                      f"layers={info['num_layers']}  bidir={info['bidirectional']}")
            if ltype == "RNN":
                detail += f"  nonlin={info['nonlinearity']}"
        else:
            detail = ""
        lines.append(f"{i:<4} {ltype:<14} {lname:<32} {detail}")
    return "\n".join(lines)

#CLI
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python parse_pytorch_layers.py <model.pt> [--json] [--no-weights]")
        sys.exit(1)

    fp     = sys.argv[1]
    inc_w  = "--no-weights" not in sys.argv
    parsed = parse_model_from_file(fp)

    if not parsed:
        print("No supported layers found.")
        sys.exit(0)

    print(f"Parsing: {fp}\n")
    print(summarise_parsed_layers(parsed))
    print(f"\nTotal: {len(parsed)} supported layers")

    if "--json" in sys.argv:
        out = fp.replace(".pt", "_parsed.json")
        export_to_json(parsed, out, include_weights=inc_w)
        print(f"JSON exported to: {out}")