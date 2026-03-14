# Design Notes — hls4ml × SOFIE Integration
**GSoC 2026 · CERN-HSF · ROOT TMVA SOFIE**
*Rahul Gunwani — Mentors: Lorenzo Moneta, Sanjiban Sengupta*

---

## Overview

This project integrates hls4ml with SOFIE (System for Optimized Fast Inference
code Emit) so that ML models parsed by hls4ml can generate C++ inference
functions via SOFIE's existing code-generation pipeline.

The implementation follows the same parser-generator architecture used by
SOFIE's existing Keras and PyTorch parsers: a Python-side parser extracts
layer configuration and weights from the source framework's in-memory
representation, and a bridge layer instantiates the corresponding SOFIE
ROperator objects via PyROOT.

---

## Exercise 3 — hls4ml Architecture

### ModelGraph traversal

hls4ml converts a Keras/PyTorch/ONNX model into a `ModelGraph` object where
layers are represented as typed objects (Dense, Activation, Reshape, etc.).
The traversal API is:

```python
for layer in hls_model.get_layers():
    cls    = type(layer).__name__   # 'Dense', 'Activation', …
    attrs  = layer.get_attr(key)    # named attribute access
    w_list = layer.get_weights_list()  # WeightVariable objects
    in_var = layer.get_input_variable()
    out_var = layer.get_output_variable()
```

### Precision types

hls4ml uses fixed-point precision strings (`ap_fixed<16,6>`) for all tensors.
SOFIE only operates on floating-point types, so weight arrays are cast to
`float32` during the parsing step and precision strings are preserved as
informational metadata only.

---

## Exercise 4 — Parser Design

### Config dict schema

`parse_hls4ml_model()` returns a dict with the following structure:

```
{
  model_name   : str,
  backend      : str,
  precision    : str,
  input_shape  : list[int],
  output_shape : list[int],
  layers       : [
    {
      type        : str,            # hls4ml class name
      name        : str,            # unique layer name
      onnx_op     : str | None,     # target ONNX operator
      inputs      : list[str],      # input tensor names (including weight names)
      outputs     : list[str],      # output tensor names
      hyperparams : dict,           # operator attributes
      weights     : {name: ndarray},# weight arrays in ONNX layout
      precision   : str,            # hls4ml precision (informational)
    },
    …
  ],
  unsupported  : list[str],         # layer names with no handler
}
```

### Operator mapping

| hls4ml class | ONNX op | Key design decision |
|---|---|---|
| Dense | Gemm | Weights stored as [n_out, n_in]; transB=1 in ONNX convention — no transposition needed |
| Activation(relu) | Relu | No parameters |
| Activation(elu) | Elu | alpha extracted from layer attr (default 1.0) |
| Reshape / Flatten | Reshape | target_shape stored as int64 initializer tensor (second input per ONNX Reshape spec) |
| Concatenate | Concat | axis attribute; all input variable names collected via get_input_variables() |
| BatchNorm | BatchNormalization | scale, bias, mean, var extracted as separate initializers |

### Weight layout

hls4ml may store Dense weights as either `[n_in, n_out]` or `[n_out, n_in]`
depending on the version. The parser detects the shape and transposes if
necessary so that the output is always `[n_out, n_in]` — consistent with
ONNX Gemm with `transB=1`.

---

## Exercise 5 — SOFIE Bridge Design

### PyROOT interface pattern

The bridge follows the same sequence used in `RModelParser_Keras.cxx`:

```python
model = SOFIE.RModel("model_name")
model.AddInputTensorInfo(name, ETensorType.FLOAT, shape_vec)
model.AddInitializedTensor[ETensorType.FLOAT](name, shape, n, ptr)
model.AddOperator(std::move(op))
model.AddOutputTensorNameList(names_vec)
model.Initialize()
model.Generate()
model.OutputGenerated("output.hxx")
```

### Tensor name convention

Tensor names mirror the Keras parser convention:
- `<layerName>_weight` — weight matrix
- `<layerName>_bias` — bias vector
- `<layerName>_shape` — shape tensor for Reshape (int64)
- `<layerName>_out` — output tensor of each operator

### Operator builder dispatch

A `_OPERATOR_BUILDERS` dict maps ONNX op names to builder functions:

```python
_OPERATOR_BUILDERS = {
    "Gemm":    _build_gemm,
    "Relu":    _build_relu,
    "Elu":     _build_elu,
    "Reshape": _build_reshape,
    "Concat":  _build_concat,
}
```

Unsupported operators emit a `warnings.warn()` and are skipped — the
remaining graph is still built correctly. This matches the graceful
degradation behaviour of the existing Keras parser.

### Reshape int64 initializer

ONNX Reshape requires the target shape as a second input tensor of type INT64.
The bridge adds this as an initialized tensor using `ETensorType.INT64` before
registering the ROperator_Reshape, consistent with how the ONNX parser handles
this case.

---

## Integration architecture diagram

```
  Keras / PyTorch model
          │
          ▼
    hls4ml.converters
          │
          ▼
    ModelGraph  ──── get_layers() ──── Layer objects
          │                                 │
          │                         attrs / weights
          ▼
  parse_hls4ml_model()         ← Exercise 4
          │
          ▼
     config dict
    {layers: [...]}
          │
          ▼
  hls4ml_to_sofie_rmodel()     ← Exercise 5
          │
          ▼
     SOFIE RModel  (via PyROOT)
          │
          ▼
  model.Generate() → .hxx + .dat
          │
          ▼
  C++ inference:  Session s("model.dat"); s.infer(input);
```

---

## Testing strategy

Tests are split into two files:

**test_parser.py** (Exercise 4):
- Config structure and field completeness
- Correct `onnx_op` mapping for all layer types
- Weight shape verification (Dense: [n_out, n_in], Bias: [n_out])
- Weight dtype is float32 (ONNX standard)
- Tensor names are non-empty and unique
- JSON export round-trip
- `summarise_config()` output

**test_sofie_bridge.py** (Exercise 5):
- RModel is returned for simple and multi-op models
- Individual operator tests for all 5 required types
- `Initialize()` and `Generate()` run without error
- `OutputGenerated()` writes a .hxx file
- Generated header contains SOFIE namespace and `infer()`
- Unsupported operators warn rather than raise

---

## Limitations and future work

1. **Quantization** — hls4ml fixed-point precision (`ap_fixed<16,6>`) is
   discarded. Future work could add a SOFIE quantization pass.

2. **Conv layers** — hls4ml Conv1D/Conv2D are implemented in the parser
   (with correct ONNX weight layout) but SOFIE ROperator_Conv support
   via PyROOT is not yet exercised; this is left for the coding period.

3. **Batch size** — SOFIE requires an explicit batch size at parse time
   (following the Keras parser convention). The bridge hard-codes batch=1;
   this should be exposed as a parameter.

4. **Multi-input models** — The bridge currently handles a single input
   tensor. Multi-input support follows naturally from the existing tensor
   name infrastructure.