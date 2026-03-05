# GSoC 2026 — CERN-HSF / ROOT TMVA SOFIE
## Improving the Keras and PyTorch Parsers for ML Inference in SOFIE

**Candidate:** Rahul Gunwani  
**Mentors:** Lorenzo Moneta, Sanjiban Sengupta (CERN-HSF)  
**Branch:** `gsoc2026-sofie-parser-improvements`

---

## Overview

SOFIE (System for Optimised Fast Inference code Emit) is ROOT's ML inference engine.
It parses trained models from Keras, PyTorch, or ONNX into an intermediate representation
and generates optimised C++ header files for low-latency inference in HEP analysis pipelines.

This branch contains solutions for the 2026 GSoC evaluation exercises targeting
the extension of SOFIE's Keras and PyTorch parsers.

---

## Repository Structure

```
gsoc2026/
├── exercise3_exploration/
│   └── explore_sofie_parsers.py
├── exercise4_pytorch_parser/
│   ├── parse_pytorch_layers.py       - core implementation
│   └── generate_test_models.py
├── exercise5_keras_parser/
│   ├── keras_parser_extensions.py    - core implementation (bonus)
│   └── generate_keras_test_models.py
├── tests/
│   ├── conftest.py
│   ├── test_pytorch_parser.py        - 79 tests
│   └── test_keras_parser.py          - 55 tests
├── docs/
│   └── DESIGN_NOTES.md
├── tutorials/
│   └── TMVA_SOFIE_PyTorch_Extended.C
└── requirements.txt
```

---

## Exercises

### Exercise 1 & 2 — Build ROOT and Run TMVA Tutorials

Built ROOT `master` from source on macOS Apple Silicon (M-series) with:

```bash
cmake ~/root \
  -DCMAKE_INSTALL_PREFIX=~/root_install \
  -Dtmva-sofie=ON -Dtmva-pymva=ON \
  -DCMAKE_CXX_STANDARD=17 \
  -DPython3_EXECUTABLE=$(which python3)
cmake --build . -j8
cmake --install .
```

Ran the following TMVA tutorials to understand the existing pipeline:
- `TMVA_Higgs_Classification.py` — DNN classifier on Higgs boson data
- `TMVA_CNN_Classification.py` — CNN with PyKeras and PyTorch backends
- `TMVA_SOFIE_ONNX.py` — PyTorch → ONNX → SOFIE → C++ header
- `TMVA_SOFIE_Keras.py` — Keras → SOFIE → C++ inference code
- `TMVA_SOFIE_Models.py` — Multiple Keras models parsed and compared

### Exercise 3 — Parser Exploration

Studied `tmva/pymva/src/RModelParser_Keras.cxx` and `RModelParser_PyTorch.cxx`.

| Aspect | Keras Parser | PyTorch Parser |
|--------|-------------|----------------|
| Entry point | `SOFIE::PyKeras::Parse()` | `SOFIE::PyTorch::Parse()` |
| Model format | `.h5` / SavedModel | `.pt` TorchScript |
| Operator extraction | Iterates `model.get_config()` | ONNX graph tracing |
| Currently missing | GRU, LSTM, Conv2DTranspose | ELU, MaxPool2D, BN2D, RNN, LSTM, GRU |

See `exercise3_exploration/explore_sofie_parsers.py` for the full findings.

---

### Exercise 4 — PyTorch Layer Parser

**File:** `exercise4_pytorch_parser/parse_pytorch_layers.py`

Implements Python parsing functions for all 6 required layer types.
Each function extracts hyperparameters and weight tensors in both PyTorch
and ONNX orderings, so the C++ `ROperator` can consume them directly.

| Layer | ONNX op | Notable details |
|-------|---------|-----------------|
| `nn.ELU` | `Elu` | `alpha` extracted |
| `nn.MaxPool2d` | `MaxPool` | ONNX pads format `[H_begin,W_begin,H_end,W_end]` |
| `nn.BatchNorm2d` | `BatchNormalization` | Extracts both learnable params and running buffers |
| `nn.RNN` | `RNN` | Multi-layer, bidirectional supported |
| `nn.LSTM` | `LSTM` | Gate order `[i,f,g,o]` → ONNX `[i,o,f,c]` reordering provided |
| `nn.GRU` | `GRU` | Gate order `[r,z,n]` → ONNX `[z,r,h]` reordering provided |

For LSTM and GRU, both `weights` (PyTorch order) and `weights_onnx` (ONNX order)
are returned. The C++ side should use `weights_onnx` directly.

**Usage:**

```python
from exercise4_pytorch_parser.parse_pytorch_layers import parse_model_from_file

parsed = parse_model_from_file("model.pt")
for layer in parsed:
    print(layer["type"], "→", layer["onnx_op"])
    if layer["type"] == "LSTM":
        # Use weights_onnx for ROperator_LSTM — already in ONNX [i,o,f,c] order
        print(layer["weights_onnx"]["weight_ih_l0"])
```

---

### Exercise 5 (BONUS) — Keras Parser Extensions

**File:** `exercise5_keras_parser/keras_parser_extensions.py`

Adds three operators currently missing from `RModelParser_Keras.cxx`.

**GRU** — Keras gate order `[z,r,h]` matches ONNX, so no column reordering is needed.
Handles both `reset_after=True` (separate input/recurrent biases) and `reset_after=False`.
Full ONNX `W[1,3H,D]`, `R[1,3H,H]`, `B[1,6H]` tensors are computed and returned.

**LSTM** — Keras `[i,f,c,o]` differs from ONNX `[i,o,f,c]`. Both orderings are returned
(`kernel`, `kernel_onnx`). Full ONNX `W[1,4H,D]`, `R[1,4H,H]`, `B[1,8H]` tensors included.
Handles `unit_forget_bias` (Keras initialises forget gate bias to 1 by default).

**Conv2DTranspose** — Keras stores kernels as `[kH,kW,C_out,C_in]`, reversed vs Conv2D.
ONNX ConvTranspose expects `[C_in,C_out,kH,kW]`. Both layouts are returned (`kernel`,
`kernel_onnx`). Handles `same`/`valid` padding with correct ONNX `auto_pad` mapping.

---

## Running the Tests

```bash
cd gsoc2026
pip install -r requirements.txt

pytest tests/ -v
# 134 passed
```

The test suite covers:
- **Unit tests** — every field of every parser function
- **ONNX correctness** — gate reordering verified with exact block-position assertions
- **Integration** — `parse_model()` on multi-layer composite models
- **Round-trip** — save to disk → reload → parse → verify weights numerically

---

## Gate Ordering Reference

The most error-prone detail in RNN parser implementation:

| Framework | LSTM gate order | GRU gate order |
|-----------|----------------|----------------|
| PyTorch   | i, f, g, o     | r, z, n        |
| Keras     | i, f, c, o     | z, r, h        |
| ONNX      | i, o, f, c     | z, r, h        |

Keras GRU and ONNX GRU agree. PyTorch disagrees with both for GRU, and all three
disagree for LSTM. See `docs/DESIGN_NOTES.md` for the full reordering derivation.