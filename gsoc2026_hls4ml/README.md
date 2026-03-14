# GSoC 2026 — SOFIE × hls4ml Integration

**Organisation:** CERN-HSF  
**Project:** Integrating hls4ml with SOFIE for Fast ML Inference  
**Candidate:** Rahul Gunwani  
**Mentors:** Lorenzo Moneta, Sanjiban Sengupta  

---

## Structure

```
gsoc2026_hls4ml/
├── exercise3_exploration/
│   └── explore_hls4ml.py          # Ex 3: hls4ml API exploration & operator mapping
├── exercise4_parser/
│   ├── parse_hls4ml_model.py      # Ex 4: ModelGraph → config dict parser
│   └── generate_test_models.py    # Helper: build & save Keras + hls4ml test models
├── exercise5_sofie_integration/
│   └── hls4ml_sofie_bridge.py     # Ex 5 (bonus): config dict → SOFIE RModel
├── tests/
│   ├── conftest.py                # Shared fixtures
│   ├── test_parser.py             # Ex 4 tests (parser)
│   └── test_sofie_bridge.py       # Ex 5 tests (SOFIE bridge)
├── docs/
│   └── DESIGN_NOTES.md            # Full design rationale
├── tutorials/
│   └── TMVA_SOFIE_HLS4ML.C        # ROOT macro: end-to-end tutorial
└── requirements.txt
```

---

## Exercises

### Exercise 1 & 2 (Preliminary)
ROOT 6.39 built from source on macOS Apple Silicon with `-Dtmva-sofie=ON`.
All five TMVA/SOFIE tutorials run successfully. See the `gsoc2026-sofie-parser-improvements` branch for the full build setup.

### Exercise 3 — Explore hls4ml
`explore_hls4ml.py` documents:
- Converting a Keras model to a hls4ml `ModelGraph`
- Iterating layers with `get_layers()`, reading attributes and weights
- The mapping between hls4ml layer types and SOFIE ONNX operators
- The integration strategy for Exercises 4 and 5

### Exercise 4 — Parse hls4ml ModelGraph
`parse_hls4ml_model(hls_model)` takes an in-memory `ModelGraph` and returns a structured config dict describing every layer — type, ONNX op, hyperparameters, weight arrays in ONNX layout, and tensor names.

Supported layer types: `InputLayer`, `Dense` (→ Gemm), `Activation` (→ Relu/Elu/Sigmoid/Tanh/Softmax), `Reshape`, `Flatten`, `Concatenate`, `BatchNormalization`.

Convenience wrappers:
- `parse_hls4ml_model_from_keras(keras_model)` — Keras → hls4ml → config
- `parse_hls4ml_model_from_file(path)` — load saved `.fml` → config
- `export_config_to_json(config, path)` — JSON export
- `summarise_config(config)` — human-readable table

### Exercise 5 — SOFIE RModel from hls4ml (Bonus)
`hls4ml_to_sofie_rmodel(config)` builds a SOFIE `RModel` via PyROOT from the config dict produced by Exercise 4.

Supported operators (as required):
| ONNX op | SOFIE ROperator |
|---|---|
| Gemm | ROperator_Gemm |
| Relu | ROperator_Relu |
| Elu | ROperator_Elu |
| Reshape | ROperator_Reshape |
| Concat | ROperator_Concat |

`generate_inference_code(config, output_dir)` runs the full pipeline through to a `.hxx` C++ inference header.

---

## Tests

```bash
pip install -r requirements.txt
pytest tests/ -v
```

Tests require TensorFlow, hls4ml, and ROOT with SOFIE support.  
Tests for Exercise 4 run with TensorFlow + hls4ml only.  
Tests for Exercise 5 additionally require ROOT (`source $ROOTSYS/bin/thisroot.sh`).

---

## Quick start

```python
import tensorflow as tf
import hls4ml
from exercise4_parser.parse_hls4ml_model import parse_hls4ml_model_from_keras
from exercise5_sofie_integration.hls4ml_sofie_bridge import generate_inference_code

# Build a Keras model
keras = tf.keras
model = keras.Sequential([
    keras.layers.Dense(32, activation="relu", input_shape=(16,)),
    keras.layers.Dense(8),
])

# Parse → SOFIE → C++ header
config = parse_hls4ml_model_from_keras(model)
hxx    = generate_inference_code(config, output_dir=".")
print(f"Generated: {hxx}")
```

---

## Related work

This builds on the parser framework developed in the companion branch  
`gsoc2026-sofie-parser-improvements`, which adds Keras and PyTorch operator  
support to SOFIE using the same config-dict → RModel pattern.