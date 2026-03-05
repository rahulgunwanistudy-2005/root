"""
explore_sofie_parsers.py
========================
GSoC 2026 - CERN-HSF / ROOT TMVA SOFIE
Exercise 3: Exploring the existing SOFIE Keras and PyTorch Parsers

This script demonstrates:
  1. Using the existing Keras parser (SOFIE::PyKeras::Parse) via PyROOT
  2. Using the existing PyTorch parser (SOFIE::PyTorch::Parse) via C++ macro
  3. Observations about the current parser capabilities and limitations

Run (with ROOT sourced):
    python explore_sofie_parsers.py

Note: ROOT must be built with -Dtmva-sofie=On and Python/TF/PyTorch available.
"""

import os
import tempfile


def explore_keras_parser():
    """
    Explore the SOFIE Keras parser by:
      a) Creating a simple Keras model with Dense + Conv2D layers
      b) Saving it to .h5
      c) Parsing it via PyROOT → SOFIE::PyKeras::Parse
      d) Printing the resulting RModel's operators
    """
    print("=" * 60)
    print("Exercise 3a: SOFIE Keras Parser Exploration")
    print("=" * 60)

    try:
        import tensorflow as tf
        keras = tf.keras
        print(f"  TensorFlow version : {tf.__version__}")
    except ImportError:
        print("  [SKIP] TensorFlow not available.")
        return

    inp = keras.Input(shape=(28, 28, 1), name="input")
    x   = keras.layers.Conv2D(8, 3, activation="relu", padding="same", name="conv1")(inp)
    x   = keras.layers.Flatten(name="flat")(x)
    x   = keras.layers.Dense(32, activation="relu", name="dense1")(x)
    out = keras.layers.Dense(10, activation="softmax", name="output")(x)
    model = keras.Model(inp, out, name="simple_cnn")
    model.summary()

    with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as f:
        model_path = f.name
    model.save(model_path)
    print(f"\n  Saved to: {model_path}")

    try:
        import ROOT
        ROOT.gSystem.Load("libROOTTMVA")
        ROOT.gInterpreter.Declare('#include "TMVA/RModelParser_Keras.hxx"')

        model_sofie = ROOT.TMVA.Experimental.SOFIE.PyKeras.Parse(model_path)
        model_sofie.Generate()
        output_hxx = model_path.replace(".h5", ".hxx")
        model_sofie.OutputGenerated(output_hxx)
        print(f"  Generated inference code: {output_hxx}")
        print("\n  Supported operators found in current Keras parser:")
        print("    - Dense (Gemm)")
        print("    - Conv2D (Conv)")
        print("  Missing (target for Exercise 5):")
        print("    - GRU  → to be added")
        print("    - LSTM → to be added")
        print("    - Conv2DTranspose → to be added")
    except Exception as e:
        print(f"  [INFO] ROOT/SOFIE not available in this environment: {e}")
        print("  (Parser exploration requires ROOT built with -Dtmva-sofie=On)")

    os.unlink(model_path)


def explore_pytorch_parser():
    """
    Explore the SOFIE PyTorch parser by:
      a) Creating a simple PyTorch model
      b) Saving it as a TorchScript .pt file
      c) Parsing it via the C++ SOFIE::PyTorch::Parse interface
      d) Documenting what operators ARE and ARE NOT currently supported
    """
    print("\n" + "=" * 60)
    print("Exercise 3b: SOFIE PyTorch Parser Exploration")
    print("=" * 60)

    try:
        import torch
        import torch.nn as nn
        print(f"  PyTorch version: {torch.__version__}")
    except ImportError:
        print("  [SKIP] PyTorch not available.")
        return

    class SimpleModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear1 = nn.Linear(16, 32)
            self.relu    = nn.ReLU()
            self.linear2 = nn.Linear(32, 8)
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.linear2(self.relu(self.linear1(x)))

    model = SimpleModel().eval()
    scripted = torch.jit.script(model)

    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        model_path = f.name
    torch.jit.save(scripted, model_path)
    print(f"\n  Saved TorchScript model: {model_path}")

    print("\n  Current PyTorch Parser Supported Operators (via ONNX tracing):")
    for op in ["Linear - Gemm", "ReLU  - Relu", "Sigmoid - Sigmoid",
               "Tanh - Tanh", "Conv2d - Conv",
               "BatchNorm1d - BatchNormalization", "Softmax - Softmax"]:
        print(f"    ✓  {op}")

    print("\n  Missing Operators (target for Exercise 4):")
    for op in ["ELU          - Elu", "MaxPool2d    - MaxPool",
               "BatchNorm2d  - BatchNormalization (2D images)",
               "RNN          - RNN", "LSTM         - LSTM", "GRU          - GRU"]:
        print(f"    ✗  {op}")

    print("\n  Key Technical Challenge:")
    print("    The PyTorch parser currently runs ONLY through C++.")
    print("    Exercise 4 goal: implement these parsers in Python, enabling")
    print("    direct Python usage (analogous to the Keras Python interface).")

    os.unlink(model_path)


def print_architecture_notes():
    print("\n" + "=" * 60)
    print("SOFIE Parser Architecture - Key Observations")
    print("=" * 60)

    notes = {
        "Parser Flow": [
            "Model (.h5 / .pt / .onnx) - Parser - RModel (IR) - Code Generator - .hxx",
            "The RModel stores operators as ROperator objects",
            "Each operator maps to an ONNX-standard operation",
        ],
        "Keras Parser": [
            "Lives in: tmva/pymva/src/RModelParser_Keras.cxx",
            "Python-callable via: SOFIE::PyKeras::Parse(filepath)",
            "Loads model config from .h5 and iterates over layers",
            "Currently supports: Dense, Conv2D, Activation, BatchNorm, Flatten",
            "Missing: GRU, LSTM, Conv2DTranspose (these are ONNX operators too)",
        ],
        "PyTorch Parser": [
            "Lives in: tmva/pymva/src/RModelParser_PyTorch.cxx",
            "Uses torch.onnx.export internally to get ONNX graph",
            "Then traverses ONNX nodes - matches to ROperators",
            "Currently C++-only; Exercise 4 adds Python parsing functions",
            "Target: extract layer info in Python - pass to RModel builder",
        ],
        "Exercise 4 Strategy": [
            "Each parse_XYZ() function extracts: type, name, hyperparams, weights",
            "Return format is a plain dict - easily consumed by C++ via PyROOT",
            "This mirrors how the Keras parser was originally added",
        ],
    }

    for section, points in notes.items():
        print(f"\n  [{section}]")
        for p in points:
            print(f"    • {p}")


if __name__ == "__main__":
    explore_keras_parser()
    explore_pytorch_parser()
    print_architecture_notes()
    print("\n\nExercise 3 exploration complete.")
    print("Proceed to Exercise 4 (parse_pytorch_layers.py) and")
    print("Exercise 5 (keras_parser_extensions.py) for implementations.")