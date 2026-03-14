from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import numpy as np


# PyROOT import helper
def _import_root():
    """Import ROOT and return the SOFIE namespace, raising clearly on failure."""
    try:
        import ROOT
        ROOT.gSystem.Load("libROOTTMVASofie")
        SOFIE = ROOT.TMVA.Experimental.SOFIE
        return ROOT, SOFIE
    except ImportError as e:
        raise ImportError(
            "PyROOT not found. Ensure ROOT is built with -Dtmva-sofie=ON "
            "and sourced (source $ROOTSYS/bin/thisroot.sh)."
        ) from e
    except Exception as e:
        raise RuntimeError(f"Failed to load SOFIE library: {e}") from e


def _init_cppyy_helpers():
    import cppyy
    cppyy.cppdef("""
    #include <memory>
    #include <vector>
    std::shared_ptr<void> sofie_make_float_shared(std::vector<float> v) {
        float* data = new float[v.size()];
        std::copy(v.begin(), v.end(), data);
        return std::shared_ptr<void>(data, std::default_delete<float[]>());
    }
    std::shared_ptr<void> sofie_make_int64_shared(std::vector<long long> v) {
        long long* data = new long long[v.size()];
        std::copy(v.begin(), v.end(), data);
        return std::shared_ptr<void>(data, std::default_delete<long long[]>());
    }
    """)


_cppyy_helpers_initialised = False


def _ensure_helpers():
    global _cppyy_helpers_initialised
    if not _cppyy_helpers_initialised:
        _init_cppyy_helpers()
        _cppyy_helpers_initialised = True


def _add_initialized_tensor(ROOT, SOFIE, model, name: str, arr: np.ndarray):
    """
    Add a numpy array as an initialized (weight) tensor to the RModel.
    SOFIE API: AddInitializedTensor(name, ETensorType, shape, shared_ptr<void>)
    """
    import cppyy
    _ensure_helpers()
    arr_f32 = arr.astype(np.float32).flatten()
    shape   = ROOT.std.vector["size_t"](list(arr.shape))
    vec     = ROOT.std.vector["float"](arr_f32.tolist())
    sp      = cppyy.gbl.sofie_make_float_shared(vec)
    model.AddInitializedTensor(name, SOFIE.ETensorType.FLOAT, shape, sp)


def _add_initialized_tensor_int64(ROOT, SOFIE, model, name: str, arr: np.ndarray):
    """Add an int64 array as an initialized tensor (used for Reshape shape)."""
    import cppyy
    _ensure_helpers()
    arr_i64 = arr.astype(np.int64).flatten()
    shape   = ROOT.std.vector["size_t"]([len(arr_i64)])
    vec     = ROOT.std.vector["long long"](arr_i64.tolist())
    sp      = cppyy.gbl.sofie_make_int64_shared(vec)
    model.AddInitializedTensor(name, SOFIE.ETensorType.INT64, shape, sp)


def _add_operator(ROOT, SOFIE, model, op, op_type_str: str):
    """
    Wrap an ROperator object in a unique_ptr and call model.AddOperator().
    PyROOT requires std::make_unique + std::move for unique_ptr arguments.
    """
    import cppyy
    up = cppyy.gbl.std.make_unique[op_type_str](op)
    model.AddOperator(cppyy.gbl.std.move(up))


# Operator builders
def _build_gemm(ROOT, SOFIE, model, layer: Dict[str, Any]):
    """
    Dense → ROperator_Gemm.

    SOFIE ROperator_Gemm(alpha, beta, transA, transB, nameX, nameW, nameB, nameY)
    transB=1 because weights are stored as [n_out, n_in].
    """
    hp      = layer["hyperparams"]
    inputs  = layer["inputs"]
    outputs = layer["outputs"]

    name_x = inputs[0]
    name_w = inputs[1] if len(inputs) > 1 else f"{layer['name']}_weight"
    name_b = inputs[2] if len(inputs) > 2 else ""
    name_y = outputs[0]

    # Add weight initializer
    w = layer["weights"].get(name_w)
    if w is not None:
        _add_initialized_tensor(ROOT, SOFIE, model, name_w, w)

    # Add bias initializer (optional)
    b = layer["weights"].get(name_b) if name_b else None
    if b is not None:
        _add_initialized_tensor(ROOT, SOFIE, model, name_b, b)

    op = SOFIE.ROperator_Gemm["float"](
        float(hp.get("alpha",  1.0)),
        float(hp.get("beta",   1.0)),
        int(hp.get("transA", 0)),
        int(hp.get("transB", 1)),
        name_x, name_w, name_b, name_y,
    )
    _add_operator(ROOT, SOFIE, model, op,
                  "TMVA::Experimental::SOFIE::ROperator_Gemm<float>")


def _build_relu(ROOT, SOFIE, model, layer: Dict[str, Any]):
    """Activation(relu) → ROperator_Relu."""
    op = SOFIE.ROperator_Relu["float"](
        layer["inputs"][0],
        layer["outputs"][0],
    )
    _add_operator(ROOT, SOFIE, model, op,
                  "TMVA::Experimental::SOFIE::ROperator_Relu<float>")


def _build_elu(ROOT, SOFIE, model, layer: Dict[str, Any]):
    """
    Activation(elu) → ROperator_Elu.
    alpha defaults to 1.0 per ONNX spec.
    """
    alpha = float(layer["hyperparams"].get("alpha", 1.0))
    op = SOFIE.ROperator_Elu["float"](
        alpha,
        layer["inputs"][0],
        layer["outputs"][0],
    )
    _add_operator(ROOT, SOFIE, model, op,
                  "TMVA::Experimental::SOFIE::ROperator_Elu<float>")


def _build_reshape(ROOT, SOFIE, model, layer: Dict[str, Any]):
    """
    Reshape / Flatten → ROperator_Reshape.
    Constructor: ROperator_Reshape(ReshapeOpMode, int attr_value,
                                   string nameData, string nameShape, string nameOutput)
    ReshapeOpMode::Reshape = 0 for standard Reshape.
    The target shape tensor is added as an int64 initializer (second input).
    """
    inputs  = layer["inputs"]
    outputs = layer["outputs"]

    name_data   = inputs[0]
    name_shape  = inputs[1] if len(inputs) > 1 else f"{layer['name']}_shape"
    name_output = outputs[0]

    shape_arr = layer["weights"].get(name_shape)
    if shape_arr is None:
        shape_arr = np.array(
            layer["hyperparams"].get("target_shape", []), dtype=np.int64
        )

    # Add shape tensor as INT64 initializer
    _add_initialized_tensor_int64(ROOT, SOFIE, model, name_shape, shape_arr)

    # ReshapeOpMode::Reshape = 0; allowzero maps to attr_value
    allowzero  = int(layer["hyperparams"].get("allowzero", 0))
    reshape_mode = SOFIE.ReshapeOpMode.Reshape

    op = SOFIE.ROperator_Reshape(
        reshape_mode,
        allowzero,
        name_data,
        name_shape,
        name_output,
    )
    _add_operator(ROOT, SOFIE, model, op,
                  "TMVA::Experimental::SOFIE::ROperator_Reshape")


def _build_concat(ROOT, SOFIE, model, layer: Dict[str, Any]):
    """
    Concatenate → ROperator_Concat.
    Constructor: ROperator_Concat(vector<string> inputs, int axis, int newAxis, string output)
    newAxis=0 matches ONNX Concat default behaviour.
    """
    axis    = int(layer["hyperparams"].get("axis", 1))
    new_axis = 0

    input_names_vec = ROOT.std.vector["std::string"]()
    for n in layer["inputs"]:
        input_names_vec.push_back(n)

    op = SOFIE.ROperator_Concat(
        input_names_vec,
        axis,
        new_axis,
        layer["outputs"][0],
    )
    _add_operator(ROOT, SOFIE, model, op,
                  "TMVA::Experimental::SOFIE::ROperator_Concat")


# Dispatch table
_OPERATOR_BUILDERS = {
    "Gemm":   _build_gemm,
    "Relu":   _build_relu,
    "Elu":    _build_elu,
    "Reshape": _build_reshape,
    "Concat": _build_concat,
}


# Public API
def hls4ml_to_sofie_rmodel(config: Dict[str, Any]):
    """
    Build a SOFIE RModel from the config dict returned by parse_hls4ml_model().

    Parameters
    ----------
    config : dict
        Output of parse_hls4ml_model() or parse_hls4ml_model_from_keras().

    Returns
    -------
    ROOT.TMVA.Experimental.SOFIE.RModel
        A fully populated RModel object ready for Initialize() / Generate().

    Raises
    ------
    ImportError  — ROOT / SOFIE not available
    RuntimeError — unsupported operator encountered
    """
    ROOT, SOFIE = _import_root()
    model = SOFIE.RModel(config["model_name"])

    layers = config["layers"]

    # Step 1: register input tensor(s)
    input_layer = next((l for l in layers if l["type"] == "Input"), None)
    if input_layer is None:
        raise RuntimeError("No Input layer found in config.")

    input_shape_vec = ROOT.std.vector["size_t"]()
    # Prepend batch dimension of 1
    input_shape_vec.push_back(1)
    for dim in input_layer["input_shape"]:
        input_shape_vec.push_back(int(dim))

    model.AddInputTensorInfo(
        input_layer["outputs"][0],
        ROOT.TMVA.Experimental.SOFIE.ETensorType.FLOAT,
        input_shape_vec,
    )

    # Step 2: add operators for all non-input layers
    skipped: List[str] = []
    for layer in layers:
        onnx_op = layer.get("onnx_op")
        if onnx_op is None:
            continue  # Input layer — already handled
        builder = _OPERATOR_BUILDERS.get(onnx_op)
        if builder is None:
            skipped.append(f"{layer['name']} (onnx_op={onnx_op})")
            continue
        builder(ROOT, SOFIE, model, layer)

    if skipped:
        import warnings
        warnings.warn(
            f"The following layers had no SOFIE builder and were skipped:\n"
            + "\n".join(f"  {s}" for s in skipped),
            stacklevel=2,
        )

    # Step 3: register output tensor name(s)
    output_names = ROOT.std.vector["std::string"]()
    # The output is the last non-input layer's first output tensor
    for layer in reversed(layers):
        if layer.get("onnx_op") is not None and layer["outputs"]:
            output_names.push_back(layer["outputs"][0])
            break
    model.AddOutputTensorNameList(output_names)

    return model


def generate_inference_code(config: Dict[str, Any],
                             output_dir: str = ".",
                             filename: Optional[str] = None) -> str:
    """
    Full pipeline: config dict → RModel → C++ inference header.

    Parameters
    ----------
    config     : dict   — output of parse_hls4ml_model()
    output_dir : str    — directory to write .hxx and .dat files
    filename   : str    — base name for output files (default: model_name)

    Returns
    -------
    str  — path to the generated .hxx header file
    """
    model    = hls4ml_to_sofie_rmodel(config)
    fname    = filename or config["model_name"]
    hxx_path = os.path.join(output_dir, f"{fname}.hxx")

    model.Initialize()
    model.Generate()
    model.OutputGenerated(hxx_path)

    return hxx_path