"""
explore_hls4ml.py
"""

import os
import tempfile

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"


def explore_hls4ml_conversion():
    """
    Convert a simple Keras model to hls4ml ModelGraph and inspect internals.
    """
    print("=" * 60)
    print("Exercise 3a: hls4ml ModelGraph Exploration")
    print("=" * 60)

    try:
        import numpy as np
        import tensorflow as tf
        import hls4ml
        keras = tf.keras
        print(f"  TensorFlow : {tf.__version__}")
        print(f"  hls4ml     : {hls4ml.__version__}")
    except ImportError as e:
        print(f"  [SKIP] Missing dependency: {e}")
        return

    # Build a model covering all 5 operators required by Exercise 5
    inp = keras.Input(shape=(16,), name="x_input")
    x   = keras.layers.Dense(32, use_bias=True, name="dense1")(inp)
    x   = keras.layers.Activation("relu", name="relu1")(x)
    x   = keras.layers.Dense(16, use_bias=True, name="dense2")(x)
    x   = keras.layers.Activation("elu", name="elu1")(x)
    x   = keras.layers.Reshape((4, 4), name="reshape1")(x)
    x   = keras.layers.Flatten(name="flatten1")(x)
    x1  = keras.layers.Dense(8, name="branch1")(x)
    x2  = keras.layers.Dense(8, name="branch2")(x)
    out = keras.layers.Concatenate(name="concat1")([x1, x2])
    model = keras.Model(inp, out, name="exercise3_model")
    model.summary()

    with tempfile.TemporaryDirectory() as tmp:
        config = hls4ml.utils.config_from_keras_model(
            model, granularity="name",
            default_precision="fixed<16,6>",
            default_reuse_factor=1
        )
        hls_model = hls4ml.converters.convert_from_keras_model(
            model,
            hls_config=config,
            output_dir=os.path.join(tmp, "hls_prj"),
            backend="Vivado",
        )

        print("\n  ModelGraph layer inspection:")
        print(f"  {'#':<4} {'Class':<30} {'Name':<24} Attributes (selected)")
        print("  " + "-" * 80)
        for i, layer in enumerate(hls_model.get_layers()):
            cls  = type(layer).__name__
            name = layer.name
            attrs = {}
            for key in ("n_in", "n_out", "activation", "n_filt",
                        "target_cycles", "reuse_factor"):
                try:
                    attrs[key] = layer.get_attr(key)
                except Exception:
                    pass
            attr_str = "  ".join(f"{k}={v}" for k, v in attrs.items() if v is not None)
            print(f"  {i:<4} {cls:<30} {name:<24} {attr_str}")

        print("\n  Weight inspection for Dense layers:")
        for layer in hls_model.get_layers():
            if "Dense" in type(layer).__name__:
                w_data = layer.get_attr("weight_data")
                b_data = layer.get_attr("bias_data")
                if w_data is not None:
                    import numpy as np
                    w_arr = np.array(w_data)
                    b_arr = np.array(b_data) if b_data is not None else None
                    print(f"    {layer.name} weight : shape={w_arr.shape}  dtype={w_arr.dtype}")
                    if b_arr is not None:
                        print(f"    {layer.name} bias   : shape={b_arr.shape}  dtype={b_arr.dtype}")
                else:
                    print(f"    {layer.name}: no weight_data attribute found")


def explore_layer_type_mapping():
    """
    Document the mapping between hls4ml layer class names and
    SOFIE ONNX operator names — the core of the integration.
    """
    print("\n" + "=" * 60)
    print("Exercise 3b: hls4ml - SOFIE Operator Mapping")
    print("=" * 60)

    mapping = {
        "Dense":         ("Gemm",    "ROperator_Gemm",    "weight[n_out,n_in] + bias[n_out]"),
        "Activation":    ("varies",  "ROperator_Relu/Elu","activation attr determines op"),
        "BatchNorm":     ("BatchNormalization", "ROperator_BatchNormalization", "scale,bias,mean,var"),
        "Conv1D":        ("Conv",    "ROperator_Conv",    "weight[n_filt,n_chan,filt_w]"),
        "Conv2D":        ("Conv",    "ROperator_Conv",    "weight[n_filt,n_chan,fH,fW]"),
        "Reshape":       ("Reshape", "ROperator_Reshape", "target_shape attribute"),
        "Concatenate":   ("Concat",  "ROperator_Concat",  "axis attribute"),
        "Pooling1D":     ("MaxPool/AveragePool", "ROperator_Pool", "pool_size, stride"),
        "Pooling2D":     ("MaxPool/AveragePool", "ROperator_Pool", "pool_size, stride"),
        "SeparableConv1D": ("Conv",  "ROperator_Conv",    "depthwise + pointwise"),
    }

    print(f"\n  {'hls4ml Class':<20} {'ONNX Op':<28} {'SOFIE ROperator':<32} Notes")
    print("  " + "-" * 100)
    for cls, (onnx, sofie, notes) in mapping.items():
        print(f"  {cls:<20} {onnx:<28} {sofie:<32} {notes}")

    print("""
  Key observations:
  1. hls4ml's 'Dense' layer maps directly to SOFIE's ROperator_Gemm
     (weight stored as [n_out, n_in] — transB=1 in ONNX convention)
  2. hls4ml's 'Activation' layer carries an 'activation' attribute
     which determines the ONNX op (Relu, Elu, Sigmoid, Tanh, Softmax)
  3. hls4ml 'Reshape' stores 'target_shape' as a list — maps to
     ONNX Reshape where shape is a second input tensor
  4. hls4ml 'Concatenate' carries 'axis' attribute — maps to ONNX Concat
  5. Precision types (ap_fixed<16,6>) are hls4ml-specific and must be
     stripped or converted when building the SOFIE RModel
    """)


def explore_graph_traversal():
    """
    Demonstrate how to traverse the ModelGraph and extract
    the information needed for parse_hls4ml_model() in Exercise 4.
    """
    print("\n" + "=" * 60)
    print("Exercise 3c: ModelGraph Traversal Strategy")
    print("=" * 60)

    print("""
  ModelGraph traversal API:
    hls_model.get_layers()         → ordered list of Layer objects
    layer.name                     → unique layer name (str)
    type(layer).__name__           → class name e.g. 'VivadoDense', 'VivadoActivation'
    layer.get_attr(key)            → get a named attribute (returns None if absent)
    layer.get_attr("weight_data")  → numpy array of weight values (Vivado backend)
    layer.get_attr("bias_data")    → numpy array of bias values   (Vivado backend)
    layer.get_attr("activation")   → activation string e.g. 'relu', 'elu'
    layer.get_attr("activ_param")  → ELU alpha (VivadoParametrizedActivation)
    layer.get_attr("inputs")       → upstream layer name list (for Concatenate)
    layer.get_input_variable()     → input tensor Variable
    layer.get_output_variable()    → output tensor Variable
    var.shape                      → tensor shape (list[int])
    var.name                       → tensor name (str)

  Note: get_weights_list() returns an empty list for Vivado backend layers.
  Always use get_attr("weight_data") / get_attr("bias_data") instead.

  Integration strategy for Exercise 4:
    parse_hls4ml_model(hls_model) should:
      1. Iterate hls_model.get_layers()
      2. For each layer, dispatch on type(layer).__name__ to a handler
      3. Each handler extracts: name, onnx_op, hyperparams, weights as numpy
      4. Return list of dicts (same pattern as ROOT's Keras/PyTorch parsers)

  Integration strategy for Exercise 5 (bonus):
    hls4ml_to_sofie_rmodel(config) should:
      1. Accept the config dict from parse_hls4ml_model()
      2. Build a SOFIE RModel via PyROOT
      3. Register input tensors via model.AddInputTensorInfo()
      4. Add weight arrays via model.AddInitializedTensor() using
         shared_ptr<void> created with a cppyy.cppdef helper
      5. Add each operator via make_unique + std::move into model.AddOperator()
      6. Return the populated RModel ready for Initialize() + Generate()
    """)


if __name__ == "__main__":
    explore_hls4ml_conversion()
    explore_layer_type_mapping()
    explore_graph_traversal()
    print("\nExercise 3 exploration complete.")
    print("Proceed to Exercise 4 (parse_hls4ml_model.py) and")
    print("Exercise 5 (hls4ml_sofie_bridge.py) for implementations.")