import os
import sys

import pytest

# Ensure src directories are importable
TESTS_DIR = os.path.dirname(__file__)
REPO_DIR  = os.path.dirname(TESTS_DIR)
sys.path.insert(0, os.path.join(REPO_DIR, "exercise4_parser"))
sys.path.insert(0, os.path.join(REPO_DIR, "exercise5_sofie_integration"))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


# TensorFlow or hls4ml availability guard
def _tf_available() -> bool:
    try:
        import tensorflow
        return True
    except ImportError:
        return False


def _hls4ml_available() -> bool:
    try:
        import hls4ml
        return True
    except ImportError:
        return False


def _root_available() -> bool:
    try:
        import ROOT
        ROOT.gSystem.Load("libROOTTMVASofie")
        return True
    except Exception:
        return False


requires_tf     = pytest.mark.skipif(not _tf_available(),     reason="TensorFlow not installed")
requires_hls4ml = pytest.mark.skipif(not _hls4ml_available(), reason="hls4ml not installed")
requires_root   = pytest.mark.skipif(not _root_available(),   reason="ROOT/SOFIE not available")


# Model fixtures
@pytest.fixture(scope="session")
def keras_simple():
    """Simple Dense → ReLU → Dense Keras model."""
    if not _tf_available():
        pytest.skip("TensorFlow not installed")
    import tensorflow as tf
    keras = tf.keras
    inp = keras.Input(shape=(16,), name="x_input")
    x   = keras.layers.Dense(32, use_bias=True, name="dense1")(inp)
    x   = keras.layers.Activation("relu", name="relu1")(x)
    out = keras.layers.Dense(8, use_bias=True, name="dense2")(x)
    return keras.Model(inp, out)


@pytest.fixture(scope="session")
def keras_multiop():
    """Covers all 5 operators: Gemm, ReLU, Elu, Reshape, Concat."""
    if not _tf_available():
        pytest.skip("TensorFlow not installed")
    import tensorflow as tf
    keras = tf.keras
    inp = keras.Input(shape=(16,), name="x_input")
    x   = keras.layers.Dense(32, use_bias=True, name="dense1")(inp)
    x   = keras.layers.Activation("relu", name="relu1")(x)
    x   = keras.layers.Dense(16, use_bias=True, name="dense2")(x)
    x   = keras.layers.Activation("elu",  name="elu1")(x)
    x   = keras.layers.Reshape((4, 4),   name="reshape1")(x)
    x   = keras.layers.Flatten(name="flatten1")(x)
    x1  = keras.layers.Dense(8, use_bias=True, name="branch1")(x)
    x2  = keras.layers.Dense(8, use_bias=True, name="branch2")(x)
    out = keras.layers.Concatenate(name="concat1")([x1, x2])
    return keras.Model(inp, out)


@pytest.fixture(scope="session")
def hls_simple(keras_simple, tmp_path_factory):
    """hls4ml ModelGraph from the simple Keras model."""
    if not _hls4ml_available():
        pytest.skip("hls4ml not installed")
    import hls4ml
    config = hls4ml.utils.config_from_keras_model(
        keras_simple, granularity="name",
        default_precision="fixed<16,6>", default_reuse_factor=1
    )
    tmp = tmp_path_factory.mktemp("hls_simple")
    return hls4ml.converters.convert_from_keras_model(
        keras_simple, hls_config=config,
        output_dir=str(tmp / "simple"),
        backend="Vivado",
    )


@pytest.fixture(scope="session")
def hls_multiop(keras_multiop, tmp_path_factory):
    """hls4ml ModelGraph from the multi-operator Keras model."""
    if not _hls4ml_available():
        pytest.skip("hls4ml not installed")
    import hls4ml
    config = hls4ml.utils.config_from_keras_model(
        keras_multiop, granularity="name",
        default_precision="fixed<16,6>", default_reuse_factor=1
    )
    tmp = tmp_path_factory.mktemp("hls_multiop")
    return hls4ml.converters.convert_from_keras_model(
        keras_multiop, hls_config=config,
        output_dir=str(tmp / "multiop"),
        backend="Vivado",
    )


@pytest.fixture(scope="session")
def config_simple(hls_simple):
    """Parsed config dict from the simple hls4ml model."""
    from parse_hls4ml_model import parse_hls4ml_model
    return parse_hls4ml_model(hls_simple)


@pytest.fixture(scope="session")
def config_multiop(hls_multiop):
    """Parsed config dict from the multi-op hls4ml model."""
    from parse_hls4ml_model import parse_hls4ml_model
    return parse_hls4ml_model(hls_multiop)