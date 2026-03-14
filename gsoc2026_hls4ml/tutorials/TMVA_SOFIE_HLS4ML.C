/// \file TMVA_SOFIE_HLS4ML.C
/// \ingroup tutorial_tmva
/// \notebook -nodraw
///
/// GSoC 2026 — CERN-HSF / ROOT TMVA SOFIE
/// Tutorial: hls4ml ModelGraph → SOFIE RModel → C++ inference header
///
/// This macro demonstrates the full pipeline:
///   1. Parse a Keras model into an hls4ml ModelGraph (Python side)
///   2. Parse the ModelGraph into a SOFIE config dict via parse_hls4ml_model()
///   3. Instantiate a SOFIE RModel from the config via hls4ml_to_sofie_rmodel()
///   4. Generate a C++ inference header with model.Generate()
///   5. Include and invoke the generated header for inference
///
/// Prerequisites:
///   source $ROOTSYS/bin/thisroot.sh
///   pip install hls4ml tensorflow
///
/// Run:
///   root -l -b -q TMVA_SOFIE_HLS4ML.C
///
/// \macro_output
/// \author Rahul Gunwani (GSoC 2026)

void TMVA_SOFIE_HLS4ML()
{
   using namespace TMVA::Experimental;

   // Step 1: Run the Python pipeline
   // Execute the Python parser and bridge scripts via ROOT's Python interface.
   // This builds a Keras model, converts it to hls4ml, parses it, and
   // generates the SOFIE RModel, which writes out the inference header.

   TString python_script = R"(
import sys, os, tempfile
sys.path.insert(0, os.path.join(os.getcwd(), 'exercise4_parser'))
sys.path.insert(0, os.path.join(os.getcwd(), 'exercise5_sofie_integration'))

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
import hls4ml
from parse_hls4ml_model import parse_hls4ml_model_from_keras, summarise_config
from hls4ml_sofie_bridge import generate_inference_code

keras = tf.keras

# Build a model covering all 5 required Exercise 5 operators
inp = keras.Input(shape=(16,), name='input')
x   = keras.layers.Dense(32, use_bias=True,  name='dense1')(inp)
x   = keras.layers.Activation('relu',        name='relu1')(x)
x   = keras.layers.Dense(16, use_bias=True,  name='dense2')(x)
x   = keras.layers.Activation('elu',         name='elu1')(x)
x   = keras.layers.Reshape((4, 4),           name='reshape1')(x)
x   = keras.layers.Flatten(                  name='flatten1')(x)
x1  = keras.layers.Dense(8, use_bias=True,   name='branch1')(x)
x2  = keras.layers.Dense(8, use_bias=True,   name='branch2')(x)
out = keras.layers.Concatenate(              name='concat1')([x1, x2])
model = keras.Model(inp, out, name='sofie_hls4ml_demo')

# Parse Keras → hls4ml → config dict
config = parse_hls4ml_model_from_keras(model)
print('\n--- Parsed Model Configuration ---')
print(summarise_config(config))

# Build SOFIE RModel and generate C++ header
hxx = generate_inference_code(config, output_dir='.', filename='sofie_hls4ml_demo')
print(f'\nGenerated inference header: {hxx}')
)";

   gROOT->ProcessLine(Form("TPython::Exec(\"%s\");",
      python_script.ReplaceAll("\n", "\\n").ReplaceAll("\"", "\\\"").Data()));

   // ── Step 2: Include and use the generated header ──────────────────────────
   // The generated header provides a Session class that loads weights from
   // the .dat file and exposes an infer() method.

   // Compile the generated header
   if (!gSystem->AccessPathName("sofie_hls4ml_demo.hxx")) {
      gROOT->ProcessLine("#include \"sofie_hls4ml_demo.hxx\"");

      // Run inference with dummy input
      gROOT->ProcessLine(R"(
         TMVA_SOFIE_sofie_hls4ml_demo::Session session("sofie_hls4ml_demo.dat");
         float input_data[16];
         for (int i = 0; i < 16; ++i) input_data[i] = (float)i / 16.f;
         auto output = session.infer(input_data);
         std::cout << "\nInference output (" << output.size() << " values):\n  ";
         for (auto v : output) std::cout << v << " ";
         std::cout << std::endl;
      )");
   } else {
      std::cout << "Note: sofie_hls4ml_demo.hxx not found — "
                << "run the Python step first." << std::endl;
   }

   std::cout << "\nTMVA_SOFIE_HLS4ML tutorial complete." << std::endl;
}