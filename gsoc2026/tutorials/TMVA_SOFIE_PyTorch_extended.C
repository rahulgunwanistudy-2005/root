/// \file TMVA_SOFIE_PyTorch_Extended.C
/// \ingroup tutorial_tmva
/// \notebook -nodraw
///
/// GSoC 2026 – CERN-HSF / ROOT TMVA SOFIE
/// Exercise 4: Demonstrates parsing PyTorch models containing the newly
/// supported layer types (ELU, MaxPool2D, BatchNorm2D, RNN, LSTM, GRU)
/// via the Python parsing functions in parse_pytorch_layers.py.
///
/// Usage:
///   root -l -b -q TMVA_SOFIE_PyTorch_Extended.C
///
/// \macro_code
/// \author Rahul Gunwani (GSoC 2026 candidate)

#include "TMVA/PyMethodBase.h"
#include <Python.h>
#include <iostream>

void TMVA_SOFIE_PyTorch_Extended()
{
   TMVA::PyMethodBase::PyInitialize();

   std::cout << "\n[1] Generating test PyTorch models ...\n";
   PyRun_SimpleString(R"(
import sys, os, torch
sys.path.insert(0, os.path.join(os.getcwd(), 'exercise4_pytorch_parser'))
from generate_test_models import ELUModel, MaxPool2DModel, BatchNorm2DModel, LSTMModel, GRUModel, save
os.makedirs('models', exist_ok=True)
torch.manual_seed(42)
save(ELUModel().eval(),         'models/model_elu.pt')
save(MaxPool2DModel().eval(),   'models/model_maxpool2d.pt')
save(BatchNorm2DModel().eval(), 'models/model_batchnorm2d.pt')
save(LSTMModel().eval(),        'models/model_lstm.pt')
save(GRUModel().eval(),         'models/model_gru.pt')
)");

   std::cout << "\n[2] Parsing models with parse_pytorch_layers.py ...\n";
   PyRun_SimpleString(R"(
from parse_pytorch_layers import parse_model_from_file, summarise_parsed_layers

models = [
    ('ELU',        'models/model_elu.pt'),
    ('MaxPool2D',  'models/model_maxpool2d.pt'),
    ('BatchNorm2D','models/model_batchnorm2d.pt'),
    ('LSTM',       'models/model_lstm.pt'),
    ('GRU',        'models/model_gru.pt'),
]
for name, path in models:
    print(f'\n--- {name} ---')
    print(summarise_parsed_layers(parse_model_from_file(path)))
)");

   std::cout << "\n[3] Integration note:\n"
             << "    The parsed dicts provide weights in ONNX gate ordering\n"
             << "    (weights_onnx) ready for direct consumption by\n"
             << "    ROperator_LSTM / ROperator_GRU via cppyy/PyROOT.\n\n"
             << "[Done]\n";
}