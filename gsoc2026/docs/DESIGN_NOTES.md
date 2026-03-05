# Design Notes
## GSoC 2026 - SOFIE Keras & PyTorch Parser Improvements

---

## 1. Architecture overview

```
    .pt / .h5
        │
        |
  ┌─────────────────┐
  │  Python Parser  │  - Exercise 4 (PyTorch) / Exercise 5 (Keras)
  │  (this work)    │
  └────────┬────────┘
           │  dict { type, name, hyperparams, weights[], weights_onnx[] }
           |
  ┌─────────────────┐
  │  RModel (IR)    │  - TMVA::Experimental::SOFIE::RModel
  │  ROperator_*    │
  └────────┬────────┘
           │
           |
  ┌─────────────────┐
  │  Code Generator │  - model.hxx (C++ inference header)
  └─────────────────┘
```

---

## 2. Why Python parsing for PyTorch?

The existing C++ PyTorch parser (`RModelParser_PyTorch.cxx`) works by:
1. Loading the `.pt` file via TorchScript
2. Calling `torch.onnx.export` internally to get an ONNX computation graph
3. Traversing ONNX nodes and mapping them to `ROperator` objects

This works for simple feedforward networks but has limitations:
- RNN/LSTM/GRU in ONNX export mode produce complex subgraphs that are hard to map
- No interactive Python inspection of the parsing process
- Adding new operators requires C++ changes and a ROOT rebuild

**The Exercise 4 approach** adds a standalone Python layer that:
- Directly inspects `nn.Module` structure (not the ONNX graph)
- Extracts semantic information (gate matrices, running stats, etc.) at the right level of abstraction
- Returns a clean dict with weights in both PyTorch and ONNX orderings, so the C++ RModel builder can consume them directly via PyROOT without any extra reordering

This is exactly how the Keras parser already works (it calls Python from C++), and we're extending the same pattern to PyTorch.

---

## 3. Gate ordering — the critical LSTM/GRU detail

This is the most error-prone part of implementing RNN parsers. A wrong gate ordering produces completely incorrect inference results that are hard to debug. Both parsers handle this automatically.

### LSTM

 Framework | Weight matrix gate order 

 **PyTorch** | i, f, g, o (input, forget, cell, output) 
 **Keras**   | i, f, c, o |
 **ONNX**    | i, o, f, c  - target for SOFIE ROperator_LSTM 

PyTorch's `weight_ih_l0` has shape `[4*hidden_size, input_size]` where:
- Rows `0…H-1`   → input gate (i)
- Rows `H…2H-1`  → forget gate (f)
- Rows `2H…3H-1` → cell gate (g)
- Rows `3H…4H-1` → output gate (o)

The parser does this reordering automatically and provides both orderings:

```python
info["weights"]
info["weights_onnx"]
```

The reordering swaps row blocks of shape `[H, *]`:

```python
i_block = w[0*H : 1*H]   
f_block = w[1*H : 2*H]   
g_block = w[2*H : 3*H]   
o_block = w[3*H : 4*H]   

w_onnx = np.concatenate([i_block, o_block, f_block, g_block], axis=0)
```

The same reordering applies to `weight_hh`, `bias_ih`, and `bias_hh`.

For the Keras LSTM parser, the gate order is `[i, f, c, o]` (columns, not rows),
and the reordering is identical but applied along the column axis.

### GRU

 Framework | Weight matrix gate order

 **PyTorch**            | r, z, n (reset, update, new/candidate)
 **Keras** (reset_after=True) | z, r, h (update, reset, new)
 **ONNX**               | z, r, h ← target for SOFIE ROperator_GRU

Keras and ONNX agree on GRU gate order. PyTorch disagrees — reset (r) and update (z) are **swapped**.

```python
r_block = w[0*H : 1*H]
z_block = w[1*H : 2*H]
n_block = w[2*H : 3*H]

w_onnx = np.concatenate([z_block, r_block, n_block], axis=0)
```

Again, both `weights` (PyTorch order) and `weights_onnx` (ONNX order) are provided.

---

## 4. BatchNorm2D — parameters vs. running statistics

`BatchNorm2d` has two distinct types of stored values that are easy to confuse:

 Type | Names | Updated by | Extracted via

 **Learnable parameters** | `weight` (γ), `bias` (β) | Gradient descent | `module.named_parameters()` 
 **Running buffers** | `running_mean`, `running_var` | Exponential moving average during training | `module.running_mean`, `module.running_var` 

Both are required for correct inference:

```
y = (x - running_mean) / sqrt(running_var + eps) * weight + bias
```

The running statistics are NOT `nn.Parameter` objects, so they do **not** appear
in `model.parameters()`. They are registered buffers. The parser extracts them
explicitly via `module.running_mean` and `module.running_var`.

Edge cases handled:
- `affine=False` - `weight` and `bias` are `None`
- `track_running_stats=False` - `running_mean` and `running_var` are `None`

---

## 5. Conv2DTranspose weight layout

Keras stores Conv2DTranspose weights differently from Conv2D:

 Layer | Keras weight shape |
 Conv2D          | `[kH, kW, in_channels, out_channels]` |
 Conv2DTranspose | `[kH, kW, out_channels, in_channels]` - reversed! |

ONNX `ConvTranspose` expects: `[in_channels, out_channels/group, kH, kW]`

The required transposition:
```python
onnx_weight = keras_weight.transpose(3, 2, 0, 1)
```

The parser provides both:
```python
info["kernel"] 
info["kernel_onnx"]  
```

The correctness of this transposition is verified in `test_keras_parser.py` by
applying the inverse transposition and checking we recover the original.

---

## 6. ONNX tensor formats for RNN operators

For direct consumption by SOFIE's `ROperator_LSTM` and `ROperator_GRU`, the
parsers also compute the full ONNX-formatted weight tensors:

### LSTM
```
onnx_W  shape: [num_directions, 4*hidden_size, input_size]   # W matrices
onnx_R  shape: [num_directions, 4*hidden_size, hidden_size]  # R matrices
onnx_B  shape: [num_directions, 8*hidden_size]               # W bias + R bias
```

### GRU
```
onnx_W  shape: [num_directions, 3*hidden_size, input_size]
onnx_R  shape: [num_directions, 3*hidden_size, hidden_size]
onnx_B  shape: [num_directions, 6*hidden_size]
```

These match the ONNX operator spec exactly, so the C++ side can pass them
directly to the ROperator constructor without additional reshaping.

---

## 7. Test strategy

Tests are written with `pytest` and grouped into four categories:

1. **Unit tests** — each parser function in isolation, checking every individual field
2. **ONNX correctness tests** — verify gate reordering block positions with exact assertions (most critical)
3. **Integration tests** — `parse_model()` on composite `nn.Module` / Keras Model instances
4. **Round-trip tests** — serialize to disk, reload, parse, verify numeric values are preserved

Total: **134 tests, 134 passing**.

The ONNX correctness tests are the most important — they use controlled inputs
(distinct constant values per gate block) to verify that each block lands in the
correct position after reordering.

---

## 8. Compatibility notes

- The Keras parser requires TensorFlow ≤ 2.16 with Keras 2 API.
  TF 2.16+ switched to Keras 3 which has a different weight API.
  See ROOT issue #15309 for context.

- The PyTorch parser is tested with PyTorch ≥ 2.0.
  Round-trip tests use `torch.save`/`torch.load` (not deprecated `torch.jit`)
  to preserve `nn.Module` structure through serialisation.

- All parsers are Python 3.8+ compatible.

- Tested on macOS Apple Silicon (M-series) with ROOT 6.39.01 built from source.