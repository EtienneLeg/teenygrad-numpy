# teenygrad — Minimal Tensor & Autograd Engine in NumPy

A lightweight deep learning framework built from scratch in pure **Python / NumPy**, implementing a lazy-evaluated buffer, a reverse-mode automatic differentiation engine, a `Tensor` API with broadcasting, and neural network primitives. The final pipeline trains and evaluates an MLP on a toy digit classification dataset.

## Architecture

```text
LazyBuffer (NumPy-backed ops: unary, binary, reduce, reshape, expand, permute)
      │
      ▼
  Function (forward/backward definitions & graph context)
      │
      ▼
   Tensor (API, broadcasting, topological sort, reverse-mode autograd)
      │
      ▼
 Neural Net (Linear, MLP, SGD, cross-entropy loss, training loop)
```

## Key Features Implemented

* **Lazy Buffer Execution (`LazyBuffer`)**: Element-wise operations (unary/binary), reductions (`sum`, `max`), and movement/view operations (`reshape`, `expand`, `permute`).
* **Reverse-Mode Autograd (`Function` & `Tensor`)**:
  * Automatic graph tracking via `apply` and forward/backward implementations for `Neg`, `ReLU`, `Log`, `Exp`, `Sqrt`, `Sigmoid`, `Add`, `Sub`, `Mul`, `Div`, `Sum`, `Max`, `Reshape`, `Expand`, and `Permute`.
  * Gradient propagation via **topological sort** (`build_topological_order` & `backward`).
  * **Broadcasting support** in binary operations and gradient reduction in the backward pass.
* **Numerical Stability & Losses**: `matmul_2d`, `transpose`, `softmax`, `log_softmax`, and `sparse_categorical_cross_entropy`.
* **Training Primitives**: `Linear` layer, `MLP`, `sgd_step`, `zero_grad`, accuracy tracking, and end-to-end training/evaluation loops.

## Quickstart

```bash
python scaffold.py
```

## Tech Stack

* Python, NumPy (no PyTorch/TensorFlow dependencies)
