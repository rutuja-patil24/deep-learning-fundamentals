# One Neural Network, 10 Implementations

A 3-layer neural network for non-linear regression, built 10 times: from NumPy with hand-written backpropagation, through raw PyTorch and TensorFlow, up to PyTorch Lightning and the Keras high-level APIs. Seeing the same model at every level shows what each framework does for you, and what it hides.

## The problem

Each network learns a non-linear function of three inputs (x1, x2, x3) from 1,000 synthetic samples:

| Notebooks | Target function | Network |
|---|---|---|
| A–B | `y = sin(x1) + cos(x2) + 0.5·x3²` | A: 3 → 10 → 10 → 1 · B: 3 → 10 → 20 → 1 |
| C–J | `y = 2·sin(x1) + 0.5·x2² + 0.3·x3³ + cos(x1·x2) + noise` | 3 → 64 → 32 → 1 |

All hidden layers use ReLU, and the loss is mean squared error.

## The 10 implementations

### From scratch

| # | Notebook | How it works | Colab |
|---|---|---|---|
| A | [NumPy](<a)_Neural_Network_numpy_ipynb.ipynb>) | Forward pass and **backpropagation written by hand**: every gradient (dW, db) computed with the chain rule, He initialization, manual weight updates | [Open](https://colab.research.google.com/drive/1yNOh4qjHn1kUQZp3wzEj4ONY1vLe6J0R?usp=sharing) |
| B | [TensorFlow with `tf.einsum`](<b)_Neural_Network_TensorFlow_Using_Einsum.ipynb>) | No layer classes; matrix math written with `einsum`, gradients from `GradientTape` | [Open](https://colab.research.google.com/drive/1vMS_ewUO12BzTtp_S3qvMDwQfM6SZ2xa?usp=sharing) |

### PyTorch

| # | Notebook | How it works | Colab |
|---|---|---|---|
| C | [Manual layers](<c)_Neural_Network_PyTorch.ipynb>) | Weights as raw tensors with autograd, no `nn.Module` | [Open](https://colab.research.google.com/drive/1A65oQDr54_d7CMW_B08z76s8nKZFf5FW?usp=sharing) |
| D | [`nn.Module` class](<d)_PyTorch_class_based_model.ipynb>) | Standard class-based PyTorch model | [Open](https://colab.research.google.com/drive/1Y1PXaXXs6FD9sJGq8ZxwHBKUZL1Xa4uL?usp=sharing) |
| E | [PyTorch Lightning](<e)_PyTorch_Lightning_–_3_Layer_Neural_Network_for_Non_Linear_Regression.ipynb>) | Training loop handled by a Lightning module and trainer | [Open](https://colab.research.google.com/drive/1DOFFv_N8c5bSgILkZbim5LHtqnc60mCc?usp=sharing) |

### TensorFlow / Keras

| # | Notebook | How it works | Colab |
|---|---|---|---|
| F | [Sequential API](<f)_TensorFlow_Sequential_API.ipynb>) | Layers stacked in a `Sequential` model | [Open](https://colab.research.google.com/drive/17duWTetG06YmnrnpYwmJQRXIXcHPT8oF?usp=sharing) |
| G | [Functional API](<g)_TensorFlow_Functional_API.ipynb>) | Model defined as a graph from inputs to outputs | [Open](https://colab.research.google.com/drive/1-zr99vHS3moC9CW4RmCDWQN-1wo_cbPQ?usp=sharing) |
| H | [Subclassed model](<h)_TensorFlow_Subclassed_Model.ipynb>) | Custom `tf.keras.Model` subclass | [Open](https://colab.research.google.com/drive/1eNFp84oAiKM8tX_YGXySM0_DcroSmWJy?usp=sharing) |
| I | [Low-level variants](<i)_TensorFlow_Low_Level_Variants.ipynb>) | Manual `tf.Variable` weights, `einsum` math and a custom `GradientTape` training loop | [Open](https://colab.research.google.com/drive/10aI28q15XaWNOBn16nQ9RXH8Dc6jukOX?usp=sharing) |
| J | [Without high-level APIs](<j)_Tensorflow_not_using_high_level_api.ipynb>) | Network and training loop built only from TensorFlow primitives | [Open](https://colab.research.google.com/drive/1c2fB8jIp6Pxqew5wc1CGIbTxAXHZtvi9?usp=sharing) |

## Charts in the notebooks

| Chart | Notebooks |
|---|---|
| 3D scatter of the generated data, with the output as color (a "4D" view) | A, B, C, D, F |
| Training loss over epochs | All except E |
| Actual vs. predicted values | C–J |
| 4D view of the model's predictions | C–J |

🎥 **Demo video:** https://youtu.be/sSO63mdE0ZQ

**Before:** [`01-tensor-operations`](../01-tensor-operations) covers the tensor operations used here.
