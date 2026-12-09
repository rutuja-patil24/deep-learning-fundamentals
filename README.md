# Deep Learning Fundamentals

From tensors to working neural networks in **TensorFlow** and **PyTorch**. Part 1 covers the tensor operations that deep learning is built on. Part 2 builds the same 3-layer neural network **10 different ways**, from NumPy with hand-written backpropagation up to the high-level Keras and PyTorch Lightning APIs.

**Tech:** Python · NumPy · TensorFlow 2 / Keras · PyTorch · PyTorch Lightning · einsum / einops · Matplotlib · Plotly · Google Colab

---

## Part 1: Tensor operations

Folder: [`01-tensor-operations`](01-tensor-operations)

| # | Notebook | Topics | Colab |
|---|---|---|---|
| 1 | [Basic Tensor Operations](01-tensor-operations/01_Basic_Tensor_Operations.ipynb) | Scalars, vectors, matrices, shapes, indexing, reshaping, broadcasting, ragged and string tensors | [Open](https://colab.research.google.com/drive/1ASp2L1EdQIETeAP0tbbY_BoHsSO8s4Z4?usp=sharing) |
| 2 | [Tensor Basics](01-tensor-operations/02_Tensor_Basics.ipynb) | NumPy compatibility, GPU placement, `tf.data` datasets | [Open](https://colab.research.google.com/drive/1F09RQ8RbxIAkg3f9znXfx_npmbGX6hGR?usp=sharing) |
| 3 | [TensorFlow Fundamentals](01-tensor-operations/03_TensorFlow_Fundamentals.ipynb) | Core TensorFlow operations | [Open](https://colab.research.google.com/drive/1oC-uYw0tClA5AkFwYopobGtrokoFvVc3?usp=sharing) |
| 4 | [Tensor Operations in PyTorch](01-tensor-operations/04_Tensor_Operations_in_Pytorch.ipynb) | Math, indexing, reshaping, broadcasting, matrix ops, `torch.einsum` and `einops` | [Open](https://colab.research.google.com/drive/1qrvPcc_cKWxMvAdS09JZlQuxOQeodf99?usp=sharing) |
| 5 | [Einsum in TensorFlow](01-tensor-operations/05_Einsum_Operations_in_TensorFlow.ipynb) | `tf.einsum` for compact tensor algebra | [Open](https://colab.research.google.com/drive/1DMtKg9281y_drGfzrAqs6N74BsNst9RK?usp=sharing) |

---

## Part 2: One neural network, 10 implementations

Folder: [`02-neural-network-10-ways`](02-neural-network-10-ways)

Each notebook trains a 3-layer neural network to learn a non-linear function of three inputs (x1, x2, x3), using synthetic data:

- Notebooks A–B: `y = sin(x1) + cos(x2) + 0.5·x3²`
- Notebooks C–J: `y = 2·sin(x1) + 0.5·x2² + 0.3·x3³ + cos(x1·x2) + noise`

The notebooks plot the training loss, actual vs. predicted values, and "4D" views of the data and predictions (three inputs on the axes, output as color).

| # | Implementation | What it shows | Colab |
|---|---|---|---|
| A | [NumPy from scratch](<02-neural-network-10-ways/a)_Neural_Network_numpy_ipynb.ipynb>) | Forward pass and **backpropagation written by hand**: every gradient computed manually | [Open](https://colab.research.google.com/drive/1yNOh4qjHn1kUQZp3wzEj4ONY1vLe6J0R?usp=sharing) |
| B | [TensorFlow with `tf.einsum`](<02-neural-network-10-ways/b)_Neural_Network_TensorFlow_Using_Einsum.ipynb>) | No layer classes; matrix math with `einsum`, gradients from `GradientTape` | [Open](https://colab.research.google.com/drive/1vMS_ewUO12BzTtp_S3qvMDwQfM6SZ2xa?usp=sharing) |
| C | [PyTorch, manual layers](<02-neural-network-10-ways/c)_Neural_Network_PyTorch.ipynb>) | Weights as raw tensors, no `nn.Module` | [Open](https://colab.research.google.com/drive/1A65oQDr54_d7CMW_B08z76s8nKZFf5FW?usp=sharing) |
| D | [PyTorch `nn.Module`](<02-neural-network-10-ways/d)_PyTorch_class_based_model.ipynb>) | Class-based model, the standard PyTorch style | [Open](https://colab.research.google.com/drive/1Y1PXaXXs6FD9sJGq8ZxwHBKUZL1Xa4uL?usp=sharing) |
| E | [PyTorch Lightning](<02-neural-network-10-ways/e)_PyTorch_Lightning_–_3_Layer_Neural_Network_for_Non_Linear_Regression.ipynb>) | Training loop handled by Lightning | [Open](https://colab.research.google.com/drive/1DOFFv_N8c5bSgILkZbim5LHtqnc60mCc?usp=sharing) |
| F | [Keras Sequential API](<02-neural-network-10-ways/f)_TensorFlow_Sequential_API.ipynb>) | Simplest high-level Keras model | [Open](https://colab.research.google.com/drive/17duWTetG06YmnrnpYwmJQRXIXcHPT8oF?usp=sharing) |
| G | [Keras Functional API](<02-neural-network-10-ways/g)_TensorFlow_Functional_API.ipynb>) | Model defined as a graph of layers | [Open](https://colab.research.google.com/drive/1-zr99vHS3moC9CW4RmCDWQN-1wo_cbPQ?usp=sharing) |
| H | [Keras subclassed model](<02-neural-network-10-ways/h)_TensorFlow_Subclassed_Model.ipynb>) | Custom `tf.keras.Model` subclass | [Open](https://colab.research.google.com/drive/1eNFp84oAiKM8tX_YGXySM0_DcroSmWJy?usp=sharing) |
| I | [TensorFlow low-level](<02-neural-network-10-ways/i)_TensorFlow_Low_Level_Variants.ipynb>) | Manual variables and `einsum`, custom training loop | [Open](https://colab.research.google.com/drive/10aI28q15XaWNOBn16nQ9RXH8Dc6jukOX?usp=sharing) |
| J | [TensorFlow without high-level APIs](<02-neural-network-10-ways/j)_Tensorflow_not_using_high_level_api.ipynb>) | Network and training loop built from TensorFlow primitives | [Open](https://colab.research.google.com/drive/1c2fB8jIp6Pxqew5wc1CGIbTxAXHZtvi9?usp=sharing) |

🎥 **Demo video:** https://youtu.be/sSO63mdE0ZQ

### Example results (PyTorch `nn.Module`, notebook D)

| Actual vs. predicted | 4D view of predictions |
|---|---|
| ![Actual vs predicted values](images/pytorch-actual-vs-predicted.png) | ![4D prediction visualization](images/pytorch-4d-predictions.png) |

---

## Running the notebooks

Open any notebook in Google Colab and run all cells. They use synthetic data, so no downloads are needed.

Completed for CMPE 258 (Deep Learning), MS Software Engineering, San José State University (Spring 2025).
