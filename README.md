# OSwish

`OSwish` is a PyTorch-based activation function experiment repository. It currently includes the activation function definition, an image classification training script, and additional reproducible experiment utilities.

## Project Files

- `oswish.py`  
  Defines the `OSwish` activation function.

- `train_mnist.py`  
  Trains and evaluates `OSwish` on `FashionMNIST` with a convolutional neural network.

- `additional_experiments.py`  
  Provides reproducible experiments, including classification comparison, statistical analysis, and inference benchmarking.

## OSwish Definition

In the current implementation:

```python
torch.where(x < 0, x * (torch.sin(x) + 1) / (1 + torch.exp(-x)), x)
```

That is:

- when `x >= 0`, the output is `x`
- when `x < 0`, the output is `x * (sin(x) + 1) / (1 + exp(-x))`

## Requirements

Python 3.9+ is recommended. Install the common dependencies with:

```bash
pip install torch torchvision numpy pandas matplotlib scikit-learn scipy statsmodels tqdm opencv-python
```

## Usage

### 1. Train on FashionMNIST

```bash
python train_mnist.py
```

### 2. Run Additional Experiments

Classification examples:

```bash
python additional_experiments.py classification --dataset MNIST --seeds 0 1 2 3 4 5 6 7 8 9
python additional_experiments.py classification --dataset FashionMNIST --seeds 0 1 2 3 4 5 6 7 8 9
```

Statistical analysis example:

```bash
python additional_experiments.py analyze-classification
```

Benchmark example:

```bash
python additional_experiments.py benchmark --device cuda --batch-size 128 --repeats 30
```

## Notes

- This repository currently tracks only the core code files and documentation.
- Datasets, trained weights, visualized outputs, and intermediate result files are not included in version control.
