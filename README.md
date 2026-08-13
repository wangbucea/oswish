# OSwish

`OSwish` 是一个基于 PyTorch 实现的激活函数实验仓库，当前仓库主要包含激活函数定义、图像分类训练脚本，以及一维函数拟合与补充实验脚本。

## 项目文件

- `oswish.py`  
  定义 `OSwish` 激活函数。

- `train_mnist.py`  
  使用卷积神经网络在 `FashionMNIST` 上训练并测试 `OSwish`。

- `MLP.py`  
  使用多层感知机对 `y = sin(x) + x` 进行拟合，并对比 `ReLU`、`Sigmoid`、`LeakyReLU`、`Swish` 与 `OSwish` 的效果。

- `additional_experiments.py`  
  用于开展可复现实验，包括分类对比、统计分析和推理性能基准测试。

## OSwish 形式

在当前实现中：

```python
torch.where(x < 0, x * (torch.sin(x) + 1) / (1 + torch.exp(-x)), x)
```

即：

- 当 `x >= 0` 时，输出为 `x`
- 当 `x < 0` 时，输出为 `x * (sin(x) + 1) / (1 + exp(-x))`

## 环境依赖

建议使用 Python 3.9+，并安装以下常用依赖：

```bash
pip install torch torchvision numpy pandas matplotlib scikit-learn scipy statsmodels tqdm opencv-python
```

## 使用方式

### 1. 训练 FashionMNIST

```bash
python train_mnist.py
```

### 2. 进行一维函数拟合对比

```bash
python MLP.py
```

运行后会输出：

- `预测结果对比.xlsx`
- `预测对比图.png`

### 3. 运行补充实验

分类实验示例：

```bash
python additional_experiments.py classification --dataset MNIST --seeds 0 1 2 3 4 5 6 7 8 9
python additional_experiments.py classification --dataset FashionMNIST --seeds 0 1 2 3 4 5 6 7 8 9
```

统计分析示例：

```bash
python additional_experiments.py analyze-classification
```

基准测试示例：

```bash
python additional_experiments.py benchmark --device cuda --batch-size 128 --repeats 30
```

## 说明

- 当前提交仅包含核心代码文件与说明文档。
- 数据集、训练权重、可视化结果与中间输出文件未纳入此次版本管理。
