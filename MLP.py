import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
from oswish import OSwish

# 生成原始数据
x = np.arange(-10, 10, 0.1)
y = np.sin(x) + x

# 数据预处理
scaler_x = MinMaxScaler((-1, 1))
scaler_y = MinMaxScaler((-1, 1))
x_scaled = scaler_x.fit_transform(x.reshape(-1, 1))
y_scaled = scaler_y.fit_transform(y.reshape(-1, 1))

# 转换为PyTorch张量
x_tensor = torch.tensor(x_scaled, dtype=torch.float32).view(-1, 1, 1)
y_tensor = torch.tensor(y_scaled, dtype=torch.float32).view(-1, 1, 1)
dataset = TensorDataset(x_tensor, y_tensor)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)


# LSTM模型
class LSTMModel(nn.Module):
    def __init__(self, activation_fn, input_size=1, hidden_size=32, output_size=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.activation = activation_fn
        self.lstm2 = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.activation2 = activation_fn
        self.fc = nn.Linear(hidden_size, output_size)

        self.out = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            activation_fn,
            nn.Linear(hidden_size, 2*hidden_size),
            activation_fn,
            nn.Linear(2*hidden_size, 1),
        )

    def forward(self, x):
        out = self.out(x)
        return out


# 训练配置
activations = {
    'Relu': nn.ReLU(),
    'Sigmoid': nn.Sigmoid(),
    'LeakyRelu': nn.LeakyReLU(0.01),
    'Swish': nn.SiLU(),
    'OSwish': OSwish()
}

# 训练并保存最终预测结果
results = {'x': x, 'y_true': y}
models = {}

for name, activation in activations.items():
    # 初始化模型
    model = LSTMModel(activation_fn=activation)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # 训练循环
    for epoch in range(1000):
        for inputs, targets in dataloader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

    # 保存训练好的模型
    models[name] = model

    # 生成最终预测
    with torch.no_grad():
        pred = model(x_tensor)
        pred_denorm = scaler_y.inverse_transform(pred.numpy().reshape(-1, 1))
        results[f'y_pred_{name}'] = pred_denorm.flatten()

# 保存结果到Excel
pd.DataFrame(results).to_excel('预测结果对比.xlsx', index=False)

# 可视化对比
plt.figure(figsize=(15, 8))
main_ax = plt.gca()

# 绘制主图
main_ax.plot(results['x'], results['y_true'],
         label='True Data',
         linewidth=3,
         color='black',
         alpha=0.8)

colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
line_styles = ['-', '--', '-.', ':', '-']
for idx, (name, color) in enumerate(zip(activations.keys(), colors)):
    main_ax.plot(results['x'], results[f'y_pred_{name}'],
             label=f'{name} Prediction',
             linestyle=line_styles[idx % 5],
             color=color,
             alpha=0.9,
             linewidth=2)

main_ax.set_title('Model Predictions vs True Data', fontsize=14)
main_ax.set_xlabel('x', fontsize=12)
main_ax.set_ylabel('y', fontsize=12)
main_ax.legend(fontsize=10, loc='upper left')
main_ax.grid(True, alpha=0.3)
main_ax.set_xlim(-10, 10)

# 添加放大区域（兼容旧版本的方式）
axins = main_ax.inset_axes([0.25, 0.5, 0.3, 0.3])
axins.plot(results['x'], results['y_true'], color='black', linewidth=2)
for name, color in zip(activations.keys(), colors):
    axins.plot(results['x'], results[f'y_pred_{name}'], color=color, linewidth=1.5)
axins.set_xlim(5, 8)
axins.set_ylim(5, 14)
axins.grid(True, alpha=0.3)

# 添加边框连接线（替代indicate_inset_zoom）
main_ax.indicate_inset_zoom(axins, edgecolor="gray")  # 如果仍然报错请注释掉这一行

plt.tight_layout()
plt.savefig('预测对比图.png', dpi=300, bbox_inches='tight')
plt.show()