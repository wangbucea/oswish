import torch
import torch.nn as nn


class OSwish(nn.Module):
    def __init__(self):
        super(OSwish, self).__init__()
        # self.alha = nn.Parameter(torch.tensor([0.]), requires_grad=True)
        # self.beta = nn.Parameter(torch.tensor([0.]), requires_grad=True)

    def forward(self, x):
        # 使用 PyTorch 的函数处理数值问题
        y = torch.where(x < 0, x * (torch.sin(x) + 1) / (1 + torch.exp(-x)), x)
        return y