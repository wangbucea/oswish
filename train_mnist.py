import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
import cv2
from tqdm import tqdm
from oswish import OSwish

torch.manual_seed(42)
torch.cuda.manual_seed(42)
torch.cuda.manual_seed_all(42)
np.random.seed(42)



def check_periodicity(image_path):
    # 读取图像并转换为灰度图像
    # img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img = image_path
    # 检查图像是否为空
    if img is None:
        raise ValueError("无法读取图像，请检查图像路径。")

    # 对图像进行傅里叶变换
    f = np.fft.fft2(img.detach().cpu().numpy())
    fshift = np.fft.fftshift(f)  # 将零频率分量移动到中心

    # 计算幅度谱（取绝对值并对数化以增强显示）
    magnitude_spectrum = np.log(np.abs(fshift) + 1)

    # 可视化幅度谱
    plt.figure(figsize=(10, 10))
    plt.imshow(magnitude_spectrum, cmap='gray')
    plt.title("Fourier Transform of the Image")
    plt.colorbar()
    plt.show()

    # 判断频谱中是否存在明显的周期性
    # 通过检查频谱的集中性（如果频谱中有明显的集中区域，说明可能存在周期性）
    threshold = 0.1 * np.max(magnitude_spectrum)  # 设置阈值
    periodic_points = np.sum(magnitude_spectrum > threshold)

    if periodic_points > (img.shape[0] * img.shape[1] * 0.05):  # 如果有超过5%的像素点的幅度大于阈值
        print(periodic_points, img.shape[0] * img.shape[1] * 0.05)
        return True
    else:
        return False

class Sinusoid(nn.Module):
    def __init__(self):
        super(Sinusoid, self).__init__()
    def forward(self, x):
        return torch.sin(x)

class SineReLU(nn.Module):
    """
        Parametric Variational Linear Units (PVLUs) in Deep Convolutional Networks
    """
    def __init__(self):
        super(SineReLU, self).__init__()
        self.alha = nn.Parameter(torch.tensor([0.]), requires_grad=True)
    def forward(self, x):
        y = torch.where(x <= 0, x, self.alha*(torch.sin(x) - torch.cos(x)))
        return y

class GCU(nn.Module):
    """
     Biologically Inspired Oscillating Activation Functions
     Can Bridge the Performance Gap between Biological
     and Arti cial Neurons
    """
    def __init__(self):
        super(GCU, self).__init__()
    def forward(self, x):
        return x*torch.cos(x)

class SSU(nn.Module):
    """
     Biologically Inspired Oscillating Activation Functions
     Can Bridge the Performance Gap between Biological
     and Arti cial Neurons
    """
    def __init__(self):
        super(SSU, self).__init__()
    def forward(self, x):
        return torch.pi*torch.sinc(x - torch.pi)

class x2cos(nn.Module):
    """
     Biologically Inspired Oscillating Activation Functions
     Can Bridge the Performance Gap between Biological
     and Arti cial Neurons
    """
    def __init__(self):
        super(x2cos, self).__init__()
    def forward(self, x):
        return x**2 * torch.cos(x)

class DSU(nn.Module):
    """
     Biologically Inspired Oscillating Activation Functions
     Can Bridge the Performance Gap between Biological
     and Arti cial Neurons
    """
    def __init__(self):
        super(DSU, self).__init__()
    def forward(self, x):
        return 0.5*torch.pi*(torch.sinc(x-torch.pi)-torch.sinc(x+torch.pi))

class sinp(nn.Module):
    """
     Biologically Inspired Oscillating Activation Functions
     Can Bridge the Performance Gap between Biological
     and Arti cial Neurons
    """
    def __init__(self):
        super(sinp, self).__init__()
    def forward(self, x):
        return torch.sin(x) - x

class sinLU(nn.Module):
    """
     sinLU
    """
    def __init__(self):
        super(sinLU, self).__init__()
    def forward(self, x):
        return (x + torch.sin(x))*torch.sigmoid(x)

# 定义卷积神经网络
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.ac = OSwish()
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.MaxPool2d(2),
            self.ac,
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.MaxPool2d(2),
            self.ac,
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.MaxPool2d(2),
            self.ac,
            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, padding=1),
            nn.MaxPool2d(2),
            self.ac,
            nn.Conv2d(in_channels=256, out_channels=512, kernel_size=3, padding=1),
            self.ac,
            nn.Conv2d(in_channels=512, out_channels=256, kernel_size=3, padding=1),
            self.ac,
            nn.Conv2d(in_channels=256, out_channels=128, kernel_size=3, padding=1),
            self.ac,
            nn.Conv2d(in_channels=128, out_channels=64, kernel_size=3, padding=1)
        )
        self.fc = nn.Linear(64, 10)
        # self.ac = nn.ReLU()


    def forward(self, x):
        x = self.cnn(x)
        x = x.view(x.size(0), -1)  # 展平
        x = self.fc(x)

        # num_filters = x.size(1)  # 卷积层的滤波器数量
        #
        # # 选择要显示的特征图数量
        # num_show = min(num_filters, 6)  # 最多显示6个特征图
        #
        # fig, axes = plt.subplots(1, num_show, figsize=(15, 5))
        #
        # for i in range(num_show):
        #     ax = axes[i]
        #     ax.imshow(x[0, i].detach().cpu().numpy(), cmap='gray')
        #     check_periodicity(x[0, i])
        #     ax.axis('off')  # 关闭坐标轴

        # plt.show()

        # x = self.pool(torch.relu(self.conv2(x)))
        # x = self.pool(torch.relu(self.conv3(x)))


        return x


# 训练设备选择：如果有GPU则使用GPU，否则使用CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#
# # 数据预处理和加载
transform = transforms.Compose([
    transforms.ToTensor(),  # 将图像转换为Tensor
    transforms.Normalize((0.5,), (0.5,))  # 归一化
])
#
# # 加载FashionMNIST数据集
trainset = datasets.FashionMNIST(root='C:\DiskD\codeFile\data', train=True, download=True, transform=transform)
testset = datasets.FashionMNIST(root='C:\DiskD\codeFile\data', train=False, download=True, transform=transform)

trainloader = DataLoader(trainset, batch_size=64, shuffle=False)
testloader = DataLoader(testset, batch_size=64, shuffle=False)

# img, label = next(iter(trainloader))
# img = img.to("cuda")
# model = torch.load("pth/ReLU.pth")
# model = model.to("cuda")
# out = model(img)
# 初始化CNN模型
model = CNN().to(device)

# 定义损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
# scheduler = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.001, end_factor=0.001)
# 训练模型
num_epochs = 20
for epoch in range(num_epochs):
    model.train()  # 训练模式
    running_loss = 0.0
    correct = 0
    total = 0

    bar = tqdm(trainloader)
    for inputs, labels in bar:
        inputs, labels = inputs.to(device), labels.to(device)

        # 前向传播
        optimizer.zero_grad()  # 清除先前的梯度
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        # 反向传播和优化
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)  # 获取预测结果
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    # scheduler.step()
    # 输出每个epoch的损失和准确率
    print(
        f"Epoch [{epoch + 1}/{num_epochs}], Loss: {running_loss / len(trainloader):.4f}, Accuracy: {100 * correct / total:.2f}%")

    model.eval()  # 评估模式
    correct = 0
    total = 0
    with torch.no_grad():  # 禁止梯度计算
        for inputs, labels in testloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    print(f"Test Accuracy: {100 * correct / total:.2f}%")

torch.save(model, f"C:\DiskD\codeFile\ActivateFunciton\pth\\eight\oswish.pth")

# 在测试集上评估模型


# 可视化训练过程中部分图像
dataiter = iter(testloader)
images, labels = dataiter.next()
# 显示图像
plt.imshow(images[0].numpy().squeeze(), cmap='gray')
plt.title(f'Label: {labels[0]}')
plt.show()
