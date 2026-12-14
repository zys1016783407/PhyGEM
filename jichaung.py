import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset

# 设置随机种子
torch.manual_seed(42)
np.random.seed(42)

# 设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# -------------------- 1. 生成模拟数据（假设一维主轴，9个传感器）--------------------
# 真实热扩散系数
alpha_true = 1.0

# 空间域：杆长 L=1.0，9个等距传感器位置
L = 1.0
n_sensors = 9
x_sensors = np.linspace(0, L, n_sensors)  # 传感器位置

# 时间域：总时间 T=1.0，时间步数 100
T_max = 1.0
n_timesteps = 100
t = np.linspace(0, T_max, n_timesteps)

# 生成解析解（例如：初始温度分布为正弦波，两端绝热？这里采用简单形式：T(x,t) = sin(pi*x) * exp(-alpha_true * pi^2 * t)）
# 这满足一维热传导方程 dT/dt = alpha * d^2T/dx^2，边界条件 T(0,t)=T(1,t)=0
X, T_mesh = np.meshgrid(x_sensors, t)
T_exact = np.sin(np.pi * X) * np.exp(-alpha_true * np.pi**2 * T_mesh)

# 添加噪声模拟测量误差
noise_level = 0.01
T_measured = T_exact + noise_level * np.random.randn(*T_exact.shape)

# 转换为 PyTorch 张量，格式为 [b, t, n, c] 其中 b=1（单个样本）
# 这里我们构造一个 batch，每个样本包含所有时间步和传感器
data = torch.tensor(T_measured, dtype=torch.float32).unsqueeze(0).unsqueeze(-1)  # [1, n_timesteps, n_sensors, 1]
# 同时需要坐标信息：每个数据点对应 (x, t)
# 生成所有 (x, t) 对
x_grid, t_grid = np.meshgrid(x_sensors, t)
x_flat = x_grid.flatten()
t_flat = t_grid.flatten()
T_flat = T_measured.flatten()

# 创建数据集：每个样本为 (x, t, T)
dataset = TensorDataset(torch.tensor(x_flat, dtype=torch.float32).unsqueeze(1),
                        torch.tensor(t_flat, dtype=torch.float32).unsqueeze(1),
                        torch.tensor(T_flat, dtype=torch.float32).unsqueeze(1))
dataloader = DataLoader(dataset, batch_size=256, shuffle=True)

# -------------------- 2. 定义神经网络 --------------------
class PINN(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.activation = nn.Tanh()
        self.linears = nn.ModuleList()
        for i in range(len(layers)-1):
            self.linears.append(nn.Linear(layers[i], layers[i+1]))
        # 初始化
        for m in self.linears:
            nn.init.xavier_normal_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        for linear in self.linears[:-1]:
            x = self.activation(linear(x))
        x = self.linears[-1](x)
        return x

# 网络结构：输入 (x, t)，输出 T
layers = [2, 50, 50, 50, 1]
net_data = PINN(layers).to(device)      # 纯数据驱动模型
net_physics = PINN(layers).to(device)   # 物理信息模型（使用错误系数）

# -------------------- 3. 定义损失函数 --------------------
# 物理方程参数（错误系数）
alpha_wrong = 0.2  # 故意设置错误的热扩散系数（真实值为1.0）

def physics_loss(model, x, t):
    """计算一维热传导方程残差： dT/dt - alpha * d^2T/dx^2 = 0"""
    x.requires_grad_(True)
    t.requires_grad_(True)
    T = model(torch.cat([x, t], dim=1))

    # 一阶导数
    T_t = torch.autograd.grad(T, t, grad_outputs=torch.ones_like(T), create_graph=True)[0]
    T_x = torch.autograd.grad(T, x, grad_outputs=torch.ones_like(T), create_graph=True)[0]
    # 二阶导数
    T_xx = torch.autograd.grad(T_x, x, grad_outputs=torch.ones_like(T_x), create_graph=True)[0]

    # 残差
    residual = T_t - alpha_wrong * T_xx
    return torch.mean(residual**2)

def data_loss(model, x, t, T_obs):
    T_pred = model(torch.cat([x, t], dim=1))
    return torch.mean((T_pred - T_obs)**2)

# -------------------- 4. 训练函数 --------------------
def train_model(model, optimizer, dataloader, use_physics=False, physics_weight=1.0, epochs=500):
    model.train()
    loss_history = []
    for epoch in range(epochs):
        total_loss = 0
        for x_batch, t_batch, T_batch in dataloader:
            x_batch = x_batch.to(device)
            t_batch = t_batch.to(device)
            T_batch = T_batch.to(device)

            optimizer.zero_grad()
            loss_data = data_loss(model, x_batch, t_batch, T_batch)
            loss = loss_data
            if use_physics:
                # 随机采样一些内部配点（这里复用数据点，实际应独立采样，为简化我们使用相同点）
                loss_phy = physics_loss(model, x_batch, t_batch)
                loss = loss_data + physics_weight * loss_phy
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        loss_history.append(total_loss / len(dataloader))
        if epoch % 100 == 0:
            print(f"Epoch {epoch}, Loss: {total_loss/len(dataloader):.2e}")
    return loss_history

# -------------------- 5. 训练纯数据驱动模型 --------------------
print("训练纯数据驱动模型...")
optimizer_data = torch.optim.Adam(net_data.parameters(), lr=1e-3)
loss_data_hist = train_model(net_data, optimizer_data, dataloader, use_physics=False)

# -------------------- 6. 训练物理信息模型（错误系数）--------------------
print("\n训练物理信息模型（错误系数 alpha=0.2）...")
optimizer_physics = torch.optim.Adam(net_physics.parameters(), lr=1e-3)
loss_physics_hist = train_model(net_physics, optimizer_physics, dataloader, use_physics=True, physics_weight=1.0)

# -------------------- 7. 评估与比较 --------------------
# 在测试点上计算误差（这里用全部数据点，实际应划分训练/测试集）
with torch.no_grad():
    x_all = torch.tensor(x_flat, dtype=torch.float32).to(device).unsqueeze(1)
    t_all = torch.tensor(t_flat, dtype=torch.float32).to(device).unsqueeze(1)
    T_true = torch.tensor(T_flat, dtype=torch.float32).to(device).unsqueeze(1)

    T_pred_data = net_data(torch.cat([x_all, t_all], dim=1))
    T_pred_physics = net_physics(torch.cat([x_all, t_all], dim=1))

    error_data = torch.mean((T_pred_data - T_true)**2).item()
    error_physics = torch.mean((T_pred_physics - T_true)**2).item()

print(f"\n纯数据驱动模型 MSE: {error_data:.2e}")
print(f"物理信息模型（错误系数）MSE: {error_physics:.2e}")

# 可视化结果（取某一时刻，如 t=0.5）
idx_t = np.argmin(np.abs(t - 0.5))
x_plot = x_sensors
T_true_plot = T_exact[idx_t, :]
T_data_plot = T_pred_data.cpu().numpy().reshape(n_timesteps, n_sensors)[idx_t, :]
T_physics_plot = T_pred_physics.cpu().numpy().reshape(n_timesteps, n_sensors)[idx_t, :]

plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.plot(x_plot, T_true_plot, 'k-', label='True')
plt.plot(x_plot, T_data_plot, 'r--', label='Data-driven')
plt.plot(x_plot, T_physics_plot, 'b--', label='Physics-informed (wrong α)')
plt.xlabel('x'); plt.ylabel('Temperature')
plt.title(f't = {t[idx_t]:.2f}')
plt.legend()

plt.subplot(1,2,2)
plt.semilogy(loss_data_hist, label='Data-driven')
plt.semilogy(loss_physics_hist, label='Physics-informed')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.tight_layout()
plt.show()