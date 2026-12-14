import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from scipy.stats import cauchy
import os
import scipy.stats as stats
from utils.laplacian import LaplacianRFF



# 定义神经网络模型
#输入[n_u, xy] -> [n_u, u+xy]
class axis_net(nn.Module): #处理坐标
    def __init__(self):
        super(axis_net, self).__init__()
        self.hidden_layer1 = nn.Linear(2, 20)
        self.hidden_layer2 = nn.Linear(20, 20)
        self.output_layer = nn.Linear(20, 20)
        self.activation = nn.Tanh()

    def forward(self, x):
        #x[10000,2]
        x_axis = x
        x1 = self.activation(self.hidden_layer1(x))
        x = self.activation(self.hidden_layer2(x1))
        x = self.output_layer(x)+x1

        u_axis = torch.cat([x,x_axis],dim=-1)

    
        return u_axis

#输入[n_s, s_data+xy] -> [n_s, s+xy]
class sensor_net(nn.Module): #处理传感数据
    def __init__(self):
        super(sensor_net, self).__init__()
        self.hidden_layer1 = nn.Linear(1, 20)
        self.hidden_layer2 = nn.Linear(20, 20)
        self.output_layer = nn.Linear(20, 20)
        self.activation = nn.Tanh()


    def forward(self, s):
        #s[10,1+2]
        s_data = s[:,:-2]
        s_axis = s[:,-2:]
        s_data1 = self.activation(self.hidden_layer1(s_data))
        s_data = self.activation(self.hidden_layer2(s_data1))
        s_data = self.output_layer(s_data)+s_data1
        
        s = torch.cat([s_data,s_axis],dim=-1)
    
        return s

class sensor_pinn(nn.Module): #处理传感数据
    def __init__(self):
        super(sensor_pinn, self).__init__()
        self.aixs_network = axis_net()
        self.sensor_network = sensor_net()
        self.hidden_layer = nn.Sequential(
            nn.Linear(20,20),
            nn.Tanh(),
            nn.Linear(20,1)
        )
        self.posembedding = LaplacianRFF()

        """ self.BChidden = nn.Sequential(
            nn.Linear(3,20),
            nn.Linear(20,20),
            nn.Linear(20,10000),
            nn.Tanh()
        ) """

        #self.BC = self.BC_init()

        self.Q=nn.Linear(20,40)
        self.K = nn.Linear(20,40)
        self.V = nn.Linear(20,20)
        self.scale = 200**(-0.5)
        self.proj = nn.Sequential(
            nn.Linear(20,20),
            nn.Tanh(),
            nn.Linear(20,20)
        )
    
    def dynamic_posembedding(self,u_r,s_r):
        #u_r [10000,1+2]
        #s_r [6,1+2]
        u_data = u_r[:,:-2] #[10000,20]
        u_pos = u_r[:,-2:]  #[10000,xy]
        s_data = s_r[:,:-2] #[6,20]
        s_pos = s_r[:,-2:]  #[6,xy]
        u_pos_embed = self.posembedding.posembedding(u_pos)  #[10000,1000]
        s_pos_embed = self.posembedding.posembedding(s_pos)  #[6,1000]
        """ u = torch.cat([u_data,u_pos_embed],dim=-1) #[10000,1000+2]
        s = torch.cat([s_data,s_pos_embed],dim=-1) #[6,1000+2] """
        q = self.Q(u_data) #[10000,1000]
        k = self.K(s_data) #[6,1000]
        q_ = q+u_pos_embed
        k_ = k+s_pos_embed
        """ q_  = torch.cat([q,u_pos_embed],dim=-1) #[10000,1000+2]
        k_ = torch.cat([k,s_pos_embed],dim=-1) #[6,1000+2] """
        v = self.V(s_data)
        attn = ((q_ @ k_.transpose(-2, -1)) * self.scale)
        res1 = (attn.softmax(dim=-1) @ v)
        res2 = self.proj(res1)
        u_new = u_data + res2
        #u_new = res2

        return u_new

    

    def forward(self, x, s):
        #x[10000,2], s[6,1+2]

        u_r = self.aixs_network(x) #[10000,1+2]
        s_r = self.sensor_network(s) #[6,1+2]
        u = self.dynamic_posembedding(u_r,s_r) #[10000, 1]

        u = self.hidden_layer(u)
        #u=u_new
    
        return u

# 定义损失函数
def compute_loss(model, x, y, s_x, s_y,device):
    data_loss = 0
    pde_loss = 0
    bc_loss = 0
    num = 0
    for bc in np.arange(0,1,0.2): 
        num = num + 1
        xy_tensor = torch.stack((x,y),dim=-1)
        s_data = torch.sin(torch.pi * s_x) * torch.sin(torch.pi * s_y)+bc
        s_tensor = torch.stack((s_data,s_x,s_y),dim=-1)

        bc_x_range = torch.tensor([0,1],dtype=torch.float32,device=device)
        bc_y_range = torch.tensor([0,1],dtype=torch.float32,device=device)

        bc_x = torch.tensor(np.linspace(0, 1, 10),dtype=torch.float32,device=device)
        bc_y = torch.tensor(np.linspace(0, 1, 10),dtype=torch.float32,device=device)

        bc_xx,bc_xy = torch.meshgrid(bc_x,bc_y_range)
        bc_yx,bc_yy = torch.meshgrid(bc_x_range,bc_y)
        bc_x = torch.cat((bc_xx.flatten(),bc_yx.flatten()),dim=0)
        bc_y = torch.cat((bc_xy.flatten(),bc_yy.flatten()),dim=0)

        u_bc = model(torch.stack((bc_x,bc_y),dim=1),s_tensor).view(bc_x.shape)
        bc_loss += torch.mean((u_bc-bc)**2)


        """ u_data = model(torch.stack((s_x,s_y),dim=1),s_tensor)
        data_loss += torch.mean((u_data-s_data)**2) """

        u = model(xy_tensor,s_tensor)
        u_x = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u), create_graph=True)[0]

        u_y = torch.autograd.grad(u, y, grad_outputs=torch.ones_like(u), create_graph=True)[0]
        u_xx = torch.autograd.grad(u_x, x, grad_outputs=torch.ones_like(u_x), create_graph=True)[0]
        u_yy = torch.autograd.grad(u_y, y, grad_outputs=torch.ones_like(u_y), create_graph=True)[0]

        pde_loss =pde_loss + torch.mean((u_xx + u_yy + 2 * torch.pi**2 * torch.sin(torch.pi * x) * torch.sin(torch.pi * y))**2)


        u_true = torch.sin(torch.pi * s_x) * torch.sin(torch.pi * s_y)+bc
        u_s = model(torch.stack((s_x,s_y),dim=-1),s_tensor).view(u_true.shape)

        data_loss = data_loss + torch.mean((u_s-u_true)**2)
    
    return pde_loss/num,bc_loss/num,data_loss/num

# 生成训练数据
def generate_training_data(num_points=1000):
    x = torch.rand(num_points, dtype=torch.float32)
    y = torch.rand(num_points, dtype=torch.float32)
    x_train = torch.tensor(x,requires_grad=True)
    y_train = torch.tensor(y,requires_grad=True)

    s_x_range = torch.tensor([0.2,0.6],dtype=torch.float32)
    s_y_range = torch.tensor([0.4,0.7],dtype=torch.float32)
    s_x = torch.tensor([0.1,0.9],dtype=torch.float32)
    s_y = torch.tensor([0.2,0.7],dtype=torch.float32)
    s_xx,s_xy = torch.meshgrid(s_x,s_y_range)
    s_yx,s_yy = torch.meshgrid(s_x_range,s_y)
    s_x = torch.cat((s_xx.flatten(),s_yx.flatten()),dim=0)
    s_y = torch.cat((s_xy.flatten(),s_yy.flatten()),dim=0)
    """ x = torch.tensor(np.linspace(0, 1, 100),dtype=torch.float32)
    y = torch.tensor(np.linspace(0, 1, 100),dtype=torch.float32)
    X,Y = torch.meshgrid(x,y)
    x_train = torch.flatten(X)
    y_train = torch.flatten(Y)
    x_train = torch.tensor(x_train,requires_grad=True)
    y_train = torch.tensor(y_train,requires_grad=True) """
   
    return x_train, y_train, s_x, s_y

device = torch.device('cuda')
# 创建模型
model = sensor_pinn()
model=model.to(device)
#model = axis_net()
is_test = 1 #0 is train, 1 is test

# 定义优化器
#optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
)
num_epochs = 20000

x_train, y_train,s_x,s_y = generate_training_data()
print(s_x,s_y)

x = np.linspace(0, 1, 100)
y = np.linspace(0, 1, 100)
X, Y = np.meshgrid(x, y)
xy = np.vstack([X.ravel(), Y.ravel()]).T
xy_tensor = torch.tensor(xy, dtype=torch.float32)
print(xy_tensor.shape)
# 计算期望解
U_true = np.sin(np.pi * X) * np.sin(np.pi * Y)+0.5
s_data = torch.sin(torch.pi * s_x) * torch.sin(torch.pi * s_y)+0.5
s_tensor = torch.stack((s_data,s_x,s_y),dim=-1)
print(s_tensor.shape)
if is_test == 0:
    # 训练模型
    model.load_state_dict(torch.load("model_weights_full2.pth"))
    x_train = x_train.to(device)
    y_train = y_train.to(device)
    s_x = s_x.to(device)
    s_y = s_y.to(device)
    min_loss = float('inf')
    model.train()
    for epoch in range(num_epochs):
        #cycle_position = epoch % 1000
        optimizer.zero_grad()
        pde_loss,bc_loss,data_loss = compute_loss(model, x_train, y_train,s_x,s_y,device=device)
        if epoch < 0.6*num_epochs:
            # 周期内的第一阶段：数据拟合
            loss = bc_loss + pde_loss
        elif 0.6*num_epochs<=epoch < 0.9999*epoch:
            # 周期内的第二阶段：边界条件学习
            loss = data_loss + pde_loss + bc_loss
        else:
            # 周期内的第三阶段：物理规律掌握
            loss = data_loss + pde_loss+ 10*bc_loss # PDE权重较大以确保物理一致性
        #loss = pde_loss+10*bc_loss+data_loss
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            print(f"Epoch {epoch}, Loss: {pde_loss.item()+bc_loss.item()+data_loss.item()}, PDE Loss: {pde_loss.item()}, BC Loss: {bc_loss.item()},  Data Loss: {data_loss.item()}")
            current_loss = pde_loss.item()+bc_loss.item()+data_loss.item()
            if current_loss < min_loss:
                min_loss = current_loss
                print("save")
                torch.save(model.state_dict(),"model_weights_full2.pth")
elif is_test==1:
    model.load_state_dict(torch.load("model_weights_full2.pth"))


model.eval()
# 使用模型进行预测
with torch.no_grad():
    xy_tensor=xy_tensor.to(device)
    s_tensor=s_tensor.to(device)
    U_pred = model(xy_tensor,s_tensor).cpu().numpy().reshape(X.shape)
    #U_pred = model(xy_tensor).numpy().reshape(X.shape)




h=1/99
f = 2 * np.pi**2 *np.sin(np.pi * X) * np.sin(np.pi * Y)

# 初始化解 u
u = np.zeros_like(f)

# 边界条件
# 例如，u=0 on the boundary

# 迭代求解
""" for iteration in range(3000):
    u_new = u.copy()
    for i in range(1, 99):
        for j in range(1, 99):
            u_new[i, j] = 0.25 * (h**2 * f[i, j] +
                                  u[i+1, j] + u[i-1, j] +
                                  u[i, j+1] + u[i, j-1])
    # 检查收敛性
    if np.linalg.norm(u_new - u, ord=np.inf) < 1e-6:
        break
    u = u_new """


# 全局设置为Times New Roman
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': 'Times New Roman',
    'font.size': 16,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 11,
})

# 绘制PINN预测解
fig = plt.figure(figsize=(18, 6))
norm =  Normalize(vmin=0, vmax=2)


ax1 = fig.add_subplot(131)
ax1.contourf(X, Y, U_pred, cmap='jet',levels=50,norm=norm)
ax1.set_xlabel('x')
ax1.set_ylabel('y')
#ax1.set_title('PINN Solution')
""" c1 = ax1.contourf(X, Y, U_pred, cmap='viridis')
cbar1 = fig.colorbar(c1, ax=ax1) """

# 绘制期望解
ax2 = fig.add_subplot(132)
ax2.contourf(X, Y, U_true, cmap='jet',levels=50,norm=norm)
ax2.set_xlabel('x')
ax2.set_ylabel('y')
#ax2.set_title('Expected Solution')
""" c2 = ax1.contourf(X, Y, U_true, cmap='viridis')
cbar2 = fig.colorbar(c2, ax=ax2) """


ax3 = fig.add_subplot(133)
ct3=ax3.contourf(X, Y, np.abs(U_pred-U_true)/np.abs(U_true),levels=50, cmap='jet',vmin=0,vmax=0.02)
ax3.set_xlabel('x')
ax3.set_ylabel('y')
#ax3.set_title('Abs Error')

cbar3 = fig.colorbar(ct3, ax=ax3)
cbar3.set_label('Relative Error')

print(np.mean(np.abs(U_true-U_pred)/np.abs(U_true)))
print(np.mean(np.abs(U_pred-U_true)))
print(np.mean((U_true-U_pred)**2))

plt.show()
