import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from scipy.stats import cauchy
import os
import scipy.stats as stats
class LaplacianRFF:
    """
    使用随机傅里叶特征近似拉普拉斯核的特征映射
    适用于 k(x, z) = exp(-gamma * ||x - z||_1)
    """
    
    def __init__(self, gamma=1.0, n_components=20, n_axis=2, device='cuda', weight_file=None):
        """
        初始化参数
        
        参数:
        gamma: 拉普拉斯核的参数，控制衰减速度
        n_components: 随机特征的维度()越大近似越精确
        random_state: 随机种子，保证结果可重现
        """
        self.gamma = gamma
        self.n_components = n_components
        self.device = device

        if weight_file is None:
            weight_file = "laplacian_rff_weights.pt"
        self.weight_file = weight_file
        
        if os.path.exists(self.weight_file):
            self.omega_ = torch.load(self.weight_file, map_location=self.device)
        else:
            self.omega_ = torch.Tensor(cauchy(loc=0, scale=self.gamma).rvs(size=(self.n_components, n_axis)))  ##[1000,2]
            torch.save(self.omega_, self.weight_file)
        
        self.omega_ = self.omega_.to(device)
        
    
    def posembedding(self, X):
        """
        将输入数据映射到随机傅里叶特征空间
        
        参数:
        X: 输入数据 (n_samples, n_features)
        
        返回:
        phi_X: 映射后的特征 (n_samples, 2 * n_components)
        """
            
        n_samples = X.shape[0]
        
        # 计算投影: omega^T x + b
        # 结果形状: (n_samples, n_components)
        
        projections = X @ self.omega_.T
        
        # 应用余弦和正弦变换
        cos_features = torch.cos(projections)  # (n_samples, n_components)
        sin_features = torch.sin(projections)  # (n_samples, n_components)
        
        # 合并特征并缩放
        phi_X = torch.sqrt(torch.tensor(1.0 / self.n_components)) * torch.cat([cos_features, sin_features],dim=-1)
        
        
        return phi_X


#输入[b,t,n,c] -> [b,t1,n,c]
class TemporalConv(nn.Module):
    def __init__(self, c_inputs, c_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super(TemporalConv, self).__init__()
        self.conv1 = nn.Conv2d(c_inputs, c_outputs, kernel_size, stride=stride, padding='same', dilation=dilation)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv2d(c_outputs, c_outputs, kernel_size, stride=stride, padding='same', dilation=dilation)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(self.conv1,  self.relu1, self.dropout1, self.conv2,  self.relu2, self.dropout2)
        self.downsample = nn.Conv2d(c_inputs, c_outputs, 1) if c_inputs != c_outputs else None
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return out + res

####[B,T,Ns,c+tx]####
class sensor_net(nn.Module):
    def __init__(self, input_channel, output_channel, hidden_channels, kernel_size=5, dropout=0.2,use_kan=True):
        """ 检测网络: 根据前30时间步预测后30时间步
        input_channel 输入的维度
        output_channel 输出的维度
        hidden_channels 隐藏层的维度，如[32,64,32]
        input:[batch,in_time_steps=24, num_sensors=3, origin_channel=1]  -> output:[[batch, out_time_steps=24, out_num_sensor=1, output_channel=1]] """
        super(sensor_net, self).__init__()
        self.network = nn.ModuleList()
        num_levels = len(hidden_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i
            input_c = input_channel if i == 0 else hidden_channels[i-1]
            output_c = hidden_channels[i]
            self.network.append(TemporalConv(input_c, output_c, kernel_size, stride=1, dilation=dilation_size, padding=(kernel_size-1) * dilation_size, dropout=dropout))

        self.out = nn.Conv2d(output_c, output_channel, kernel_size, stride=1, padding='same')

    def forward(self, x):
        x = x.permute(0,3,2,1)  # 将 [b,t,n,c] 转换为 [b,c,n,t]
        x1 = x[:,:1,:,:] #[B,C,Ns,T]
        xx = x[:,1:,:,:] #[B,tx,Ns,T]
        for layer in self.network:
            x1 = layer(x1)
        x1 = self.out(x1)
        #x1 = x1[:,:,:,:] #输出的长度多少就把最后一位改一下
        x_merged = torch.cat([x1, xx], dim=1)
        x_merged = x_merged[:,:,:,-12:] #输出的长度多少就把最后一位改一下
        x_merged = x_merged.permute(0,3,2,1)  #[b,t,n,c+tx]

        return x_merged

####[B,T,Nu,tx]####
class axis_net(nn.Module):
    def __init__(self, input_channel, output_channel, hidden_channels, kernel_size=5, dropout=0.2,use_kan=True):
        """ 检测网络: 根据前30时间步预测后30时间步
        input_channel 输入的维度
        output_channel 输出的维度
        hidden_channels 隐藏层的维度，如[32,64,32]
        input:[batch,in_time_steps=24, num_sensors=3, origin_channel=1]  -> output:[[batch, out_time_steps=24, out_num_sensor=1, output_channel=1]] """
        super(axis_net, self).__init__()
        self.network = nn.ModuleList()
        num_levels = len(hidden_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i
            input_c = input_channel if i == 0 else hidden_channels[i-1]
            output_c = hidden_channels[i]
            self.network.append(TemporalConv(input_c, output_c, kernel_size, stride=1, dilation=dilation_size, padding=(kernel_size-1) * dilation_size, dropout=dropout))

        self.out = nn.Conv2d(output_c, output_channel, kernel_size, stride=1, padding='same')

    def forward(self, x):
        x = x.permute(0,3,2,1)  # 将 [B,T,Nu,tx] 转换为 [B,tx,Nu,T]
        x1 = x
        for layer in self.network:
            x1 = layer(x1)
        x1 = self.out(x1)
        
        x_merged = torch.cat([x1,x],dim=1)
        
        #x_merged = x_merged[:,:,:,:] #输出的长度多少就把最后一位改一下
        x_merged = x_merged.permute(0,3,2,1)  #[b,t,n,c]

        return x_merged

####[B,T,Nu,tx]####
class CorrectNet(nn.Module):
    def __init__(self, input_channel=1, output_channel=1, hidden_channels=[32,32], kernel_size=5, dropout=0.2,use_kan=True):
        """ 检测网络: 根据前30时间步预测后30时间步
        input_channel 输入的维度
        output_channel 输出的维度
        hidden_channels 隐藏层的维度，如[32,64,32]
        input:[batch,in_time_steps=24, num_sensors=3, origin_channel=1]  -> output:[[batch, out_time_steps=24, out_num_sensor=1, output_channel=1]] """
        super(CorrectNet, self).__init__()

        self.k_proj = nn.ModuleList() #[B,T,Nu,c] ->[B,T,Nu,[k]]
        self.r_proj = nn.ModuleList() #[B,T,Nu,c] ->[B,T,Nu,[r]]
        num_levels = len(hidden_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i
            input_c = input_channel if i == 0 else hidden_channels[i-1]
            hidden_c = hidden_channels[i]
            self.k_proj.append(TemporalConv(input_c, hidden_c, kernel_size, stride=1, dilation=dilation_size, padding=(kernel_size-1) * dilation_size, dropout=dropout))
            self.r_proj.append(TemporalConv(input_c, hidden_c, kernel_size, stride=1, dilation=dilation_size, padding=(kernel_size-1) * dilation_size, dropout=dropout))

        self.k_out = nn.Conv2d(hidden_c, output_channel, kernel_size, stride=1, padding='same')
        self.r_out = nn.Conv2d(hidden_c, output_channel, kernel_size, stride=1, padding='same')
    
    def func(self,grad_T_t,grad_T_xx):
        return torch.mean((grad_T_t - self.k * grad_T_xx - self.r)**2)
    
    def forward(self, grad_T_xx, u, delta_t=1):
        #u[B,T,Nu,c]
        time_len = u.shape[1]
        
        
        k = u.detach().clone().permute(0,3,2,1)
        for layer in self.k_proj:
            k = layer(k)
        k = self.k_out(k)
        self.k=k.permute(0,3,2,1) #[b,t,n,c]
        
        r = u.detach().clone().permute(0,3,2,1)
        for layer in self.r_proj:
            r = layer(r)
        r = self.r_out(r)
        self.r= r.permute(0,3,2,1) #[b,t,n,c]     

        u_post_seq = []
        u_pre = u.clone()
        
        u_post_seq = [u_pre[:,0:1,:,:]]
        for t in range(time_len-1):
            #u_t = u_pre[:,t:t+1,:,:] #[b,t0,n,c]
            u_t = u_post_seq[t]
            u_post = u_t + self.k[:,t:t+1,:,:]*grad_T_xx[:,t:t+1,:,:]*delta_t + self.r[:,t:t+1,:,:]*delta_t #[b,1,n,c]
            u_post_seq.append(u_post)
        u_post_merged = torch.cat(u_post_seq,dim=1)
            
        return u_post_merged,self.k,self.r



class QueryNetwork(nn.Module): #处理传感数据
    def __init__(self):
        super(QueryNetwork, self).__init__()
        self.aixs_network = axis_net(input_channel=2,output_channel=40,hidden_channels=[32,32])
        self.sensor_network = sensor_net(input_channel=1,output_channel=40,hidden_channels=[32,32])
        self.hidden_layer = nn.Sequential(
            nn.Linear(40,40),
            nn.Tanh(),
            nn.Linear(40,1)
        )
        self.posembedding = LaplacianRFF()

        """ self.BChidden = nn.Sequential(
            nn.Linear(3,20),
            nn.Linear(20,20),
            nn.Linear(20,10000),
            nn.Tanh()
        ) """

        #self.BC = self.BC_init()

        self.Q=nn.Linear(40,40)
        self.K = nn.Linear(40,40)
        self.V = nn.Linear(40,40)
        self.scale = 40**(-0.5)
        self.proj = nn.Sequential(
            nn.Linear(40,40),
            nn.Tanh(),
            nn.Linear(40,40)
        )
    
    def dynamic_posembedding(self,u_r,s_r):
        #u_r [10000,1+2]
        #s_r [6,1+2]
        B = s_r.shape[0]
        T = s_r.shape[1]
        N_s = s_r.shape[2]
        N_u = u_r.shape[2]
        
        u_data = u_r[...,:-2] #[b,t,n1,hc]
        u_data = u_data.reshape(B,T*N_u,-1)
        u_pos = u_r[...,-2:]  #[b,t,n1,tx]
        u_pos = u_pos.reshape(B,T*N_u,-1)
        
        
        s_data = s_r[...,:-2] #[b,t,n2,hc]
        s_data = s_data.reshape(B,T*N_s,-1)
        s_pos = s_r[...,-2:]  #[b,t,n2,tx]
        s_pos = s_pos.reshape(B,T*N_s,-1)
        
        u_posembed = self.posembedding.posembedding(u_pos)  #[10000,1000]
        s_posembed = self.posembedding.posembedding(s_pos)  #[6,1000]
        #u_posembed = self.posembedding(u_pos)
        #s_posembed = self.posembedding(s_pos)
        u_dataembed = u_data + u_posembed
        s_dataembed = s_data + s_posembed
        q = self.Q(u_dataembed) #[b,t*n1,hc2]
        k = self.K(s_dataembed) #[b,t*n2,hc2]
        v = self.V(s_data) #[b,t*n2,hc]
        attn = ((q @ k.transpose(-2, -1)) * self.scale) #[b,t*n1,t*n2]
        res1 = (attn.softmax(dim=-1) @ v) #[b,t*n1,hc]
        res2 = self.proj(res1)
        
        u_new = u_data + res2
        u_new = u_new.reshape(B,T,N_u,-1)

        return u_new
   

    def forward(self, x, s):
        #x[10000,2], s[6,1+2]

        u_r = self.aixs_network(x) #[10000,1+2]
        s_r = self.sensor_network(s) #[6,1+2]
        u = self.dynamic_posembedding(u_r,s_r) #[10000, 1]

        u = self.hidden_layer(u)
        #u=u_new
    
        return u