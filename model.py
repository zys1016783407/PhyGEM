import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

""" class TemporalLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim, dropout=0.2):
        super(TemporalLSTM,self).__init__()
        self.LSTMBlock = nn.LSTMCell(input_dim=input_dim, hidden_size=128)
        self.dropout = nn.Dropout(dropout)
        #self.LSTM = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True) """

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
    
class QueryNetwork(nn.Module):
    def __init__(self, input_channel, output_channel, hidden_channels, kernel_size=5, dropout=0.2,use_kan=True):
        """ 检测网络: 根据前30时间步预测后30时间步
        input_channel 输入的维度
        output_channel 输出的维度
        hidden_channels 隐藏层的维度，如[32,64,32]
        input:[batch,in_time_steps=24, num_sensors=3, origin_channel=1]  -> output:[[batch, out_time_steps=24, out_num_sensor=1, output_channel=1]] """
        super(QueryNetwork, self).__init__()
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
        for layer in self.network:
            x = layer(x)
        x = self.out(x)
        x = x[:,:,:,-12:] #输出的长度多少就把最后一位改一下
        x = x.permute(0,3,2,1)  #[b,t,n,c]

        return x
