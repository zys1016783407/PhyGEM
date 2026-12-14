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
        phi_X = torch.sqrt(torch.tensor(1.0 / self.n_components)) * torch.hstack([cos_features, sin_features])
        
        return phi_X