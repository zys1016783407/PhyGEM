import logging
import os
import time
from typing import Optional, List, Union
import matplotlib as mpl
import matplotlib

import numpy as np
import torch
from torch import nn, Tensor
from torch.optim.lr_scheduler import MultiStepLR
from torch.optim import Adam

from utils.logging import get_logger
from utils import metrics as mc
from utils.metrics import masked_mae,masked_mse
from utils.sampler import RandomSampler
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation

import pandas as pd
from scipy.stats import pearsonr
import matplotlib.gridspec as gridspec
plt.rcParams.update({'figure.max_open_warning': 0})
# plt.rcParams['font.sans-serif'] = ['SimHei']    # 用来正常显示中文标签
mpl.rcParams['font.sans-serif'] = ['Times New Roman']   #设置简黑字体
plt.rcParams['axes.unicode_minus'] = False      # 用来正常显示负号
torch.autograd.set_detect_anomaly(True)

class BaseTrainer():
    def __init__(
            self,
            QueryNet: nn.Module,
            CorrectNet: nn.Module,
            data,
            base_lr: float,
            steps,
            lr_decay_ratio,
            log_dir: str,
            n_exp: int,
            max_epochs: Optional[int] = 1000,
            patience: Optional[int] = 1000,
            device: Optional[Union[torch.device, str]] = None,
    
    ):
        super().__init__()

        self._logger = get_logger(
            log_dir, __name__, 'info_{}.log'.format(n_exp), level=logging.INFO)
        if device is None:
            print("`device` is missing, try to train and evaluate the model on default device.")
            if torch.cuda.is_available():
                print("cuda device is available, place the model on the device.")
                self._device = torch.device("cuda")
            else:
                print("cuda device is not available, place the model on cpu.")
                self._device = torch.device("cpu")
        else:
            if isinstance(device, torch.device):
                self._device = device
            else:
                self._device = torch.device(device)

        self._QueryNet = QueryNet
        self.QueryNet.to(self._device)
        self._CorrectNet = CorrectNet
        self.CorrectNet.to(self._device)
        self._logger.info("the number of parameters: {}".format(12312)) 
        self._loss_fn = torch.nn.BCELoss()
        self._mse = masked_mse
        self._base_lr = base_lr
        self._pre_lr = base_lr * 10
        #self._q_optimizer = torch.optim.AdamW(self.QueryNet.parameters(), self._base_lr)
        #self._c_optimizer = torch.optim.AdamW(self.CorrectNet.parameters(), self._base_lr)   
        self._lr_decay_ratio = 1 # No learning rate scheduling strategy
        self._steps = steps
        if lr_decay_ratio == 1:
            self._q_scheduler = None
            self._c_scheduler = None
        else:
            self._q_scheduler = MultiStepLR(self.q_optimizer,
                                             steps,
                                             gamma=lr_decay_ratio)
            self._c_scheduler = MultiStepLR(self.c_optimizer,
                                             steps,
                                             gamma=lr_decay_ratio)
        self._max_epochs = max_epochs
        self._patience = patience
        self._save_path = log_dir
        self._n_exp = n_exp
        self._data = data
        self.sensor_num = [0,8,3,6]


    @property
    def QueryNet(self):
        return self._QueryNet
    
    @property
    def CorrectNet(self):
        return self._CorrectNet

    @property
    def data(self):
        return self._data

    @property
    def logger(self):
        return self._logger

    @property
    def q_optimizer(self):
        return self._q_optimizer
    
    @property
    def c_optimizer(self):
        return self._c_optimizer

    @property
    def q_scheduler(self):
        return self._q_scheduler
    
    @property
    def c_scheduler(self):
        return self._c_scheduler

    @property
    def loss_fn(self):
        return self._loss_fn
    @property
    def mse(self):
        return self._mse
    @property
    def device(self):
        return self._device

    @property
    def save_path(self):
        return self._save_path

    def _check_device(self, tensors: Union[Tensor, List[Tensor]]):
        if isinstance(tensors, list):
            return [tensor.to(self._device) for tensor in tensors]
        else:
            return tensors.to(self._device)

    def _inverse_transform(self, tensors: Union[Tensor, List[Tensor]]):
        n_output_dim = 1
        def inv(tensor, scalers):
            for i in range(n_output_dim):
                tensor[..., i] = scalers[i].inverse_transform(tensor[..., i])
            return tensor

        if isinstance(tensors, list):
            return [inv(tensor, self.data['scalers']) for tensor in tensors]
        else:
            return inv(tensors, self.data['scalers'])

    def _to_numpy(self, tensors: Union[Tensor, List[Tensor]]):
        if isinstance(tensors, list):
            return [tensor.cpu().detach().numpy() for tensor in tensors]
        else:
            return tensors.cpu().detach().numpy()

    def _to_tensor(self, nparray):
        if isinstance(nparray, list):
            return [Tensor(array) for array in nparray]
        else:
            return Tensor(nparray)

    def save_pre_model(self, save_path, n_exp):
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        q_filename = 'pre_qmodel_{}.pt'.format(n_exp)
        c_filename = 'pre_cmodel_{}.pt'.format(n_exp)
        k_filename = 'pre_k_{}.pt'.format(n_exp)
        r_filename = 'pre_r_{}.pt'.format(n_exp)
        torch.save(self.QueryNet.state_dict(), os.path.join(save_path, q_filename))
        torch.save(self.CorrectNet.state_dict(), os.path.join(save_path, c_filename))
        torch.save(self.k, os.path.join(save_path, k_filename))
        torch.save(self.r, os.path.join(save_path, r_filename))
        

        return True
    
    def save_model(self, save_path, n_exp):
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        q_filename = 'final_qmodel_{}.pt'.format(n_exp)
        c_filename = 'final_cmodel_{}.pt'.format(n_exp)
        torch.save(self.QueryNet.state_dict(), os.path.join(save_path, q_filename))
        torch.save(self.CorrectNet.state_dict(), os.path.join(save_path, c_filename))

        return True
    
    def load_pre_model(self, save_path, n_exp):
        q_filename = 'pre_qmodel_{}.pt'.format(n_exp)
        c_filename = 'pre_cmodel_{}.pt'.format(n_exp)
        k_filename = 'pre_k_{}.pt'.format(n_exp)
        r_filename = 'pre_r_{}.pt'.format(n_exp)
        self.QueryNet.load_state_dict(torch.load(os.path.join(save_path, q_filename)))
        self.CorrectNet.load_state_dict(torch.load(os.path.join(save_path, c_filename)))
        self.k = torch.load(os.path.join(save_path, k_filename))
        self.r = torch.load(os.path.join(save_path, r_filename))
        return True
    
    def load_model(self, save_path, n_exp):
        q_filename = 'final_qmodel_{}.pt'.format(n_exp)
        c_filename = 'final_cmodel_{}.pt'.format(n_exp)
        self.QueryNet.load_state_dict(torch.load(os.path.join(save_path, q_filename)))
        self.CorrectNet.load_state_dict(torch.load(os.path.join(save_path, c_filename)))
        return True

    def early_stop(self, epoch, best_loss):
        self.logger.info('Early stop at epoch {}, loss = {:.6f}'.format(epoch, best_loss))
        np.savetxt(os.path.join(self.save_path, 'val_loss_{}.txt'.format(self._n_exp)), [best_loss], fmt='%.4f', delimiter=',')
        
    def freeze_net(self,net):
        for param in net.parameters():
            param.requires_grad = False
    def unfreeze_net(self,net):
        for param in net.parameters():
            param.requires_grad = True
    
    
    def train_batch_qnet(self, s, x, y,pre_train=0):
        '''
        the training process of a batch
        '''       
        t = x[..., 0:1]  # [b, t, n, 1]
        axis = x[..., 1:2]  # [b, t, n, 1]
        # 确保坐标需要梯度（以便自动微分）
        axis.requires_grad_(True)
        t.requires_grad_(True)
            
        #####更新queryNet以增强生成准确性
        y_pred = self.QueryNet(torch.cat([t,axis],dim=-1),s)      
        
        if pre_train == 1:
            y_pred_,y_ = self._inverse_transform([y_pred,y])    
            loss_q = self.mse(y_pred_[:,:,self.sensor_num,:],y_[:,:,self.sensor_num,:]) 
            loss_p = loss_q
            loss_all = loss_q
        else:
            # 计算一阶时间导数 ∂T/∂t       
            grad_T_t = torch.autograd.grad(
                y_pred, t,
                grad_outputs=torch.ones_like(y_pred),
                create_graph=True
            )[0]  # [b, t, n, 1]

            # 计算一阶空间导数 ∂T/∂x
            grad_T_x = torch.autograd.grad(
                y_pred, axis,
                grad_outputs=torch.ones_like(y_pred),
                create_graph=True
            )[0]  # [b, t, n, 1]

            # 计算二阶空间导数 ∂²T/∂x²
            grad_T_xx = torch.autograd.grad(
                grad_T_x, axis,
                grad_outputs=torch.ones_like(grad_T_x),
                create_graph=True
            )[0]  # [b, t, n, 1]
            
            u,self.k,self.r = self.CorrectNet(grad_T_xx.detach(),y_pred.detach())              
        
            y_pred_,y_ = self._inverse_transform([y_pred,y])    
            loss_q = self.mse(y_pred_[:,:,self.sensor_num,:],y_[:,:,self.sensor_num,:]) 
            loss_p = torch.mean((grad_T_t - self.k * grad_T_xx - self.r)**2)
            loss_all = loss_q + loss_p
        
        self.q_optimizer.zero_grad() 
        loss_all.backward()
        self.q_optimizer.step()
        
        return loss_q.item(),loss_p.item()
    
    def train_batch_cnet(self, s, x, y, pre_train=0):
        '''
        the training process of a batch
        '''       
        t = x[..., 0:1]  # [b, t, n, 1]
        axis = x[..., 1:2]  # [b, t, n, 1]
        # 确保坐标需要梯度（以便自动微分）
        axis.requires_grad_(True)
        t.requires_grad_(True)
            
        #####更新queryNet以增强生成准确性
        y_pred = self.QueryNet(torch.cat([t,axis],dim=-1),s)              

        # 计算一阶时间导数 ∂T/∂t       
        grad_T_t = torch.autograd.grad(
            y_pred, t,
            grad_outputs=torch.ones_like(y_pred),
            create_graph=True
        )[0]  # [b, t, n, 1]

        # 计算一阶空间导数 ∂T/∂x
        grad_T_x = torch.autograd.grad(
            y_pred, axis,
            grad_outputs=torch.ones_like(y_pred),
            create_graph=True
        )[0]  # [b, t, n, 1]

        # 计算二阶空间导数 ∂²T/∂x²
        grad_T_xx = torch.autograd.grad(
            grad_T_x, axis,
            grad_outputs=torch.ones_like(grad_T_x),
            create_graph=True
        )[0]  # [b, t, n, 1]
        
        if pre_train == 1:  #预训练
            u,self.k,self.r = self.CorrectNet(grad_T_xx.detach(),y.detach())  
            u,y = self._inverse_transform([u,y])
            loss_c = self.mse(u[:,1:,self.sensor_num,:],y[:,1:,self.sensor_num,:])
            loss_all = loss_c  
        else: #正式训练
            u,self.k,self.r = self.CorrectNet(grad_T_xx.detach(),y_pred.detach())   
            u,y = self._inverse_transform([u,y])
            loss_c = self.mse(u[:,1:,self.sensor_num,:],y[:,1:,self.sensor_num,:])
            loss_p = torch.mean((grad_T_t - self.k * grad_T_xx - self.r)**2)
            loss_all = loss_c + loss_p
       
        
        self.c_optimizer.zero_grad() 
        loss_all.backward()
        self.c_optimizer.step()
        
        return loss_all.item()
    

    def train(self):
        '''
        the training process
        '''       
        self.logger.info("start training !!!!!")

        # training phase
        iter = 0
        val_losses = [np.inf]
        saved_epoch = -1
        
        #### pre training ####  
        ##larger lr for faster learning
        self._q_optimizer = torch.optim.AdamW(self.QueryNet.parameters(), self._pre_lr)
        self._c_optimizer = torch.optim.AdamW(self.CorrectNet.parameters(), self._pre_lr)             
        for epoch in range(20):            
                            
            self.QueryNet.train()
            self.CorrectNet.train()
            Q_losses = []
            P_losses = []
            C_losses = []

            if epoch - saved_epoch > self._patience:
                self.early_stop(epoch, min(val_losses))
                break
            
            
            for i, (rs, rx, ry) in enumerate(self.data['train_loader']):
                rs,rx, ry = self._check_device([rs, rx, ry])
                q_loss,p_loss=self.train_batch_qnet(rs, rx, ry,pre_train=1)
                c_loss=self.train_batch_cnet(rs, rx, ry,pre_train=1)
                C_losses.append(c_loss)
                Q_losses.append(q_loss)
                P_losses.append(p_loss)
        
            #val_loss = self.evaluate()
            message = 'Epoch [{}/{}]  Pre-Training:  Q_loss: {:.8f}   C_loss: {:.8f} '.format(epoch, 30, np.mean(Q_losses),  np.mean(C_losses))
            self.logger.info(message)
            print(torch.mean(self.k),torch.mean(self.r))
            if True: 
                model_file_name = self.save_pre_model(self._save_path, self._n_exp)
                saved_epoch = epoch             

            if self.q_scheduler is not None:
                self.q_scheduler.step()
                self.c_scheduler.step()
                    
            if self.q_scheduler is None:
                new_lr = self._pre_lr
            else:
                new_lr = self.q_scheduler.get_last_lr()[0]
                
        self.logger.info("start combine training")

        self.load_pre_model(self.save_path, self._n_exp)
        
        #### combine training ####
        ## lower lr for fine-tuning
        self._q_optimizer = torch.optim.AdamW(self.QueryNet.parameters(), self._base_lr)
        self._c_optimizer = torch.optim.AdamW(self.CorrectNet.parameters(), self._base_lr)     
        
        train_q = True         # 当前训练 QueryNet 还是 CorrectNet
        
        for epoch in range(self._max_epochs):
            if epoch % 10 == 0 and epoch != 0:          # 每20步切换一次训练
                train_q = not train_q                 # 翻转训练目标
            
            if train_q: #训练QueryNet则需要冻结CorrectNet
                self.freeze_net(self.CorrectNet)
                self.unfreeze_net(self.QueryNet)
            else: #训练CorrectNet则需要冻结QueryNet
                self.freeze_net(self.QueryNet)
                self.unfreeze_net(self.CorrectNet)                
                            
            self.QueryNet.train()
            self.CorrectNet.train()
            Q_losses = []
            P_losses = []
            C_losses = []

            if epoch - saved_epoch > self._patience:
                self.early_stop(epoch, min(val_losses))
                break
            
            if train_q:  #训练Query网络
                for i, (rs, rx, ry) in enumerate(self.data['train_loader']):
                    rs,rx, ry = self._check_device([rs, rx, ry])
                    q_loss,p_loss=self.train_batch_qnet(rs, rx, ry)
                    Q_losses.append(q_loss)
                    P_losses.append(p_loss)
          
                #val_loss = self.evaluate()
                message = 'Epoch [{}/{}]  Training QueryNet:  Q_loss: {:.8f}  Phy_loss: {:.8f} '.format(epoch, self._max_epochs, np.mean(Q_losses), np.mean(P_losses))
                self.logger.info(message)
                
            else:  #训练correctnet
                for i, (rs, rx, ry) in enumerate(self.data['train_loader']):
                    rs,rx, ry = self._check_device([rs, rx, ry])
                    c_loss=self.train_batch_cnet(rs, rx, ry)
                    C_losses.append(c_loss)
          
                #val_loss = self.evaluate()
                message = 'Epoch [{}/{}]  Training CorrectNet:  c_loss: {:.8f} '.format(epoch, self._max_epochs, np.mean(C_losses))
                self.logger.info(message)
                

            if True: 
                model_file_name = self.save_model(self._save_path, self._n_exp)
                saved_epoch = epoch             

            if self.q_scheduler is not None:
                self.q_scheduler.step()
                self.c_scheduler.step()


            if self.q_scheduler is None:
                new_lr = self._base_lr
            else:
                new_lr = self.q_scheduler.get_last_lr()[0]
        
        self.logger.info("finish training")

    def test_batch(self, ts, tx, ty):
        '''
        the test process of a batch
        '''
        t = tx[..., 0:1]  # [b, t, n, 1]
        axis = tx[..., 1:2]  # [b, t, n, 1]
        time_len = ty.shape[1]
        # 确保坐标需要梯度（以便自动微分）
        axis.requires_grad_(True)
        t.requires_grad_(True)
            
        #####更新queryNet以增强生成准确性
        y_pred = self.QueryNet(torch.cat([t,axis],dim=-1),ts)          

        # 计算一阶时间导数 ∂T/∂t       
        grad_T_t = torch.autograd.grad(
            y_pred, t,
            grad_outputs=torch.ones_like(y_pred),
            create_graph=True
        )[0]  # [b, t, n, 1]

        # 计算一阶空间导数 ∂T/∂x
        grad_T_x = torch.autograd.grad(
            y_pred, axis,
            grad_outputs=torch.ones_like(y_pred),
            create_graph=True
        )[0]  # [b, t, n, 1]

        # 计算二阶空间导数 ∂²T/∂x²
        grad_T_xx = torch.autograd.grad(
            grad_T_x, axis,
            grad_outputs=torch.ones_like(grad_T_x),
            create_graph=True
        )[0]  # [b, t, n, 1]
        
        ##############修正后的方程代入计算###############################
        u,self.k,self.r = self.CorrectNet(grad_T_xx.detach(),y_pred.detach())    
        
        
        ##############人为经验假设的方程代入仿真计算######################
        sim_post_seq1 = []
        sim_pre1 = y_pred.clone()      
        sim_post_seq1 = [sim_pre1[:,0:1,:,:]]       
        for t in range(time_len-1):
            #u_t = u_pre[:,t:t+1,:,:] #[b,t0,n,c]
            sim_t1 = sim_post_seq1[t]
            sim_post1 = sim_t1 + 0.1 * grad_T_xx[:,t:t+1,:,:] #[b,1,n,c]
            sim_post_seq1.append(sim_post1)
        sim1= torch.cat(sim_post_seq1,dim=1)                  
        
        sim_post_seq2 = []
        sim_pre2 = y_pred.clone()      
        sim_post_seq2 = [sim_pre2[:,0:1,:,:]]       
        for t in range(time_len-1):
            #u_t = u_pre[:,t:t+1,:,:] #[b,t0,n,c]
            sim_t2 = sim_post_seq2[t]
            sim_post2 = sim_t2 + 0.2 * grad_T_xx[:,t:t+1,:,:] #[b,1,n,c]
            sim_post_seq2.append(sim_post2)
        sim2= torch.cat(sim_post_seq2,dim=1)                  
        
        sim_post_seq3 = []
        sim_pre3 = y_pred.clone()      
        sim_post_seq3 = [sim_pre3[:,0:1,:,:]]       
        for t in range(time_len-1):
            #u_t = u_pre[:,t:t+1,:,:] #[b,t0,n,c]
            sim_t3 = sim_post_seq3[t]
            sim_post3 = sim_t3 + 0.3 * grad_T_xx[:,t:t+1,:,:] #[b,1,n,c]
            sim_post_seq3.append(sim_post3)
        sim3= torch.cat(sim_post_seq3,dim=1)                  
        
        y_pred, u, sim1, sim2, sim3, ty = self._inverse_transform([y_pred, u, sim1, sim2, sim3, ty])  

        return y_pred, u, sim1, sim2, sim3, ty
    

    def test(self, epoch, mode='test'):
        '''
        test process
        '''
        self.load_model(self.save_path, self._n_exp)

        labels = []
        u_preds = []
        sim1_preds = []
        sim2_preds = []
        sim3_preds = []
        preds = []
        #with torch.no_grad():
        self.QueryNet.eval()
        self.CorrectNet.eval()
        for _, (ts, tx, ty) in enumerate(self.data[mode + '_loader']):
            ts, tx, ty = self._check_device([ts,tx, ty])
            ty_pred,tu, tsim1, tsim2, tsim3, ty = self.test_batch(ts, tx, ty)
            labels.append(ty.cpu())
            preds.append(ty_pred.cpu())
            u_preds.append(tu.cpu())
            sim1_preds.append(tsim1.cpu())
            sim2_preds.append(tsim2.cpu())
            sim3_preds.append(tsim3.cpu())

        labels = torch.cat(labels, dim=0)
        u_preds = torch.cat(u_preds, dim=0)
        preds = torch.cat(preds, dim=0)
        sim1_preds = torch.cat(sim1_preds, dim=0)
        sim2_preds = torch.cat(sim2_preds, dim=0)
        sim3_preds = torch.cat(sim3_preds, dim=0)
        
        test_sensor = 5
        show_label = labels[:,0,test_sensor,0].reshape(labels.shape[0]).detach().numpy() #[B,T,N,C]
        show_pred = preds[:,0,test_sensor,0].reshape(preds.shape[0]).detach().numpy()
        show_u_label = labels[:,11,test_sensor,0].reshape(labels.shape[0]).detach().numpy()  #列名：Truth
        show_u_pred = u_preds[:,11,test_sensor,0].reshape(u_preds.shape[0]).detach().numpy()  #列名：Ours
        show_sim1_pred = sim1_preds[:,11,test_sensor,0].reshape(sim1_preds.shape[0]).detach().numpy() #列名：PINN(k=0.1)
        show_sim2_pred = sim2_preds[:,11,test_sensor,0].reshape(sim2_preds.shape[0]).detach().numpy() #列名：PINN(k=0.2)
        show_sim3_pred = sim3_preds[:,11,test_sensor,0].reshape(sim3_preds.shape[0]).detach().numpy() #列名：PINN(k=0.3)
        
        df = pd.DataFrame({
            'Truth':      show_u_label,
            'Ours':       show_u_pred,
            'PINN(k=0.1)': show_sim1_pred,
            'PINN(k=0.2)': show_sim2_pred,
            'PINN(k=0.3)': show_sim3_pred,
        })

        #df.to_csv('sensor{}.csv'.format(test_sensor), index=False)
        
        #test=pd.DataFrame(data=show_label)#将数据放进表格
        #test.to_csv('./logs/jc_data/mymodel3/64-0.3/label_7.csv') #数据存入csv,存储位置及文件名称
        
        x_axis = range(0, len(show_label))
        colors = [(34 / 255, 82 / 255, 127 / 255), 
                  (240 / 255, 70 / 255, 67 / 255),
                  (255 / 255, 193 / 255, 7 / 255),   # 金
                  (0 / 255, 150 / 255, 136 / 255),   # 水鸭绿
                  (114 / 255, 114 / 255, 114 / 255) ] #   ] 

        # ==================== 第一张图：原始任务 ====================
        plt.rcParams['font.family'] = 'Times New Roman'
        plt.rcParams['mathtext.fontset'] = 'stix'
        fig1 = plt.figure(1, figsize=(6, 3), dpi=300)
        gs1 = gridspec.GridSpec(2, 1, height_ratios=[4, 1])

        ax1 = fig1.add_subplot(gs1[0])
        ax1.plot(x_axis, show_label, "-", color=colors[0], label="Truth", linewidth=1)
        ax1.plot(x_axis, show_pred, "-", color=colors[1], label="Prediction", linewidth=1)
        #ax1.set_xlabel("Time", fontdict={'family': 'Times New Roman', 'size': 10})
        ax1.set_ylabel("Value", fontdict={'family': 'Times New Roman', 'size': 12})
        ax1.legend(loc="upper right", prop={'family': 'Times New Roman', 'size': 10}, frameon=False)
        ax1.tick_params(axis='both', labelsize=10)
        ax1.tick_params(axis='x', labelbottom=False)  # 不显示刻度标签

        ax2 = fig1.add_subplot(gs1[1])
        error_main = np.abs((show_label - show_pred) / (show_label + 1e-8))
        ax2.plot(x_axis, error_main, color=colors[0], linewidth=1, label='Relative error')
        ax2.set_ylabel('Rel. err.', fontdict={'family': 'Times New Roman', 'size': 12})
        ax2.set_xlabel("Time", fontdict={'family': 'Times New Roman', 'size': 12})
        ax2.set_ylim(0, 0.1)
        ax2.tick_params(axis='both', labelsize=10)
        ax2.legend(loc="upper right", prop={'family': 'Times New Roman', 'size': 10}, frameon=False)

        fig1.align_ylabels()
        plt.tight_layout()
        plt.show()
        # 可选：保存 fig1.savefig('task1.png')

        # ==================== 第二张图：U 任务 ====================
        fig2 = plt.figure(2, figsize=(6, 3), dpi=300)
        gs2 = gridspec.GridSpec(2, 1, height_ratios=[4, 1])
        
        # 坐标轴与边框美化
        ax1.set_ylabel("Value", fontsize=12)
        ax1.tick_params(axis='both', labelsize=10, direction='in', width=1.5)
        ax1.tick_params(axis='x', labelbottom=False)
        for spine in ax1.spines.values():
            spine.set_linewidth(1.5)

        ax3 = fig2.add_subplot(gs2[0])
        ax3.plot(x_axis, show_u_label, "-", color=colors[0], label="Truth", linewidth=1)
        ax3.plot(x_axis, show_u_pred, "-", color=colors[1], label="Prediction", linewidth=1)
        ax3.plot(x_axis, show_sim1_pred, "-",color=colors[2], label="k=0.1", linewidth=0.3)
        ax3.plot(x_axis, show_sim2_pred, "-",color=colors[3], label="k=0.2", linewidth=0.3)
        ax3.plot(x_axis, show_sim3_pred, "-",color=colors[4], label="k=0.3", linewidth=0.3)
        #ax3.set_xlabel("Time", fontdict={'family': 'Times New Roman', 'size': 10})
        ax3.set_ylabel("Value", fontdict={'family': 'Times New Roman', 'size': 12})
        ax3.legend(loc="upper right", prop={'family': 'Times New Roman', 'size': 10}, frameon=False, ncol=6)
        ax3.tick_params(axis='both', labelsize=10)
        ax3.tick_params(axis='x', labelbottom=False)  # 不显示刻度标签

        ax4 = fig2.add_subplot(gs2[1])
        error_u = np.abs((show_u_pred - show_u_label) / (show_u_label + 1e-8))
        error_sim1 = np.abs((show_sim1_pred - show_u_label) / (show_u_label + 1e-8))
        error_sim2 = np.abs((show_sim2_pred - show_u_label) / (show_u_label + 1e-8))
        error_sim3 = np.abs((show_sim3_pred - show_u_label) / (show_u_label + 1e-8))
        ax4.plot(x_axis, error_u, color=colors[1], linewidth=1, label='Prediction')
        ax4.plot(x_axis, error_sim1, color=colors[2], linewidth=0.3, label='k=0.1')
        ax4.plot(x_axis, error_sim2, color=colors[3], linewidth=0.3, label='k=0.2')
        ax4.plot(x_axis, error_sim3, color=colors[4], linewidth=0.3, label='k=0.3')
        ax4.set_ylabel('Rel. err.', fontdict={'family': 'Times New Roman', 'size': 12})
        ax4.set_xlabel("Time", fontdict={'family': 'Times New Roman', 'size': 12})
        ax4.set_ylim(0, 1)
        ax4.tick_params(axis='both', labelsize=10)
        #ax4.legend(loc="upper right", prop={'family': 'Times New Roman', 'size': 10}, frameon=False)

        fig2.align_ylabels()
        plt.tight_layout()
        plt.show()

        x_axis = range(0,len(show_label))

        error = np.abs((show_label-show_pred)/(show_label))
        error2 = np.abs((show_label-show_pred)/(show_label.mean()))
        
        corr,_= pearsonr(show_label, show_pred)
        #print("error:",error.mean(),error.max())
        print("corr:",corr)
        mse = np.mean((show_pred-show_label)**2)
        mae = np.mean(np.absolute(show_pred-show_label))
       # mse_ = np.mean((preds.flatten()-labels.flatten())**2)
       # mae_ = np.mean(np.absolute(preds.flatten()-labels.flatten()))
        print("mae:{} mse:{}".format(mae,mse))
        print("ARD:{} MAPE:{}".format(error2.mean(),error.mean()))



    def save_preds(self, epoch):
        '''
        save prediction results
        '''
        self.load_model(epoch, self.save_path, self._n_exp)

        for mode in ['train', 'val', 'test']:
            labels = []
            preds = []
            inputs = []
            with torch.no_grad():
                self.model.eval()
                for _, (X, label) in enumerate(self.data[mode + '_loader']):
                    X, label = self._check_device([X, label])
                    pred, label = self.test_batch(X, label)
                    labels.append(label.cpu())
                    preds.append(pred.cpu())
                    inputs.append(X.cpu())
            labels = torch.cat(labels, dim=0)
            preds = torch.cat(preds, dim=0)
            inputs = torch.cat(inputs, dim=0)

            np.save(os.path.join(self.save_path, mode + '_preds.npy'), preds)
            np.save(os.path.join(self.save_path, mode + '_labels.npy'), labels)



import numpy as np
import torch
from torch.optim.lr_scheduler import MultiStepLR
from torch.optim import Adam
from utils import graph_algo
class Trainer(BaseTrainer):
    def __init__(self, **args):
        super(Trainer, self).__init__(**args)
        """ self._optimizer = Adam(self.model.parameters(), self._base_lr)
        self._lr_scheduler = MultiStepLR(self._optimizer,
                                         self._steps,
                                         gamma=self._lr_decay_ratio) """
