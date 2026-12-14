from torch.utils.data import DataLoader, TensorDataset
import torch
from torch import Tensor
import numpy as np
import os
from utils.scaler import StandardScaler,MinMaxScaler

def get_dataloader(datapath, batch_size, input_dim, output_dim,mode='train'):
    '''
    get data loader from preprocessed data
    '''
    data = {}
    processed = {}
    results = {}
    #########对训练集做归一化##############
    cat_data = np.load(os.path.join(datapath, 'train.npz'))
    data['s_train'] = cat_data['s']
    data['x_train'] = cat_data['x']
    data['y_train'] = cat_data['y']

    scalers = []
    for i in range(input_dim):  #c,t,x
        #scalers.append(StandardScaler(mean=data['x_train'][..., i].mean(),std=data['x_train'][..., i].std()))
        scalers.append(MinMaxScaler(min=data['s_train'][..., i].min(),
                                    max=data['s_train'][..., i].max()))
    for i in range(1,input_dim):
        data['x_train'][...,i-1]=scalers[i].transform(data['x_train'][...,i-1])
    for i in range(output_dim):
        data['y_train'][...,i]=scalers[i].transform(data['y_train'][...,i])

    s = Tensor(data['s_train'])
    x = Tensor(data['x_train'])
    y = Tensor(data['y_train'])

    processed['train'] = TensorDataset(s,x,y)
    results['train_loader'] = DataLoader(processed['train'], batch_size, shuffle=True)

    ##############对测试集做归一化####################
    cat_data_test = np.load(os.path.join(datapath, 'test.npz'))
    data['s_test'] = cat_data_test['s']
    data['x_test'] = cat_data_test['x']
    data['y_test'] = cat_data_test['y']

    for i in range(1,input_dim):
        data['x_test'][...,i-1]=scalers[i].transform(data['x_test'][...,i-1])
    for i in range(output_dim):
        data['y_test'][...,i]=scalers[i].transform(data['y_test'][...,i])

    ts = Tensor(data['s_test'])
    tx = Tensor(data['x_test'])
    ty = Tensor(data['y_test'])

    processed['test'] = TensorDataset(ts,tx,ty)
    results['test_loader'] = DataLoader(processed['test'],batch_size=batch_size,shuffle=False)

    ############打印look look对不对##############
    print('train_xy: {}\t test:{}'.format(len(results['train_loader'].dataset),
                                          len(results['test_loader'].dataset)))
    results['scalers'] = scalers
    return results


def check_device(device=None):
    if device is None:
        print("`device` is missing, try to train and evaluate the model on default device.")
        if torch.cuda.is_available():
            print("cuda device is available, place the model on the device.")
            return torch.device("cuda")
        else:
            print("cuda device is not available, place the model on cpu.")
            return torch.device("cpu")
    else:
        if isinstance(device, torch.device):
            return device
        else:
            return torch.device(device)
