import torch
import numpy as np
import os
import time
import argparse
import yaml
import pickle
import scipy.sparse as sp
from scipy.sparse import linalg
import torch.nn as nn
import torch
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)
print(current_dir)
from utils.helper import get_dataloader, check_device
from utils.metrics import masked_mae
from newmodel import QueryNetwork,CorrectNet

from utils.args import get_public_config, str_to_bool

def get_config():
    parser = get_public_config()
    args = parser.parse_args()
    args.steps = [100,150]
    print(args)

    folder_name = '{}-{}'.format(args.n_hidden,args.dropout)
    args.log_dir = './logs/{}/{}/{}/'.format(args.dataset,
                                             args.model_name,
                                             folder_name)


    args.datapath = os.path.join('./data', args.dataset)

    if args.seed != 0:
        torch.manual_seed(args.seed)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    return args


def main():
    args = get_config()
    device = check_device()

    """ QueryNet = QueryNetwork(
        input_channel = args.input_dim,
        output_channel = args.output_dim,
        hidden_channels = args.hidden_channels,
        dropout=args.dropout
    ) """
    QueryNet = QueryNetwork()
    CorrectNt= CorrectNet()

    data = get_dataloader(args.datapath,
                          args.batch_size,
                          args.input_dim,
                          args.output_dim)


    from trainer import Trainer

    trainer = Trainer(QueryNet=QueryNet,
                      CorrectNet = CorrectNt,
                      data=data,
                      base_lr=args.base_lr,
                      steps=[100, 160],
                      lr_decay_ratio=args.lr_decay_ratio,
                      log_dir=args.log_dir,
                      n_exp=args.n_exp,
                      max_epochs=args.max_epochs,
                      patience=args.patience,
                      device=device)
    

    if args.mode == 'train':
        trainer.train()
        trainer.test(-1, 'test')
    else:
        trainer.test(-1, args.mode)


if __name__ == "__main__":
    main()
