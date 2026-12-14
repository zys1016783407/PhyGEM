import argparse


def str_to_bool(value):
    if isinstance(value, bool):
        return value
    if value.lower() in {'false', 'f', '0', 'no', 'n'}:
        return False
    elif value.lower() in {'true', 't', '1', 'yes', 'y'}:
        return True
    raise ValueError(f'{value} is not a valid boolean value')

def get_public_config():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='train',help='train or test')
    parser.add_argument('--n_exp', type=int, default=0,
                        help='experiment index')
    parser.add_argument('--gpu', type=int, default=0, help='which gpu to run')
    parser.add_argument('--seed', type=int, default=2333)
    
    
    # set
    parser.add_argument('--model_name', type=str, default='mymodel4',
                        help='which model to train')
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--n_hidden', type=int, default=64)
    parser.add_argument('--base_lr', type=float, default=1e-3)
    parser.add_argument('--lr_decay_ratio', type=float, default=1)

    # data
    parser.add_argument('--dataset', type=str, default='jc_data')
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--seq_len', type=int, default=30) #num_time
    parser.add_argument('--horizon', type=int, default=30) #out_time
    parser.add_argument('--input_dim', type=int, default=3)
    parser.add_argument('--output_dim', type=int, default=1)
    parser.add_argument('--output_sensor', type=int, default=1)
    parser.add_argument('--hidden_channels', type=list, default=[32, 64, 32])

    # training
    parser.add_argument('--max_epochs', type=int, default=500) 
    parser.add_argument('--patience', type=int, default=200)

    # test
    parser.add_argument('--save_preds', type=bool, default=False)
    return parser