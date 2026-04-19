import os
import math
import random
import pickle
import json
import io

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from torch.utils import data
from torch.autograd import Variable

import datetime, shutil, argparse, logging, sys

import utils
import time
from trajectory_augmenter import TrajectoryAugmenter
from sparse_adapter import (
    SparseObservationGenerator,
    SparseTrajectoryAdapter,
    linear_interpolate_sparse_sequence,
)

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d import Axes3D
from PIL import Image
from thop import profile


def str2bool(value):
    if isinstance(value, bool):
        return value
    lowered = value.lower()
    if lowered in {'true', '1', 'yes', 'y'}:
        return True
    if lowered in {'false', '0', 'no', 'n'}:
        return False
    raise argparse.ArgumentTypeError('Boolean value expected.')


def parse_args():

    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', default=3, type=int)
    parser.add_argument('--gpu_deterministic', type=bool, default=False, help='set cudnn in deterministic mode (slow)')
    parser.add_argument("--data_scale", default=60, type=float)
    parser.add_argument("--dec_size", default=[1024, 512, 1024], type=list)
    parser.add_argument("--enc_dest_size", default=[256, 128], type=list)
    parser.add_argument("--enc_latent_size", default=[256, 512], type=list)
    parser.add_argument("--enc_past_size", default=[512, 256], type=list)
    parser.add_argument("--predictor_hidden_size", default=[1024, 512, 256], type=list)
    parser.add_argument("--non_local_theta_size", default=[256, 128, 64], type=list)
    parser.add_argument("--non_local_phi_size", default=[256, 128, 64], type=list)
    parser.add_argument("--non_local_g_size", default=[256, 128, 64], type=list)
    parser.add_argument("--non_local_dim", default=128, type=int)
    parser.add_argument("--fdim", default=16, type=int)
    parser.add_argument("--future_length", default=12, type=int)
    parser.add_argument("--device", default=0, type=int)
    parser.add_argument("--kld_coeff", default=0.5, type=float)
    parser.add_argument("--future_loss_coeff", default=1, type=float)
    parser.add_argument("--dest_loss_coeff", default=2, type=float)
    parser.add_argument("--learning_rate", default=0.0005, type=float)
    parser.add_argument("--lr_decay_step_size", default=4, type=int)
    parser.add_argument("--lr_decay_gamma", default=0.5, type=float)
    parser.add_argument("--mu", default=0, type=float)
    parser.add_argument("--n_values", default=20, type=int)
    parser.add_argument("--nonlocal_pools", default=3, type=int)
    parser.add_argument("--num_epochs", default=100, type=int)
    parser.add_argument("--num_workers", default=1, type=int)
    parser.add_argument("--past_length", default=8, type=int)
    parser.add_argument("--sigma", default=1.3, type=float)
    parser.add_argument("--zdim", default=16, type=int)
    parser.add_argument("--print_log", default=6, type=int)
    parser.add_argument("--sub_goal_indexes", default=[2, 5, 8, 11], type=list)


    parser.add_argument('--e_prior_sig', type=float, default=2, help='prior of ebm z')
    parser.add_argument('--e_init_sig', type=float, default=2, help='sigma of initial distribution')
    parser.add_argument('--e_activation', type=str, default='lrelu', choices=['gelu', 'lrelu', 'swish', 'mish'])
    parser.add_argument('--e_activation_leak', type=float, default=0.2)
    parser.add_argument('--e_energy_form', default='identity', choices=['identity', 'tanh', 'sigmoid', 'softplus'])
    parser.add_argument('--e_l_steps', type=int, default=20, help='number of langevin steps')
    parser.add_argument('--e_l_steps_pcd', type=int, default=20, help='number of langevin steps')
    parser.add_argument('--e_l_step_size', type=float, default=0.4, help='stepsize of langevin')
    parser.add_argument('--e_l_with_noise', default=True, type=bool, help='noise term of langevin')
    parser.add_argument('--e_sn', default=False, type=bool, help='spectral regularization')
    parser.add_argument('--e_lr', default=0.00003, type=float)
    parser.add_argument('--e_is_grad_clamp', type=bool, default=False, help='whether doing the gradient clamp')
    parser.add_argument('--e_max_norm', type=float, default=25, help='max norm allowed')
    parser.add_argument('--e_decay', default=1e-4, help='weight decay for ebm')
    parser.add_argument('--e_gamma', default=0.998, help='lr decay for ebm')
    parser.add_argument('--e_beta1', default=0.9, type=float)
    parser.add_argument('--e_beta2', default=0.999, type=float)
    parser.add_argument('--memory_size', default=200000, type=int)


    parser.add_argument('--dataset_name', type=str, default='eth')
    parser.add_argument('--dataset_folder', type=str, default='dataset')
    parser.add_argument('--obs',type=int,default=8)
    parser.add_argument('--preds',type=int,default=12)
    parser.add_argument('--delim',type=str,default='\t')
    parser.add_argument('--verbose',action='store_true')
    parser.add_argument('--val_size',type=int, default=0)
    parser.add_argument('--batch_size',type=int,default=70)

    parser.add_argument('--ny', type=int, default=1)
    parser.add_argument('--model_path', type=str, default='saved_models/lbebm3D_scene1.pt')
    parser.add_argument('--test_mode', default=False, action='store_true', help='Bool type')
    parser.add_argument('--vis', type=bool, default=False, help='whether visualize predicted results')
    parser.add_argument('--lstm_layers', type=int, default=1)
    parser.add_argument('--state_layers', type=int, default=3)
    parser.add_argument('--use_sparse_adapter', action='store_true', help='enable sparse trajectory adapter pipeline')
    parser.add_argument('--sparse_direct_mode', action='store_true', help='enable direct sparse trajectory prediction without completion')
    parser.add_argument('--adapter_model_path', type=str, default='saved_models/sparse_adapter_scene1.pt')
    parser.add_argument('--adapter_hidden_dim', type=int, default=64)
    parser.add_argument('--adapter_num_layers', type=int, default=2)
    parser.add_argument('--adapter_dropout', type=float, default=0.1)
    parser.add_argument('--adapter_learning_rate', type=float, default=0.001)
    parser.add_argument('--adapter_recon_coeff', type=float, default=1.0)
    parser.add_argument('--adapter_recon_axis_weights', type=float, nargs=3, default=[1.0, 1.0, 1.0], help='x/y/z weights for sparse adapter reconstruction loss')
    parser.add_argument('--adapter_smooth_coeff', type=float, default=0.05)
    parser.add_argument('--adapter_consistency_coeff', type=float, default=1.0)
    parser.add_argument('--adapter_feature_coeff', type=float, default=0.1)
    parser.add_argument('--sparse_random_rate', type=float, default=0.1)
    parser.add_argument('--sparse_burst_rate', type=float, default=0.05)
    parser.add_argument('--sparse_min_burst', type=int, default=2)
    parser.add_argument('--sparse_max_burst', type=int, default=6)
    parser.add_argument('--sparse_keep_ends', type=bool, default=True)
    parser.add_argument('--fixed_sparse_val', type=str2bool, nargs='?', const=True, default=True, help='reuse the same sparse corruption pattern for every validation epoch')
    parser.add_argument('--fixed_sparse_test', type=str2bool, nargs='?', const=True, default=True, help='reuse the same sparse corruption pattern for evaluation')
    parser.add_argument('--sparse_val_seed', type=int, default=17)
    parser.add_argument('--sparse_eval_seed', type=int, default=23)
    parser.add_argument('--min_valid_points', type=int, default=3)
    parser.add_argument('--sparse_eval_mode', type=str, default='all', choices=['dense', 'sparse', 'all'])
    parser.add_argument('--sparse_baseline', type=str, default='all', choices=['all', 'direct', 'linear', 'adapter'])
    parser.add_argument('--early_stop_patience', type=int, default=10)
    parser.add_argument('--early_stop_min_epochs', type=int, default=20)
    parser.add_argument('--early_stop_min_delta', type=float, default=0.005)
    parser.add_argument('--adapter_plateau_patience', type=int, default=4)
    parser.add_argument('--adapter_plateau_factor', type=float, default=0.5)
    parser.add_argument('--adapter_plateau_min_lr', type=float, default=1e-6)
    parser.add_argument('--sparse_direct_model_path', type=str, default='saved_models/sparse_direct_scene1.pt')
    parser.add_argument('--sparse_direct_hidden_dim', type=int, default=64)
    parser.add_argument('--sparse_direct_num_layers', type=int, default=1)
    parser.add_argument('--sparse_direct_dropout', type=float, default=0.1)
    parser.add_argument('--sparse_direct_freeze_future_head', action='store_true', help='initialize sparse-direct model from --model_path and freeze all modules except the sparse past encoder')
    parser.add_argument('--visualize_sparse_pipeline', action='store_true', help='visualize a single sparse trajectory sample')
    parser.add_argument('--visualize_split', type=str, default='test', choices=['train', 'val', 'test'])
    parser.add_argument('--sample_index', type=int, default=0)
    parser.add_argument('--viz_output_dir', type=str, default='')
    parser.add_argument('--viz_seed', type=int, default=7)
    parser.add_argument('--gif_fps', type=int, default=4)
    parser.add_argument('--elev', type=float, default=24.0)
    parser.add_argument('--azim', type=float, default=-58.0)
    parser.add_argument('--trajectory_file', type=str, default='')
    parser.add_argument('--agent_id', type=float, default=None)
    parser.add_argument('--best_of_n', type=int, default=None)
    parser.add_argument('--focus_range', type=float, default=3.5)
    parser.add_argument('--headlight_steps', type=int, default=4)
    parser.add_argument('--max_frames_to_record', type=int, default=240)

    return parser.parse_args()


def set_gpu(gpu):
    torch.cuda.set_device('cuda:{}'.format(gpu))

def get_exp_id(file):
    return os.path.splitext(os.path.basename(file))[0]

def get_output_dir(exp_id):
    t = datetime.datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
    output_dir = os.path.join('output/' + exp_id, t)
    os.makedirs(output_dir, exist_ok=True)
    return output_dir

def setup_logging(name, output_dir, console=True):
    log_format = logging.Formatter("%(asctime)s : %(message)s")
    logger = logging.getLogger(name)
    logger.handlers = []
    output_file = os.path.join(output_dir, 'output.log')
    file_handler = logging.FileHandler(output_file)
    file_handler.setFormatter(log_format)
    logger.addHandler(file_handler)
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(log_format)
        logger.addHandler(console_handler)
    logger.setLevel(logging.INFO)
    return logger

def set_cuda(deterministic=True):
    if torch.cuda.is_available():
        if not deterministic:
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True
        else:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

def set_seed(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

def copy_source(file, output_dir):
    shutil.copyfile(file, os.path.join(output_dir, os.path.basename(file)))


def main():

    exp_id = get_exp_id(__file__)
    output_dir = get_output_dir(exp_id)
    copy_source(__file__, output_dir)

    args = parse_args()
    if args.use_sparse_adapter and args.sparse_direct_mode:
        raise ValueError("--use_sparse_adapter and --sparse_direct_mode are mutually exclusive.")
    set_gpu(args.device)
    set_cuda(deterministic=args.gpu_deterministic)
    set_seed(args.seed)
    args.way_points = list(set(list(range(args.future_length))) - set(args.sub_goal_indexes))

    logger = setup_logging('job{}'.format(0), output_dir, console=True)
    logger.info(args)

    if args.visualize_sparse_pipeline:
        pass
    elif not args.test_mode:
        if args.val_size==0:
            train_dataset, _ = utils.create_dataset(args.dataset_folder,args.dataset_name,0,args.obs,args.preds,delim=args.delim,train=True, verbose=True)
            val_dataset, _ = utils.create_dataset(args.dataset_folder,args.dataset_name,0,args.obs,args.preds,delim=args.delim,train=False, verbose=True)
        else:
            train_dataset, val_dataset = utils.create_dataset(args.dataset_folder, args.dataset_name, args.val_size,args.obs, args.preds, delim=args.delim, train=True, verbose=args.verbose)
    else:
        test_dataset, _ =  utils.create_dataset(args.dataset_folder,args.dataset_name,0,args.obs,args.preds,delim=args.delim,train=False,eval=True, verbose=True)

    if args.visualize_sparse_pipeline:
        pass
    elif not args.test_mode:
        tr_dl = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
        val_dl = torch.utils.data.DataLoader(val_dataset, batch_size=args.batch_size*10, shuffle=False, num_workers=args.num_workers)
    else:
        test_dl = torch.utils.data.DataLoader(test_dataset, batch_size=args.batch_size*10, shuffle=False, num_workers=args.num_workers)
    
    trajaugmenter = TrajectoryAugmenter()
    sparse_generator = SparseObservationGenerator(
        random_rate=args.sparse_random_rate,
        burst_rate=args.sparse_burst_rate,
        min_burst=args.sparse_min_burst,
        max_burst=args.sparse_max_burst,
        keep_ends=args.sparse_keep_ends,
    )
    axis_limits = None

    def initial_pos(traj_batches):
        batches = []
        for b in traj_batches:
            starting_pos = b[:,7,:].copy()/1000
            batches.append(starting_pos)
        return batches

    def sample_p_0(n, nz=16):
        return args.e_init_sig * torch.randn(*[n, nz]).double().cuda()

    def calculate_loss_3dtraj_3d_offset(dest, dest_recon_x, dest_recon_y, dest_recon_z, mean, log_var, criterion, future, \
                interpolated_future_x, interpolated_future_y, interpolated_future_z, sub_goal_indexes, offset_x, offset_y, offset_z):
        dest_trans = dest.view(-1, dest.shape[1]//3, 3)
        dest_x = dest_trans[:,:,0]
        dest_y = dest_trans[:,:,1]
        dest_z = dest_trans[:,:,2]
        
        dest_x_loss = criterion(dest_x, dest_recon_x)
        dest_y_loss = criterion(dest_y, dest_recon_y)
        dest_z_loss = criterion(dest_z, dest_recon_z)

        future_trans = future.view(-1, future.shape[1]//3, 3)
        future_x = future_trans[:,:,0]
        future_y = future_trans[:,:,1]
        future_z = future_trans[:,:,2]

        future_x_loss = criterion(future_x, interpolated_future_x)
        future_y_loss = criterion(future_y, interpolated_future_y)
        future_z_loss = criterion(future_z, interpolated_future_z)

        s = len(offset_x)
        offset_loss_avg_x = 0
        offset_loss_avg_y = 0
        offset_loss_avg_z = 0
        pred_offset_x = torch.zeros_like(offset_x[0])
        pred_offset_y = torch.zeros_like(offset_x[0])
        pred_offset_z = torch.zeros_like(offset_x[0])
        
        for i in range(s):
            offset_xi = offset_x[i]
            offset_yi = offset_y[i]
            offset_zi = offset_z[i]
            pred_offset_x += offset_xi
            pred_offset_y += offset_yi
            pred_offset_z += offset_zi

            offset_x_loss = criterion(future_x, interpolated_future_x+pred_offset_x)
            offset_y_loss = criterion(future_y, interpolated_future_y+pred_offset_y)
            offset_z_loss = criterion(future_z, interpolated_future_z+pred_offset_z)

            offset_loss_avg_x += offset_x_loss
            offset_loss_avg_y += offset_y_loss
            offset_loss_avg_z += offset_z_loss
        offset_loss_avg_x /= s
        offset_loss_avg_y /= s
        offset_loss_avg_z /= s

        kl = -0.5 * torch.sum(1 + log_var - mean.pow(2) - log_var.exp())

        interpolated_future_x = interpolated_future_x.view(dest.size(0), future.size(1)//3, 1)[:, sub_goal_indexes, :].view(dest.size(0), -1)
        interpolated_future_y = interpolated_future_y.view(dest.size(0), future.size(1)//3, 1)[:, sub_goal_indexes, :].view(dest.size(0), -1)
        interpolated_future_z = interpolated_future_z.view(dest.size(0), future.size(1)//3, 1)[:, sub_goal_indexes, :].view(dest.size(0), -1)

        subgoal_x_reg = criterion(dest_recon_x, interpolated_future_x)
        subgoal_y_reg = criterion(dest_recon_y, interpolated_future_y)
        subgoal_z_reg = criterion(dest_recon_z, interpolated_future_z)

        return dest_x_loss, dest_y_loss, dest_z_loss, future_x_loss, future_y_loss, future_z_loss, kl, subgoal_x_reg, subgoal_y_reg, subgoal_z_reg, offset_x_loss, offset_y_loss, offset_z_loss

    class MLP(nn.Module):
        def __init__(self, input_dim, output_dim, hidden_size=(1024, 512), activation='relu', discrim=False, dropout=-1):
            super(MLP, self).__init__()
            dims = []
            dims.append(input_dim)
            dims.extend(hidden_size)
            dims.append(output_dim)
            self.layers = nn.ModuleList()
            for i in range(len(dims)-1):
                self.layers.append(nn.Linear(dims[i], dims[i+1]))

            if activation == 'relu':
                self.activation = nn.ReLU()
            elif activation == 'sigmoid':
                self.activation = nn.Sigmoid()

            self.sigmoid = nn.Sigmoid() if discrim else None
            self.dropout = dropout

        def forward(self, x):
            for i in range(len(self.layers)):
                x = self.layers[i](x)
                if i != len(self.layers)-1:
                    x = self.activation(x)
                    if self.dropout != -1:
                        x = nn.Dropout(min(0.1, self.dropout/3) if i == 1 else self.dropout)(x)
                elif self.sigmoid:
                    x = self.sigmoid(x)
            return x


    class SparsePastEncoder(nn.Module):
        def __init__(self, input_dim, hidden_dim, output_dim, num_layers=1, dropout=0.1):
            super(SparsePastEncoder, self).__init__()
            self.hidden_dim = hidden_dim
            self.gru = nn.GRU(
                input_size=input_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.proj = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, output_dim),
            )

        def forward(self, x):
            encoded, _ = self.gru(x)
            return self.proj(encoded[:, -1, :])


    class ReplayMemory(object):
        def __init__(self, capacity):
            self.capacity = capacity
            self.memory = []
            self.position = 0

        def push(self, input_memory):
            if len(self.memory) < self.capacity:
                self.memory.append(None)
            self.memory[self.position] = input_memory
            self.position = (self.position + 1) % self.capacity

        def sample(self, n=100):
            samples = random.sample(self.memory, n)
            return torch.cat(samples)

        def __len__(self):
            return len(self.memory)


    class LBEBM3D(nn.Module):
        def __init__(self, 
                    enc_past_size, 
                    enc_dest_size, 
                    enc_latent_size, 
                    dec_size, 
                    predictor_size, 
                    fdim, 
                    zdim, 
                    sigma, 
                    past_length, 
                    future_length,
                    sparse_direct=False,
                    past_input_dim=3,
                    sparse_hidden_dim=64,
                    sparse_num_layers=1,
                    sparse_dropout=0.1):
            super(LBEBM3D, self).__init__()
            self.zdim = zdim
            self.sigma = sigma
            self.past_length = past_length
            self.future_length = future_length
            self.sparse_direct = sparse_direct
            self.past_input_dim = past_input_dim
            self.nonlocal_pools = args.nonlocal_pools
            self.lstm_layers = args.lstm_layers
            self.state_layers = args.state_layers
            non_local_dim = args.non_local_dim
            non_local_phi_size = args.non_local_phi_size
            non_local_g_size = args.non_local_g_size
            non_local_theta_size = args.non_local_theta_size

            if self.sparse_direct:
                self.encoder_past = SparsePastEncoder(
                    input_dim=past_input_dim,
                    hidden_dim=sparse_hidden_dim,
                    output_dim=fdim,
                    num_layers=sparse_num_layers,
                    dropout=sparse_dropout,
                )
            else:
                self.encoder_past = MLP(input_dim=past_length*3, output_dim=fdim, hidden_size=enc_past_size)
            self.encoder_dest = MLP(input_dim=len(args.sub_goal_indexes)*3, output_dim=fdim, hidden_size=enc_dest_size)
            self.encoder_latent = MLP(input_dim=2*fdim, output_dim=2*zdim, hidden_size=enc_latent_size)

            # prediction for z axi trajectory
            self.decoder_z = MLP(input_dim=fdim+zdim, output_dim=len(args.sub_goal_indexes), hidden_size=dec_size)
            self.predictor_z = MLP(input_dim=2*fdim, output_dim=1*(future_length), hidden_size=predictor_size)

            # prediction for x aix trajectory
            self.decoder_x = MLP(input_dim=fdim+zdim, output_dim=len(args.sub_goal_indexes), hidden_size=dec_size)
            self.predictor_x = MLP(input_dim=2*fdim, output_dim=1*(future_length), hidden_size=predictor_size)

            self.decoder_y = MLP(input_dim=fdim+zdim, output_dim=len(args.sub_goal_indexes), hidden_size=dec_size)
            self.predictor_y = MLP(input_dim=2*fdim, output_dim=1*(future_length), hidden_size=predictor_size)

            self.non_local_theta = MLP(input_dim = fdim, output_dim = non_local_dim, hidden_size=non_local_theta_size)
            self.non_local_phi = MLP(input_dim = fdim, output_dim = non_local_dim, hidden_size=non_local_phi_size)
            self.non_local_g = MLP(input_dim = fdim, output_dim = fdim, hidden_size=non_local_g_size)

            self.EBM = nn.Sequential(
                nn.Linear(zdim + fdim, 200),
                nn.GELU(),
                nn.Linear(200, 200),
                nn.GELU(),
                nn.Linear(200, args.ny),
                )
                        
            self.replay_memory = ReplayMemory(args.memory_size)
            
            self.encoder_futurex = MLP(input_dim=3, output_dim=fdim, hidden_size=[128, 64])
            self.encoder_futurey = MLP(input_dim=3, output_dim=fdim, hidden_size=[128, 64])
            self.encoder_futurez = MLP(input_dim=3, output_dim=fdim, hidden_size=[128, 64])
            self.encoder_futures = MLP(input_dim=2*fdim, output_dim=fdim, hidden_size=[128, 64])            
            self.sc_lstm = SC_LSTM(fdim, fdim*4, 4, num_state=self.state_layers) # B x seq x N
            
            self.decoder_offsetx = nn.Linear(fdim*4, 1)
            self.decoder_offsety = nn.Linear(fdim*4, 1)
            self.decoder_offsetz = nn.Linear(fdim*4, 1)

            self.scale_weight_x = torch.nn.Parameter(torch.FloatTensor(1), requires_grad=True)
            self.scale_weight_y = torch.nn.Parameter(torch.FloatTensor(1), requires_grad=True)
            self.scale_weight_z = torch.nn.Parameter(torch.FloatTensor(1), requires_grad=True)

            self.scale_weight_x.data.fill_(15)
            self.scale_weight_y.data.fill_(15)
            self.scale_weight_z.data.fill_(15)

        def encode_past(self, past):
            if self.sparse_direct:
                past_seq = past.reshape(-1, self.past_length, self.past_input_dim)
                return self.encoder_past(past_seq)
            return self.encoder_past(past)

        def get_past_xyz(self, past):
            if self.sparse_direct:
                return past.reshape(-1, self.past_length, self.past_input_dim)[:, :, :3]
            return past.reshape(-1, past.shape[-1] // 3, 3)

        def forward(self, x, dest=None, mask=None, iteration=1, y=None):
            
            ftraj = self.encode_past(x)

            if mask:
                for _ in range(self.nonlocal_pools):
                    ftraj = self.non_local_social_pooling(ftraj, mask)

            if self.training:
                pcd = True if len(self.replay_memory) == args.memory_size else False
                if pcd:
                    z_e_0 = self.replay_memory.sample(n=ftraj.size(0)).clone().detach().cuda()
                else:
                    z_e_0 = sample_p_0(n=ftraj.size(0), nz=self.zdim)
                z_e_k, _ = self.sample_langevin_prior_z(Variable(z_e_0), ftraj, pcd=pcd, verbose=(iteration % 1000==0))
                for _z_e_k in z_e_k.clone().detach().cpu().split(1):
                    self.replay_memory.push(_z_e_k)
            else:
                z_e_0 = sample_p_0(n=ftraj.size(0), nz=self.zdim)
                z_e_k, _ = self.sample_langevin_prior_z(Variable(z_e_0), ftraj, pcd=False, verbose=(iteration % 1000==0), y=y)                        
            z_e_k = z_e_k.double().cuda()


            if self.training:
                dest_features = self.encoder_dest(dest)
                features = torch.cat((ftraj, dest_features), dim=1)
                latent =  self.encoder_latent(features)
                mu = latent[:, 0:self.zdim]
                logvar = latent[:, self.zdim:]

                var = logvar.mul(0.5).exp_()
                eps = torch.DoubleTensor(var.size()).normal_().cuda()
                z_g_k = eps.mul(var).add_(mu)
                z_g_k = z_g_k.double().cuda()

            if self.training:
                decoder_input = torch.cat((ftraj, z_g_k), dim=1)
            else:
                decoder_input = torch.cat((ftraj, z_e_k), dim=1)

            # prediction for z axi trajectory
            generated_dest_z = self.decoder_z(decoder_input) # (batch, 1x4)

            # prediction for x axi trajectory
            generated_dest_x = self.decoder_x(decoder_input) # (batch, 1x4)

            # prediction for z axi trajectory
            generated_dest_y = self.decoder_y(decoder_input) # (batch, 1x4)

            # combine generated destination
            generated_dest_x_trans = generated_dest_x.unsqueeze(2)
            generated_dest_y_trans = generated_dest_y.unsqueeze(2)
            generated_dest_z_trans = generated_dest_z.unsqueeze(2)
            generated_dest_xyz = torch.cat((generated_dest_x_trans, generated_dest_y_trans, generated_dest_z_trans), dim=-1)
            generated_dest_xyz = generated_dest_xyz.view(-1, generated_dest_z.shape[1]*3)

            if self.training:
                generated_dest_features = self.encoder_dest(generated_dest_xyz)
                prediction_features = torch.cat((ftraj, generated_dest_features), dim=1)

                # predict future coordinates
                pred_future_z = self.predictor_z(prediction_features)
                pred_future_x = self.predictor_x(prediction_features)
                pred_future_y = self.predictor_y(prediction_features)

                en_pos = self.ebm(z_g_k, ftraj).mean()
                en_neg = self.ebm(z_e_k.detach().clone(), ftraj).mean()
                cd = en_pos - en_neg

                offset_x_ms = []
                offset_y_ms = []
                offset_z_ms = []
                pred_future_x_refine = pred_future_x.clone().detach()
                pred_future_y_refine = pred_future_y.clone().detach()
                pred_future_z_refine = pred_future_z.clone().detach()
                for n in range(self.lstm_layers):
                    if n != 0:
                        pred_future_x_refine += offset_x
                        pred_future_y_refine += offset_y
                        pred_future_z_refine += offset_z
                    #  construct x, y, z
                    trans_x = self.get_past_xyz(x)
                    tem_x = torch.cat((trans_x[:,:,0], pred_future_x_refine),dim=-1)
                    tem_y = torch.cat((trans_x[:,:,1], pred_future_y_refine),dim=-1)
                    tem_z = torch.cat((trans_x[:,:,2], pred_future_z_refine),dim=-1)
                    tem_vx = tem_x[:,1:]-tem_x[:,:-1]
                    tem_vy = tem_y[:,1:]-tem_y[:,:-1]
                    tem_vz = tem_z[:,1:]-tem_z[:,:-1]

                    # coordinates
                    future_c_x = tem_x[:,2:]
                    future_c_y = tem_y[:,2:]
                    future_c_z = tem_z[:,2:]

                    # velocity
                    future_v_x = tem_vx[:,1:]
                    future_v_y = tem_vy[:,1:]
                    future_v_z = tem_vz[:,1:]

                    # acceleration
                    future_a_x = tem_vx[:,1:] - tem_vx[:,:-1]
                    future_a_y = tem_vy[:,1:] - tem_vy[:,:-1]
                    future_a_z = tem_vz[:,1:] - tem_vz[:,:-1]

                    cva_x = torch.cat((future_c_x.unsqueeze(2), future_v_x.unsqueeze(2), future_a_x.unsqueeze(2)), dim=-1) # B x seq x 3
                    cva_y = torch.cat((future_c_y.unsqueeze(2), future_v_y.unsqueeze(2), future_a_y.unsqueeze(2)), dim=-1)
                    cva_z = torch.cat((future_c_z.unsqueeze(2), future_v_z.unsqueeze(2), future_a_z.unsqueeze(2)), dim=-1)

                    cva_featurex = self.encoder_futurex(cva_x)
                    cva_featurey = self.encoder_futurey(cva_y)
                    cva_featurez = self.encoder_futurez(cva_z)

                    cva_feat = torch.cat((cva_featurex.unsqueeze(3), cva_featurey.unsqueeze(3), cva_featurez.unsqueeze(3)), dim=-1) # B x seq x fdim x 3

                    cva_maxfeat, _ = torch.max(cva_feat, dim=-1) # B x seq x fdim
                    cva_meanfeat = torch.mean(cva_feat, dim=-1) # B x seq x fdim
                    cva_features = torch.cat((cva_maxfeat, cva_meanfeat), dim=-1) # B x seq x 2*fdim
                    cva_features = self.encoder_futures(cva_features)
                    h_c, _, h_x, _, h_y, _, h_z, _ = self.sc_lstm(cva_featurex, cva_featurey, cva_featurez, cva_features)

                    length = pred_future_x.shape[1]
                    offset_x = self.scale_weight_x * torch.sigmoid(self.decoder_offsetx(h_x)[:,-length:,0])#[:,:,0]
                    offset_y = self.scale_weight_y * torch.sigmoid(self.decoder_offsety(h_y)[:,-length:,0])#[:,:,0]
                    offset_z = self.scale_weight_z * torch.sigmoid(self.decoder_offsetz(h_z)[:,-length:,0])#[:,:,0]

                    offset_x_ms.append(offset_x)
                    offset_y_ms.append(offset_y)
                    offset_z_ms.append(offset_z)

                return generated_dest_x, generated_dest_y, generated_dest_z, mu, logvar, pred_future_x, pred_future_y, pred_future_z, cd, en_pos, en_neg, pcd, offset_x_ms, offset_y_ms, offset_z_ms

            return generated_dest_xyz

        def ebm(self, z, condition, cls_output=False):
            condition_encoding = condition.detach().clone()
            z_c = torch.cat((z, condition_encoding), dim=1)
            conditional_neg_energy = self.EBM(z_c)
            assert conditional_neg_energy.shape == (z.size(0), args.ny)
            if cls_output:
                return - conditional_neg_energy
            else:
                return - conditional_neg_energy.logsumexp(dim=1)
        
        def sample_langevin_prior_z(self, z, condition, pcd=False, verbose=False, y=None):
            z = z.clone().detach()
            z.requires_grad = True
            _e_l_steps = args.e_l_steps_pcd if pcd else args.e_l_steps
            _e_l_step_size = args.e_l_step_size
            for i in range(_e_l_steps):
                if y is None:
                    en = self.ebm(z, condition)
                else:
                    en = self.ebm(z, condition, cls_output=True)[range(z.size(0)), y]
                z_grad = torch.autograd.grad(en.sum(), z)[0]

                z.data = z.data - 0.5 * _e_l_step_size * _e_l_step_size * (z_grad + 1.0 / (args.e_prior_sig * args.e_prior_sig) * z.data)
                if args.e_l_with_noise:
                    z.data += _e_l_step_size * torch.randn_like(z).data

                if (i % 5 == 0 or i == _e_l_steps - 1) and verbose:
                    if y is None:
                        print('Langevin prior {:3d}/{:3d}: energy={:8.3f}'.format(i+1, _e_l_steps, en.sum().item()))
                    else:
                        logger.info('Conditional Langevin prior {:3d}/{:3d}: energy={:8.3f}'.format(i + 1, _e_l_steps, en.sum().item()))

                z_grad_norm = z_grad.view(z_grad.size(0), -1).norm(dim=1).mean()

            return z.detach(), z_grad_norm


        def predict(self, past, generated_dest):
            ftraj = self.encode_past(past)
            generated_dest_features = self.encoder_dest(generated_dest)
            prediction_features = torch.cat((ftraj, generated_dest_features), dim=1)

            interpolated_future_z = self.predictor_z(prediction_features)
            interpolated_future_x = self.predictor_x(prediction_features)
            interpolated_future_y = self.predictor_y(prediction_features)

            for n in range(self.lstm_layers):
                if n != 0:
                    interpolated_future_x = interpolated_future_x + offset_x
                    interpolated_future_y = interpolated_future_y + offset_y
                    interpolated_future_z = interpolated_future_z + offset_z
                
                #  construct x, y, z
                trans_x = self.get_past_xyz(past)
                tem_x = torch.cat((trans_x[:,:,0], interpolated_future_x),dim=-1)
                tem_y = torch.cat((trans_x[:,:,1], interpolated_future_y),dim=-1)
                tem_z = torch.cat((trans_x[:,:,2], interpolated_future_z),dim=-1)
                tem_vx = tem_x[:,1:]-tem_x[:,:-1]
                tem_vy = tem_y[:,1:]-tem_y[:,:-1]
                tem_vz = tem_z[:,1:]-tem_z[:,:-1]

                # coordinates
                future_c_x = tem_x[:,2:]
                future_c_y = tem_y[:,2:]
                future_c_z = tem_z[:,2:]

                # velocity
                future_v_x = tem_vx[:,1:]
                future_v_y = tem_vy[:,1:]
                future_v_z = tem_vz[:,1:]

                # acceleration
                future_a_x = tem_vx[:,1:] - tem_vx[:,:-1]
                future_a_y = tem_vy[:,1:] - tem_vy[:,:-1]
                future_a_z = tem_vz[:,1:] - tem_vz[:,:-1]

                cva_x = torch.cat((future_c_x.unsqueeze(2), future_v_x.unsqueeze(2), future_a_x.unsqueeze(2)), dim=-1) # B x seq x 3
                cva_y = torch.cat((future_c_y.unsqueeze(2), future_v_y.unsqueeze(2), future_a_y.unsqueeze(2)), dim=-1)
                cva_z = torch.cat((future_c_z.unsqueeze(2), future_v_z.unsqueeze(2), future_a_z.unsqueeze(2)), dim=-1)

                cva_featurex = self.encoder_futurex(cva_x)
                cva_featurey = self.encoder_futurey(cva_y)
                cva_featurez = self.encoder_futurez(cva_z)

                cva_feat = torch.cat((cva_featurex.unsqueeze(3), cva_featurey.unsqueeze(3), cva_featurez.unsqueeze(3)), dim=-1) # B x seq x fdim x 3

                cva_maxfeat, _ = torch.max(cva_feat, dim=-1) # B x seq x fdim
                cva_meanfeat = torch.mean(cva_feat, dim=-1) # B x seq x fdim
                cva_features = torch.cat((cva_maxfeat, cva_meanfeat), dim=-1) # B x seq x 2*fdim
                cva_features = self.encoder_futures(cva_features)
                h_c, _, h_x, _, h_y, _, h_z, _ = self.sc_lstm(cva_featurex, cva_featurey, cva_featurez, cva_features)

                length = interpolated_future_x.shape[1]
                offset_x = self.scale_weight_x * torch.sigmoid(self.decoder_offsetx(h_x)[:,-length:,0])   
                offset_y = self.scale_weight_y * torch.sigmoid(self.decoder_offsety(h_y)[:,-length:,0])
                offset_z = self.scale_weight_z * torch.sigmoid(self.decoder_offsetz(h_z)[:,-length:,0])

            interpolated_future_x += offset_x
            interpolated_future_y += offset_y
            interpolated_future_z += offset_z
            
            interpolated_future_x_trans = interpolated_future_x.unsqueeze(2)
            interpolated_future_y_trans = interpolated_future_y.unsqueeze(2)
            interpolated_future_z_trans = interpolated_future_z.unsqueeze(2)
            interpolated_future = torch.cat((interpolated_future_x_trans, interpolated_future_y_trans, interpolated_future_z_trans), dim=-1)
            interpolated_future = interpolated_future.view(-1, interpolated_future_z.shape[1]*3)

            return interpolated_future

        def non_local_social_pooling(self, feat, mask):
            theta_x = self.non_local_theta(feat)
            phi_x = self.non_local_phi(feat).transpose(1,0)
            f = torch.matmul(theta_x, phi_x)
            f_weights = F.softmax(f, dim = -1)
            f_weights = f_weights * mask
            f_weights = F.normalize(f_weights, p=1, dim=1)
            pooled_f = torch.matmul(f_weights, self.non_local_g(feat))

            return pooled_f + feat


    class SC_LSTM(nn.Module):
        def __init__(self, input_sz, hidden_sz, reduce_sz, peephole=False, num_state=1):
            super(SC_LSTM, self).__init__()
            self.input_sz = input_sz
            self.hidden_size = hidden_sz
            self.peephole = peephole
            self.num_iter = num_state

            self.W_c = nn.Parameter(torch.Tensor(input_sz, hidden_sz * 4))
            self.U_c = nn.Parameter(torch.Tensor(hidden_sz, hidden_sz * 4))
            self.bias_c = nn.Parameter(torch.Tensor(hidden_sz * 4))
            self.W_x = nn.Parameter(torch.Tensor(input_sz, hidden_sz * 4))
            self.U_x = nn.Parameter(torch.Tensor(hidden_sz, hidden_sz * 4))
            self.bias_x = nn.Parameter(torch.Tensor(hidden_sz * 4))
            self.W_y = nn.Parameter(torch.Tensor(input_sz, hidden_sz * 4))
            self.U_y = nn.Parameter(torch.Tensor(hidden_sz, hidden_sz * 4))
            self.bias_y = nn.Parameter(torch.Tensor(hidden_sz * 4))
            self.W_z = nn.Parameter(torch.Tensor(input_sz, hidden_sz * 4))
            self.U_z = nn.Parameter(torch.Tensor(hidden_sz, hidden_sz * 4))
            self.bias_z = nn.Parameter(torch.Tensor(hidden_sz * 4))

            # state corelation
            self.W_rc1 = nn.Parameter(torch.Tensor(hidden_sz, hidden_sz//reduce_sz))
            self.W_rx1 = nn.Parameter(torch.Tensor(hidden_sz, hidden_sz//reduce_sz))
            self.W_ry1 = nn.Parameter(torch.Tensor(hidden_sz, hidden_sz//reduce_sz))
            self.W_rz1 = nn.Parameter(torch.Tensor(hidden_sz, hidden_sz//reduce_sz))

            self.W_cx = nn.Parameter(torch.Tensor(hidden_sz//reduce_sz*2, hidden_sz))
            self.W_cy = nn.Parameter(torch.Tensor(hidden_sz//reduce_sz*2, hidden_sz))
            self.W_cz = nn.Parameter(torch.Tensor(hidden_sz//reduce_sz*2, hidden_sz))
            self.bias_cx = nn.Parameter(torch.Tensor(hidden_sz))
            self.bias_cy = nn.Parameter(torch.Tensor(hidden_sz))
            self.bias_cz = nn.Parameter(torch.Tensor(hidden_sz))
            self.W_cxyz = nn.Parameter(torch.Tensor(hidden_sz, hidden_sz))

            # state aggregation
            self.W_rc2 = nn.Parameter(torch.Tensor(hidden_sz, hidden_sz//reduce_sz))
            self.W_rx2 = nn.Parameter(torch.Tensor(hidden_sz, hidden_sz//reduce_sz))
            self.W_ry2 = nn.Parameter(torch.Tensor(hidden_sz, hidden_sz//reduce_sz))
            self.W_rz2 = nn.Parameter(torch.Tensor(hidden_sz, hidden_sz//reduce_sz))

            self.W_tcc = nn.Parameter(torch.Tensor(hidden_sz//reduce_sz*4, hidden_sz//reduce_sz))
            self.W_tcx = nn.Parameter(torch.Tensor(hidden_sz//reduce_sz*4, hidden_sz//reduce_sz))
            self.W_tcy = nn.Parameter(torch.Tensor(hidden_sz//reduce_sz*4, hidden_sz//reduce_sz))
            self.W_tcz = nn.Parameter(torch.Tensor(hidden_sz//reduce_sz*4, hidden_sz//reduce_sz))

            self.W_xc = nn.Parameter(torch.Tensor(hidden_sz//reduce_sz, hidden_sz))
            self.W_yc = nn.Parameter(torch.Tensor(hidden_sz//reduce_sz, hidden_sz))
            self.W_zc = nn.Parameter(torch.Tensor(hidden_sz//reduce_sz, hidden_sz))
            self.bias_xc = nn.Parameter(torch.Tensor(hidden_sz))
            self.bias_yc = nn.Parameter(torch.Tensor(hidden_sz))
            self.bias_zc = nn.Parameter(torch.Tensor(hidden_sz))
            self.W_xyzc = nn.Parameter(torch.Tensor(hidden_sz, hidden_sz))

            self.W_q = nn.Parameter(torch.Tensor(hidden_sz//reduce_sz, hidden_sz//reduce_sz))
            self.W_k = nn.Parameter(torch.Tensor(hidden_sz//reduce_sz, hidden_sz//reduce_sz))

            self.init_weights()
                    
        def init_weights(self):
            stdv = 1.0 / math.sqrt(self.hidden_size)
            for weight in self.parameters():
                weight.data.uniform_(-stdv, stdv)

        def state_extraction(self, h_tc, h_tx, h_ty, h_tz, c_tx, c_ty, c_tz):
            r_tc = h_tc @ self.W_rc1
            r_tx = h_tx @ self.W_rx1
            r_ty = h_ty @ self.W_ry1
            r_tz = h_tz @ self.W_rz1

            gate_tcx = torch.sigmoid(torch.cat((r_tc, r_tx), dim=-1) @ self.W_cx + self.bias_cx)
            gate_tcy = torch.sigmoid(torch.cat((r_tc, r_ty), dim=-1) @ self.W_cy + self.bias_cy)
            gate_tcz = torch.sigmoid(torch.cat((r_tc, r_tz), dim=-1) @ self.W_cz + self.bias_cz)

            cc_tx = c_tx + (h_tc * gate_tcx) @ self.W_cxyz
            cc_ty = c_ty + (h_tc * gate_tcy) @ self.W_cxyz
            cc_tz = c_tz + (h_tc * gate_tcz) @ self.W_cxyz

            return cc_tx, cc_ty, cc_tz
        
        def state_aggregation(self, h_tc, h_tx, h_ty, h_tz, c_tc):
            r_tc = h_tc @ self.W_rc2
            r_tx = h_tx @ self.W_rx2
            r_ty = h_ty @ self.W_ry2
            r_tz = h_tz @ self.W_rz2

            state_tc = torch.cat((r_tc, r_tx, r_ty, r_tz), dim=-1) @ self.W_tcc
            state_tx = torch.cat((r_tc, r_tx, r_ty, r_tz), dim=-1) @ self.W_tcx
            state_ty = torch.cat((r_tc, r_tx, r_ty, r_tz), dim=-1) @ self.W_tcy
            state_tz = torch.cat((r_tc, r_tx, r_ty, r_tz), dim=-1) @ self.W_tcz

            gate_txc = state_tx @ self.W_xc + self.bias_xc
            gate_tyc = state_ty @ self.W_yc + self.bias_yc
            gate_tzc = state_tz @ self.W_zc + self.bias_cz

            state_xyz =  torch.cat((state_tx.unsqueeze(1), state_ty.unsqueeze(1), state_tz.unsqueeze(1)),dim=1) # B x 3 x N
            query_tc = state_tc @ self.W_q # B x N
            key_txyz = state_xyz @ self.W_k # B x 3 x N

            att = torch.bmm(key_txyz, query_tc.unsqueeze(2)).squeeze() # B x 3
            att = torch.softmax(att, dim=-1) # B x 3
            if len(att.shape) == 1:
                att = att.unsqueeze(0)
            
            cc_tc = att[:,0:1] * (h_tx * gate_txc) + att[:,1:2] * (h_ty * gate_tyc) + att[:,2:3] * (h_tz * gate_tzc)
            cc_tc = cc_tc @ self.W_xyzc

            return cc_tc

        def forward(self, x, y, z, c, init_states_c=None, init_states_x=None, init_states_y=None, init_states_z=None):
            """Assumes x is of shape (batch, sequence, feature)"""
            bs, seq_sz, _ = x.size()
            hidden_seq_c = []
            hidden_seq_x = []
            hidden_seq_y = []
            hidden_seq_z = []
            if init_states_c is None:
                h_tc, c_tc = (torch.zeros(bs, self.hidden_size, dtype=torch.double).to(x.device), 
                            torch.zeros(bs, self.hidden_size, dtype=torch.double).to(x.device))
            else:
                h_tc, c_tc = init_states_c

            if init_states_x is None:
                h_tx, c_tx = (torch.zeros(bs, self.hidden_size, dtype=torch.double).to(x.device), 
                            torch.zeros(bs, self.hidden_size, dtype=torch.double).to(x.device))
            else:
                h_tx, c_tx = init_states_x

            if init_states_y is None:
                h_ty, c_ty = (torch.zeros(bs, self.hidden_size, dtype=torch.double).to(x.device), 
                            torch.zeros(bs, self.hidden_size, dtype=torch.double).to(x.device))
            else:
                h_ty, c_ty = init_states_y

            if init_states_z is None:
                h_tz, c_tz = (torch.zeros(bs, self.hidden_size, dtype=torch.double).to(x.device), 
                            torch.zeros(bs, self.hidden_size, dtype=torch.double).to(x.device))
            else:
                h_tz, c_tz = init_states_z

            HS = self.hidden_size
            for t in range(seq_sz):
                c_t = c[:, t, :]
                x_t = x[:, t, :]
                y_t = y[:, t, :]
                z_t = z[:, t, :]
                # batch the computations into a single matrix multiplication
                
                if self.peephole:
                    gates_c = c_t @ self.W_c + c_tc @ self.U_c + self.bias_c
                    gates_x = x_t @ self.W_x + c_tx @ self.U_x + self.bias_x
                    gates_y = y_t @ self.W_y + c_ty @ self.U_y + self.bias_y
                    gates_z = z_t @ self.W_z + c_tz @ self.U_z + self.bias_z
                else:
                    gates_c = c_t @ self.W_c + c_tc @ self.U_c + self.bias_c
                    gates_x = x_t @ self.W_x + c_tx @ self.U_x + self.bias_x
                    gates_y = y_t @ self.W_y + c_ty @ self.U_y + self.bias_y
                    gates_z = z_t @ self.W_z + c_tz @ self.U_z + self.bias_z
                    g_tc = torch.tanh(gates_c[:, HS*2:HS*3])
                    g_tx = torch.tanh(gates_x[:, HS*2:HS*3])
                    g_ty = torch.tanh(gates_y[:, HS*2:HS*3])
                    g_tz = torch.tanh(gates_z[:, HS*2:HS*3])
                
                i_tc, f_tc, o_tc = (
                    torch.sigmoid(gates_c[:, :HS]), # input
                    torch.sigmoid(gates_c[:, HS:HS*2]), # forget
                    torch.sigmoid(gates_c[:, HS*3:]), # output
                )
                i_tx, f_tx, o_tx = (
                    torch.sigmoid(gates_x[:, :HS]), # input
                    torch.sigmoid(gates_x[:, HS:HS*2]), # forget
                    torch.sigmoid(gates_x[:, HS*3:]), # output
                )
                i_ty, f_ty, o_ty = (
                    torch.sigmoid(gates_y[:, :HS]), # input
                    torch.sigmoid(gates_y[:, HS:HS*2]), # forget
                    torch.sigmoid(gates_y[:, HS*3:]), # output
                )
                i_tz, f_tz, o_tz = (
                    torch.sigmoid(gates_z[:, :HS]), # input
                    torch.sigmoid(gates_z[:, HS:HS*2]), # forget
                    torch.sigmoid(gates_z[:, HS*3:]), # output
                )
                
                if self.peephole:
                    c_tc = f_tc * c_tc + i_tc * torch.sigmoid(c_t @ self.W_c + self.bias_c)[:, HS*2:HS*3]
                    h_tc = torch.tanh(o_tc * c_tc)
                    c_tx = f_tx * c_tx + i_tx * torch.sigmoid(x_t @ self.W_x + self.bias_x)[:, HS*2:HS*3]
                    h_tx = torch.tanh(o_tx * c_tx)
                    c_ty = f_ty * c_ty + i_ty * torch.sigmoid(y_t @ self.W_y + self.bias_y)[:, HS*2:HS*3]
                    h_ty = torch.tanh(o_ty * c_ty)
                    c_tz = f_tz * c_tz + i_tz * torch.sigmoid(z_t @ self.W_z + self.bias_z)[:, HS*2:HS*3]
                    h_tz = torch.tanh(o_tz * c_tz)
                else:
                    c_tc = f_tc * c_tc + i_tc * g_tc
                    h_tc = o_tc * torch.tanh(c_tc)
                    c_tx = f_tx * c_tx + i_tx * g_tx
                    h_tx = o_tx * torch.tanh(c_tx)
                    c_ty = f_ty * c_ty + i_ty * g_ty
                    h_ty = o_ty * torch.tanh(c_ty)
                    c_tz = f_tz * c_tz + i_tz * g_tz
                    h_tz = o_tz * torch.tanh(c_tz)

                for i in range(self.num_iter):
                    cc_tx, cc_ty, cc_tz = self.state_extraction(h_tc, h_tx, h_ty, h_tz, c_tx, c_ty, c_tz)
                    cc_tc = self.state_aggregation(h_tc, h_tx, h_ty, h_tz, c_tc)
                    c_tc, c_tx, c_ty, c_tz = cc_tc, cc_tx, cc_ty, cc_tz
                
                    if self.peephole:
                        h_tc = torch.tanh(o_tc * c_tc)
                        h_tx = torch.tanh(o_tx * c_tx)
                        h_ty = torch.tanh(o_ty * c_ty)
                        h_tz = torch.tanh(o_tz * c_tz)
                    else:
                        h_tc = o_tc * torch.tanh(c_tc)
                        h_tx = o_tx * torch.tanh(c_tx)
                        h_ty = o_ty * torch.tanh(c_ty)
                        h_tz = o_tz * torch.tanh(c_tz)
                
                hidden_seq_c.append(h_tc.unsqueeze(0))
                hidden_seq_x.append(h_tx.unsqueeze(0))
                hidden_seq_y.append(h_ty.unsqueeze(0))
                hidden_seq_z.append(h_tz.unsqueeze(0))
                
            hidden_seq_c = torch.cat(hidden_seq_c, dim=0)
            hidden_seq_x = torch.cat(hidden_seq_x, dim=0)
            hidden_seq_y = torch.cat(hidden_seq_y, dim=0)
            hidden_seq_z = torch.cat(hidden_seq_z, dim=0)
            # reshape from shape (sequence, batch, feature) to (batch, sequence, feature)
            hidden_seq_c = hidden_seq_c.transpose(0, 1).contiguous()
            hidden_seq_x = hidden_seq_x.transpose(0, 1).contiguous()
            hidden_seq_y = hidden_seq_y.transpose(0, 1).contiguous()
            hidden_seq_z = hidden_seq_z.transpose(0, 1).contiguous()

            return hidden_seq_c, (h_tc, c_tc), hidden_seq_x, (h_tx, c_tx), hidden_seq_y, (h_ty, c_ty), hidden_seq_z, (h_tz, c_tz)

    def ensure_parent_dir(path):
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)

    def torch_load_checkpoint(ckpt_path):
        map_location = torch.device('cuda')
        try:
            return torch.load(ckpt_path, map_location=map_location)
        except pickle.UnpicklingError as exc:
            if 'Weights only load failed' not in str(exc):
                raise
            logger.info(
                "Checkpoint {} requires full pickle loading under this PyTorch version; retrying with weights_only=False.".format(
                    ckpt_path
                )
            )
            return torch.load(ckpt_path, map_location=map_location, weights_only=False)

    def load_checkpoint(module, ckpt_path, state_key='model_state_dict'):
        ckpt = torch_load_checkpoint(ckpt_path)
        if isinstance(ckpt, dict) and state_key in ckpt:
            module.load_state_dict(ckpt[state_key])
        else:
            module.load_state_dict(ckpt)
        return ckpt

    def load_partial_checkpoint(module, ckpt_path, state_key='model_state_dict', skip_prefixes=()):
        ckpt = torch_load_checkpoint(ckpt_path)
        if isinstance(ckpt, dict) and state_key in ckpt:
            source_state = ckpt[state_key]
        else:
            source_state = ckpt

        target_state = module.state_dict()
        matched_state = {}
        for key, value in source_state.items():
            if any(key.startswith(prefix) for prefix in skip_prefixes):
                continue
            if key in target_state and target_state[key].shape == value.shape:
                matched_state[key] = value

        target_state.update(matched_state)
        module.load_state_dict(target_state)
        return ckpt, matched_state.keys()

    def freeze_module(module):
        module.eval()
        for param in module.parameters():
            param.requires_grad = False

    def freeze_except(module, trainable_prefixes):
        module.train()
        for name, param in module.named_parameters():
            param.requires_grad = any(name.startswith(prefix) for prefix in trainable_prefixes)

    def prepare_batch(trajx, apply_augmentation=False):
        x = trajx['src'][:, :, :3].clone()
        y = trajx['trg'][:, :, :3].clone()
        frames = torch.as_tensor(trajx['frames'][:, :args.obs]).float()

        if apply_augmentation:
            x_aug = x.unsqueeze(0).permute(0, 1, 3, 2).contiguous()
            y_aug = y.unsqueeze(0).permute(0, 1, 3, 2).contiguous()
            x_aug, y_aug = trajaugmenter.augment(x_aug, y_aug)
            x = x_aug.squeeze(0).permute(0, 2, 1).contiguous()
            y = y_aug.squeeze(0).permute(0, 2, 1).contiguous()

        return x, y, frames

    def extract_subgoals(future_rel):
        return future_rel[:, args.sub_goal_indexes, :].contiguous().view(future_rel.size(0), -1)

    def compute_time_features(frame_index):
        relative_time = frame_index - frame_index[:, :1]
        relative_time = relative_time / relative_time[:, -1:].clamp_min(1.0)
        delta_t = torch.zeros_like(relative_time)
        delta_t[:, 1:] = frame_index[:, 1:] - frame_index[:, :-1]
        delta_t = delta_t / delta_t[:, 1:].amax(dim=1, keepdim=True).clamp_min(1.0)
        return relative_time, delta_t

    def gather_last_valid_reference(observed_abs, valid_mask):
        seq_len = valid_mask.shape[1]
        frame_ids = torch.arange(seq_len, device=valid_mask.device).view(1, -1)
        masked_ids = torch.where(valid_mask > 0.5, frame_ids, torch.zeros_like(frame_ids))
        last_valid_idx = masked_ids.max(dim=1).values.long()
        batch_ids = torch.arange(observed_abs.shape[0], device=observed_abs.device)
        return observed_abs[batch_ids, last_valid_idx].unsqueeze(1)

    def compute_sparse_motion_features(observed_rel, frame_index, valid_mask):
        batch_size, seq_len, _ = observed_rel.shape
        dtype = observed_rel.dtype
        device = observed_rel.device

        velocity = torch.zeros_like(observed_rel)
        acceleration = torch.zeros_like(observed_rel)
        time_since_last_valid = torch.zeros(batch_size, seq_len, 1, dtype=dtype, device=device)

        last_valid_pos = torch.zeros(batch_size, 3, dtype=dtype, device=device)
        last_valid_time = torch.zeros(batch_size, dtype=dtype, device=device)
        last_velocity = torch.zeros(batch_size, 3, dtype=dtype, device=device)
        has_last_valid = torch.zeros(batch_size, dtype=torch.bool, device=device)
        has_last_velocity = torch.zeros(batch_size, dtype=torch.bool, device=device)

        total_span = (frame_index[:, -1] - frame_index[:, 0]).to(dtype).clamp_min(1.0)

        for step in range(seq_len):
            current_valid = valid_mask[:, step] > 0.5
            current_time = frame_index[:, step].to(dtype)
            current_pos = observed_rel[:, step, :]

            if step > 0:
                since_last = torch.where(
                    has_last_valid,
                    (current_time - last_valid_time) / total_span,
                    torch.zeros_like(current_time),
                )
                time_since_last_valid[:, step, 0] = since_last

            valid_with_history = current_valid & has_last_valid
            if valid_with_history.any():
                dt = (current_time[valid_with_history] - last_valid_time[valid_with_history]).clamp_min(1.0).unsqueeze(1)
                current_velocity = (current_pos[valid_with_history] - last_valid_pos[valid_with_history]) / dt
                velocity[valid_with_history, step, :] = current_velocity

                valid_with_velocity = valid_with_history.clone()
                valid_with_velocity[valid_with_history] = has_last_velocity[valid_with_history]
                if valid_with_velocity.any():
                    dt_acc = (current_time[valid_with_velocity] - last_valid_time[valid_with_velocity]).clamp_min(1.0).unsqueeze(1)
                    acceleration[valid_with_velocity, step, :] = (
                        velocity[valid_with_velocity, step, :] - last_velocity[valid_with_velocity]
                    ) / dt_acc

            if current_valid.any():
                last_valid_pos[current_valid] = current_pos[current_valid]
                last_valid_time[current_valid] = current_time[current_valid]
                last_velocity[current_valid] = velocity[current_valid, step, :]
                has_last_velocity[current_valid] = has_last_valid[current_valid]
                has_last_valid[current_valid] = True
                time_since_last_valid[current_valid, step, 0] = 0.0

        return velocity, acceleration, time_since_last_valid

    def convert_to_relative(observed_abs, future_abs):
        reference = observed_abs[:, -1:, :]
        observed_rel = (observed_abs - reference) * args.data_scale
        future_rel = (future_abs - reference) * args.data_scale
        return observed_rel, future_rel, reference

    def prepare_sparse_direct_inputs(observed_abs, future_abs, frame_index, valid_mask):
        valid_mask = valid_mask.to(observed_abs.dtype)
        reference = gather_last_valid_reference(observed_abs, valid_mask)
        observed_rel = (observed_abs - reference) * args.data_scale
        observed_rel = observed_rel * valid_mask.unsqueeze(-1)
        future_rel = (future_abs - reference) * args.data_scale
        relative_time, delta_t = compute_time_features(frame_index)
        velocity, acceleration, time_since_last_valid = compute_sparse_motion_features(observed_rel, frame_index, valid_mask)
        sparse_features = torch.cat(
            (
                observed_rel,
                valid_mask.unsqueeze(-1),
                relative_time.unsqueeze(-1),
                delta_t.unsqueeze(-1),
                velocity,
                acceleration,
                time_since_last_valid,
            ),
            dim=-1,
        )
        return sparse_features.contiguous().view(observed_abs.size(0), -1), future_rel, reference

    def absolute_future(relative_future, reference):
        return relative_future.view(-1, args.future_length, 3) / args.data_scale + reference

    def predict_future_from_dest(model, past, generated_dest):
        ftraj = model.encode_past(past)
        generated_dest_features = model.encoder_dest(generated_dest)
        prediction_features = torch.cat((ftraj, generated_dest_features), dim=1)

        interpolated_future_z = model.predictor_z(prediction_features)
        interpolated_future_x = model.predictor_x(prediction_features)
        interpolated_future_y = model.predictor_y(prediction_features)

        for n in range(model.lstm_layers):
            if n != 0:
                interpolated_future_x = interpolated_future_x + offset_x
                interpolated_future_y = interpolated_future_y + offset_y
                interpolated_future_z = interpolated_future_z + offset_z

            trans_x = model.get_past_xyz(past)
            tem_x = torch.cat((trans_x[:, :, 0], interpolated_future_x), dim=-1)
            tem_y = torch.cat((trans_x[:, :, 1], interpolated_future_y), dim=-1)
            tem_z = torch.cat((trans_x[:, :, 2], interpolated_future_z), dim=-1)
            tem_vx = tem_x[:, 1:] - tem_x[:, :-1]
            tem_vy = tem_y[:, 1:] - tem_y[:, :-1]
            tem_vz = tem_z[:, 1:] - tem_z[:, :-1]

            future_c_x = tem_x[:, 2:]
            future_c_y = tem_y[:, 2:]
            future_c_z = tem_z[:, 2:]

            future_v_x = tem_vx[:, 1:]
            future_v_y = tem_vy[:, 1:]
            future_v_z = tem_vz[:, 1:]

            future_a_x = tem_vx[:, 1:] - tem_vx[:, :-1]
            future_a_y = tem_vy[:, 1:] - tem_vy[:, :-1]
            future_a_z = tem_vz[:, 1:] - tem_vz[:, :-1]

            cva_x = torch.cat((future_c_x.unsqueeze(2), future_v_x.unsqueeze(2), future_a_x.unsqueeze(2)), dim=-1)
            cva_y = torch.cat((future_c_y.unsqueeze(2), future_v_y.unsqueeze(2), future_a_y.unsqueeze(2)), dim=-1)
            cva_z = torch.cat((future_c_z.unsqueeze(2), future_v_z.unsqueeze(2), future_a_z.unsqueeze(2)), dim=-1)

            cva_featurex = model.encoder_futurex(cva_x)
            cva_featurey = model.encoder_futurey(cva_y)
            cva_featurez = model.encoder_futurez(cva_z)

            cva_feat = torch.cat((cva_featurex.unsqueeze(3), cva_featurey.unsqueeze(3), cva_featurez.unsqueeze(3)), dim=-1)
            cva_maxfeat, _ = torch.max(cva_feat, dim=-1)
            cva_meanfeat = torch.mean(cva_feat, dim=-1)
            cva_features = torch.cat((cva_maxfeat, cva_meanfeat), dim=-1)
            cva_features = model.encoder_futures(cva_features)
            _, _, h_x, _, h_y, _, h_z, _ = model.sc_lstm(cva_featurex, cva_featurey, cva_featurez, cva_features)

            length = interpolated_future_x.shape[1]
            offset_x = model.scale_weight_x * torch.sigmoid(model.decoder_offsetx(h_x)[:, -length:, 0])
            offset_y = model.scale_weight_y * torch.sigmoid(model.decoder_offsety(h_y)[:, -length:, 0])
            offset_z = model.scale_weight_z * torch.sigmoid(model.decoder_offsetz(h_z)[:, -length:, 0])

        interpolated_future_x += offset_x
        interpolated_future_y += offset_y
        interpolated_future_z += offset_z

        interpolated_future = torch.cat(
            (
                interpolated_future_x.unsqueeze(2),
                interpolated_future_y.unsqueeze(2),
                interpolated_future_z.unsqueeze(2),
            ),
            dim=-1,
        )
        return interpolated_future.view(-1, interpolated_future_z.shape[1] * 3)

    def run_backbone_batch(model, observed_abs, future_abs, best_of_n=20):
        observed_rel, future_rel, _ = convert_to_relative(observed_abs, future_abs)
        observed_rel = observed_rel.double().cuda()
        future_rel = future_rel.double().cuda()
        future_np = future_rel.detach().cpu().numpy()

        observed_flat = observed_rel.reshape(-1, observed_rel.shape[1] * observed_rel.shape[2])
        plan = future_np[:, args.sub_goal_indexes, :].reshape(future_np.shape[0], -1)
        all_plan_errs = []
        all_plans = []

        for _ in range(best_of_n):
            plan_recon = model.forward(observed_flat, mask=None)
            plan_recon = plan_recon.detach().cpu().numpy()
            all_plans.append(plan_recon)
            plan_err = np.linalg.norm(plan_recon - plan, axis=-1)
            all_plan_errs.append(plan_err)

        all_plan_errs = np.array(all_plan_errs)
        all_plans = np.array(all_plans)
        indices = np.argmin(all_plan_errs, axis=0)
        best_plan = all_plans[indices, np.arange(observed_flat.shape[0]), :]

        best_dest_err = np.linalg.norm(best_plan[:, -3:] - plan[:, -3:], axis=1).sum()

        best_plan = torch.DoubleTensor(best_plan).cuda()
        interpolated_future = model.predict(observed_flat, best_plan)
        interpolated_future = interpolated_future.detach().cpu().numpy()
        predicted_future = np.reshape(interpolated_future, (-1, args.future_length, 3))
        overall_err = np.linalg.norm(future_np - predicted_future, axis=-1).mean(axis=-1).sum()

        overall_err /= args.data_scale
        best_dest_err /= args.data_scale
        return overall_err, best_dest_err

    def run_sparse_direct_batch(model, observed_abs, future_abs, frame_index, valid_mask, best_of_n=20):
        sparse_features, future_rel, reference = prepare_sparse_direct_inputs(observed_abs, future_abs, frame_index, valid_mask)
        sparse_features = sparse_features.double().cuda()
        future_rel = future_rel.double().cuda()
        reference = reference.double().cuda()
        future_np = future_rel.detach().cpu().numpy()

        plan = future_np[:, args.sub_goal_indexes, :].reshape(future_np.shape[0], -1)
        all_plan_errs = []
        all_plans = []

        for _ in range(best_of_n):
            plan_recon = model.forward(sparse_features, mask=None)
            plan_recon = plan_recon.detach().cpu().numpy()
            all_plans.append(plan_recon)
            all_plan_errs.append(np.linalg.norm(plan_recon - plan, axis=-1))

        all_plan_errs = np.array(all_plan_errs)
        all_plans = np.array(all_plans)
        indices = np.argmin(all_plan_errs, axis=0)
        best_plan = all_plans[indices, np.arange(sparse_features.shape[0]), :]

        best_dest_err = np.linalg.norm(best_plan[:, -3:] - plan[:, -3:], axis=1).sum()

        best_plan = torch.DoubleTensor(best_plan).cuda()
        interpolated_future_rel = model.predict(sparse_features, best_plan)
        predicted_future_abs = absolute_future(interpolated_future_rel, reference)
        overall_err = np.linalg.norm(
            future_abs.detach().cpu().numpy() - predicted_future_abs.detach().cpu().numpy(),
            axis=-1,
        ).mean(axis=-1).sum()

        best_dest_err /= args.data_scale
        return overall_err, best_dest_err

    def select_sparse_baselines(adapter_available):
        if adapter_available and not args.test_mode:
            return ['direct', 'linear', 'adapter']
        if args.sparse_baseline == 'all':
            baselines = ['direct', 'linear']
            if adapter_available:
                baselines.append('adapter')
            return baselines
        return [args.sparse_baseline]

    def build_backbone():
        model = LBEBM3D(
            args.enc_past_size,
            args.enc_dest_size,
            args.enc_latent_size,
            args.dec_size,
            args.predictor_hidden_size,
            args.fdim,
            args.zdim,
            args.sigma,
            args.past_length,
            args.future_length)
        return model.double().cuda()

    def build_sparse_direct_model():
        model = LBEBM3D(
            args.enc_past_size,
            args.enc_dest_size,
            args.enc_latent_size,
            args.dec_size,
            args.predictor_hidden_size,
            args.fdim,
            args.zdim,
            args.sigma,
            args.past_length,
            args.future_length,
            sparse_direct=True,
            past_input_dim=13,
            sparse_hidden_dim=args.sparse_direct_hidden_dim,
            sparse_num_layers=args.sparse_direct_num_layers,
            sparse_dropout=args.sparse_direct_dropout,
        )
        return model.double().cuda()

    def compute_ade_fde(predicted_future, future_target):
        pred_np = predicted_future.detach().cpu().numpy()
        target_np = future_target.detach().cpu().numpy()
        errors = np.linalg.norm(target_np - pred_np, axis=-1)
        ade = errors.mean()
        fde = errors[:, -1].mean()
        return ade, fde

    def predict_best_future_abs(model, observed_abs, future_abs, best_of_n=20):
        observed_rel, future_rel, reference = convert_to_relative(observed_abs, future_abs)
        observed_rel = observed_rel.double().cuda()
        future_rel = future_rel.double().cuda()
        observed_flat = observed_rel.reshape(-1, observed_rel.shape[1] * observed_rel.shape[2])
        future_np = future_rel.detach().cpu().numpy()
        plan = future_np[:, args.sub_goal_indexes, :].reshape(future_np.shape[0], -1)
        all_plan_errs = []
        all_plans = []

        for _ in range(max(best_of_n, 1)):
            plan_recon = model.forward(observed_flat, mask=None)
            plan_recon = plan_recon.detach().cpu().numpy()
            all_plans.append(plan_recon)
            all_plan_errs.append(np.linalg.norm(plan_recon - plan, axis=-1))

        all_plan_errs = np.array(all_plan_errs)
        all_plans = np.array(all_plans)
        indices = np.argmin(all_plan_errs, axis=0)
        best_plan = all_plans[indices, np.arange(observed_flat.shape[0]), :]
        best_plan = torch.DoubleTensor(best_plan).cuda()
        reference = reference.double().cuda()
        with torch.no_grad():
            predicted_future_rel = model.predict(observed_flat, best_plan).view(-1, args.future_length, 3)
            predicted_future_abs = absolute_future(predicted_future_rel, reference)

        ade, fde = compute_ade_fde(predicted_future_abs, future_abs.double().cuda())
        return predicted_future_abs.detach().cpu(), ade, fde

    def predict_best_future_abs_sparse_direct(model, observed_abs, future_abs, frame_index, valid_mask, best_of_n=20):
        sparse_features, future_rel, reference = prepare_sparse_direct_inputs(observed_abs, future_abs, frame_index, valid_mask)
        sparse_features = sparse_features.double().cuda()
        future_rel = future_rel.double().cuda()
        reference = reference.double().cuda()
        future_np = future_rel.detach().cpu().numpy()
        plan = future_np[:, args.sub_goal_indexes, :].reshape(future_np.shape[0], -1)
        all_plan_errs = []
        all_plans = []

        for _ in range(max(best_of_n, 1)):
            plan_recon = model.forward(sparse_features, mask=None)
            plan_recon = plan_recon.detach().cpu().numpy()
            all_plans.append(plan_recon)
            all_plan_errs.append(np.linalg.norm(plan_recon - plan, axis=-1))

        all_plan_errs = np.array(all_plan_errs)
        all_plans = np.array(all_plans)
        indices = np.argmin(all_plan_errs, axis=0)
        best_plan = all_plans[indices, np.arange(sparse_features.shape[0]), :]
        best_plan = torch.DoubleTensor(best_plan).cuda()

        with torch.no_grad():
            predicted_future_rel = model.predict(sparse_features, best_plan).view(-1, args.future_length, 3)
            predicted_future_abs = absolute_future(predicted_future_rel, reference)

        ade, fde = compute_ade_fde(predicted_future_abs, future_abs.double().cuda())
        return predicted_future_abs.detach().cpu(), ade, fde

    def plot_metric_curves(metric_history, title, output_path):
        ensure_parent_dir(output_path)
        epochs = np.arange(1, len(metric_history['train_ade']) + 1)
        plt.figure(figsize=(10, 6))
        plt.plot(epochs, metric_history['train_ade'], label='Train ADE', linewidth=2)
        plt.plot(epochs, metric_history['train_fde'], label='Train FDE', linewidth=2)
        plt.plot(epochs, metric_history['val_ade'], label='Val ADE', linewidth=2)
        plt.plot(epochs, metric_history['val_fde'], label='Val FDE', linewidth=2)
        plt.xlabel('Epoch')
        plt.ylabel('Error')
        plt.title(title)
        plt.grid(True, linestyle='--', alpha=0.4)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()

    def to_numpy_array(tensor_like):
        if tensor_like is None:
            return None
        if isinstance(tensor_like, torch.Tensor):
            return tensor_like.detach().cpu().numpy()
        return np.asarray(tensor_like)

    def compute_axis_limits(*arrays):
        valid_arrays = []
        for array in arrays:
            np_array = to_numpy_array(array)
            if np_array is None:
                continue
            np_array = np_array.reshape(-1, 3)
            np_array = np_array[np.isfinite(np_array).all(axis=1)]
            if np_array.size > 0:
                valid_arrays.append(np_array)

        if not valid_arrays:
            return (-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)

        stacked = np.concatenate(valid_arrays, axis=0)
        mins = stacked.min(axis=0)
        maxs = stacked.max(axis=0)
        span = np.maximum(maxs - mins, 1e-6)
        padding = span * 0.12
        return (
            (mins[0] - padding[0], maxs[0] + padding[0]),
            (mins[1] - padding[1], maxs[1] + padding[1]),
            (mins[2] - padding[2], maxs[2] + padding[2]),
        )

    def style_axis(ax, axis_limits, title):
        ax.set_title(title, fontsize=11, pad=12)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_xlim(axis_limits[0])
        ax.set_ylim(axis_limits[1])
        ax.set_zlim(axis_limits[2])
        ax.view_init(elev=args.elev, azim=args.azim)
        ax.grid(True, linestyle='--', alpha=0.25)

    def format_agent_token(agent_id):
        agent_value = float(agent_id)
        if agent_value.is_integer():
            return str(int(agent_value))
        return str(agent_value).replace('.', '_')

    def resolve_best_of_n():
        return args.best_of_n if args.best_of_n is not None else args.n_values

    def read_long_trajectory(file_path, agent_id):
        if not file_path:
            raise ValueError("Visualization requires --trajectory_file.")
        if agent_id is None:
            raise ValueError("Visualization requires --agent_id.")
        if not os.path.exists(file_path):
            raise FileNotFoundError("Trajectory file not found: {}".format(file_path))

        dataframe = pd.read_csv(
            file_path,
            sep=r'\s+',
            header=None,
            names=['frame', 'id', 'x', 'y', 'z'],
            engine='python',
        )
        agent_mask = np.isclose(dataframe['id'].astype(float).to_numpy(), float(agent_id))
        agent_df = dataframe.loc[agent_mask].sort_values(by='frame').reset_index(drop=True)
        if agent_df.empty:
            raise ValueError("Agent {} not found in {}.".format(agent_id, file_path))

        frames = agent_df['frame'].to_numpy(dtype=np.float32)
        coords = agent_df[['x', 'y', 'z']].to_numpy(dtype=np.float32)
        minimum_points = args.past_length + args.future_length
        if len(coords) < minimum_points:
            raise ValueError(
                "Agent {} has only {} points, but visualization requires at least {}.".format(
                    agent_id,
                    len(coords),
                    minimum_points,
                )
            )
        return frames, coords

    def sequence_to_tensors(coords, frames):
        return torch.from_numpy(coords).float().unsqueeze(0), torch.from_numpy(frames).float().unsqueeze(0)

    def split_valid_segments(valid_mask):
        valid_ids = np.where(valid_mask > 0.5)[0]
        if valid_ids.size == 0:
            return []
        segments = []
        start = valid_ids[0]
        previous = valid_ids[0]
        for idx in valid_ids[1:]:
            if idx != previous + 1:
                segments.append((start, previous + 1))
                start = idx
            previous = idx
        segments.append((start, previous + 1))
        return segments

    def add_start_end_markers(ax, trajectory):
        ax.scatter(trajectory[0, 0], trajectory[0, 1], trajectory[0, 2], color='green', s=140, marker='o', edgecolors='k', zorder=10, label='Start')
        ax.scatter(trajectory[-1, 0], trajectory[-1, 1], trajectory[-1, 2], color='red', s=140, marker='o', edgecolors='k', zorder=10, label='End')

    def render_static_long_panel(ax, title, original_traj, valid_mask, panel_traj=None, unavailable=False):
        style_axis(ax, axis_limits, title)

        if unavailable:
            ax.plot(original_traj[:, 0], original_traj[:, 1], original_traj[:, 2], linestyle='--', color='#b8b8b8', linewidth=1.6, alpha=0.7)
            ax.text2D(0.22, 0.5, 'Result unavailable', transform=ax.transAxes, fontsize=12)
            add_start_end_markers(ax, original_traj)
            return

        if title == 'Original Long Trajectory':
            ax.plot(original_traj[:, 0], original_traj[:, 1], original_traj[:, 2], color='#111827', linewidth=2.0, alpha=0.85, label='Original Path')
            ax.scatter(original_traj[:, 0], original_traj[:, 1], original_traj[:, 2], color='#111827', s=12, alpha=0.55, label='Original Points')
            add_start_end_markers(ax, original_traj)
            return

        ax.plot(original_traj[:, 0], original_traj[:, 1], original_traj[:, 2], linestyle='--', color='#b8b8b8', linewidth=1.4, alpha=0.65, label='Original Reference')

        if title == 'Sparse Long Trajectory':
            for start, end in split_valid_segments(valid_mask):
                ax.plot(original_traj[start:end, 0], original_traj[start:end, 1], original_traj[start:end, 2], color='#d97706', linewidth=2.3, alpha=0.9)
                ax.scatter(original_traj[start:end, 0], original_traj[start:end, 1], original_traj[start:end, 2], color='#d97706', s=14, alpha=0.8)
            missing_points = original_traj[valid_mask < 0.5]
            if missing_points.size > 0:
                ax.scatter(missing_points[:, 0], missing_points[:, 1], missing_points[:, 2], color='#9ca3af', marker='x', s=26, alpha=0.95, label='Dropped Points')
            add_start_end_markers(ax, original_traj)
            return

        line_color = '#2563eb' if title == 'Linear Reconstructed Long Trajectory' else '#059669'
        ax.plot(panel_traj[:, 0], panel_traj[:, 1], panel_traj[:, 2], color=line_color, linewidth=2.2, alpha=0.95, label='Reconstructed Path')
        ax.scatter(original_traj[valid_mask > 0.5, 0], original_traj[valid_mask > 0.5, 1], original_traj[valid_mask > 0.5, 2], color='#111827', s=12, alpha=0.65, label='Observed Points')
        if np.any(valid_mask < 0.5):
            ax.scatter(original_traj[valid_mask < 0.5, 0], original_traj[valid_mask < 0.5, 1], original_traj[valid_mask < 0.5, 2], color='#9ca3af', marker='x', s=22, alpha=0.85, label='Dropped Points')
        add_start_end_markers(ax, original_traj)

    def save_long_trajectory_overview(output_path, original_traj, valid_mask, linear_traj, adapter_traj, meta_title):
        fig = plt.figure(figsize=(15, 12))
        axes = [
            fig.add_subplot(2, 2, 1, projection='3d'),
            fig.add_subplot(2, 2, 2, projection='3d'),
            fig.add_subplot(2, 2, 3, projection='3d'),
            fig.add_subplot(2, 2, 4, projection='3d'),
        ]
        render_static_long_panel(axes[0], 'Original Long Trajectory', original_traj, np.ones_like(valid_mask))
        render_static_long_panel(axes[1], 'Sparse Long Trajectory', original_traj, valid_mask)
        render_static_long_panel(axes[2], 'Linear Reconstructed Long Trajectory', original_traj, valid_mask, linear_traj)
        if adapter_traj is None:
            render_static_long_panel(axes[3], 'Adapter Reconstructed Long Trajectory', original_traj, valid_mask, unavailable=True)
        else:
            render_static_long_panel(axes[3], 'Adapter Reconstructed Long Trajectory', original_traj, valid_mask, adapter_traj)
        handles, labels = axes[2].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.98))
        fig.suptitle(meta_title, fontsize=14, y=0.995)
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        ensure_parent_dir(output_path)
        fig.savefig(output_path, dpi=180)
        plt.close(fig)

    def load_sparse_adapter():
        if not args.adapter_model_path or not os.path.exists(args.adapter_model_path):
            logger.info("Adapter checkpoint not found at {}. Adapter visualization will be marked unavailable.".format(args.adapter_model_path))
            return None
        adapter = SparseTrajectoryAdapter(
            hidden_dim=args.adapter_hidden_dim,
            num_layers=args.adapter_num_layers,
            dropout=args.adapter_dropout,
            min_valid_points=args.min_valid_points,
        ).double().cuda()
        load_checkpoint(adapter, args.adapter_model_path, state_key='adapter_state_dict')
        adapter.eval()
        return adapter

    def load_sparse_direct_model():
        if not args.sparse_direct_model_path or not os.path.exists(args.sparse_direct_model_path):
            logger.info("Sparse-direct checkpoint not found at {}. Sparse-direct visualization will be marked unavailable.".format(args.sparse_direct_model_path))
            return None
        model = build_sparse_direct_model()
        load_checkpoint(model, args.sparse_direct_model_path)
        model.eval()
        return model

    def predict_long_trajectory_windows(backbone, observed_sequence, ground_truth_sequence, playback_indices, branch_name):
        predictions = []
        ade_sum = 0.0
        fde_sum = 0.0
        best_of_n = resolve_best_of_n()

        for frame_idx in playback_indices:
            obs_start = frame_idx - args.past_length + 1
            obs_end = frame_idx + 1
            future_start = frame_idx + 1
            future_end = future_start + args.future_length
            observed_abs = observed_sequence[obs_start:obs_end].unsqueeze(0)
            future_abs = ground_truth_sequence[future_start:future_end].unsqueeze(0)

            set_seed(args.viz_seed + frame_idx * 17)
            predicted_future_abs, ade, fde = predict_best_future_abs(backbone, observed_abs, future_abs, best_of_n=best_of_n)
            predictions.append(predicted_future_abs[0].detach().cpu().numpy())
            ade_sum += ade
            fde_sum += fde

        count = max(len(playback_indices), 1)
        return {
            'name': branch_name,
            'predictions': predictions,
            'ade': ade_sum / count,
            'fde': fde_sum / count,
        }

    def predict_long_trajectory_windows_sparse_direct(model, observed_sequence, frame_sequence, ground_truth_sequence, valid_mask_sequence, playback_indices, branch_name):
        predictions = []
        ade_sum = 0.0
        fde_sum = 0.0
        best_of_n = resolve_best_of_n()

        for frame_idx in playback_indices:
            obs_start = frame_idx - args.past_length + 1
            obs_end = frame_idx + 1
            future_start = frame_idx + 1
            future_end = future_start + args.future_length
            observed_abs = observed_sequence[obs_start:obs_end].unsqueeze(0)
            future_abs = ground_truth_sequence[future_start:future_end].unsqueeze(0)
            frame_index = frame_sequence[obs_start:obs_end].unsqueeze(0)
            valid_mask = valid_mask_sequence[obs_start:obs_end].unsqueeze(0)

            set_seed(args.viz_seed + frame_idx * 17)
            predicted_future_abs, ade, fde = predict_best_future_abs_sparse_direct(
                model,
                observed_abs,
                future_abs,
                frame_index,
                valid_mask,
                best_of_n=best_of_n,
            )
            predictions.append(predicted_future_abs[0].detach().cpu().numpy())
            ade_sum += ade
            fde_sum += fde

        count = max(len(playback_indices), 1)
        return {
            'name': branch_name,
            'predictions': predictions,
            'ade': ade_sum / count,
            'fde': fde_sum / count,
        }

    def configure_dynamic_axis(ax, center_point, title):
        ax.set_title(title, fontsize=11, pad=10)
        ax.set_xlabel('X Axis')
        ax.set_ylabel('Y Axis')
        ax.set_zlabel('Z Axis')
        ax.set_xlim([center_point[0] - args.focus_range, center_point[0] + args.focus_range])
        ax.set_ylim([center_point[1] - args.focus_range, center_point[1] + args.focus_range])
        ax.set_zlim([center_point[2] - args.focus_range, center_point[2] + args.focus_range])
        ax.view_init(elev=args.elev, azim=args.azim)
        ax.grid(True, linestyle='--', alpha=0.3)

    def render_dynamic_panel(ax, panel_title, display_traj, original_traj, valid_mask, frame_idx, gt_future, pred_future, unavailable=False):
        current_actual = original_traj[frame_idx]
        configure_dynamic_axis(ax, current_actual, panel_title)

        if unavailable:
            ax.text2D(0.18, 0.5, 'Result unavailable', transform=ax.transAxes, fontsize=12)
            ax.plot(original_traj[:frame_idx + 1, 0], original_traj[:frame_idx + 1, 1], original_traj[:frame_idx + 1, 2], color='#b8b8b8', linestyle='--', linewidth=1.6, alpha=0.7)
            return

        history_until_now = display_traj[:frame_idx + 1]
        sparse_titles = {'Sparse', 'Legacy Sparse Direct', 'Sparse-Direct Causal'}
        history_color = '#d97706' if panel_title in sparse_titles else 'royalblue'
        ax.plot(history_until_now[:, 0], history_until_now[:, 1], history_until_now[:, 2], color=history_color, linewidth=2.2 if panel_title == 'Sparse' else 2.0, alpha=0.72, label='History (Line)')

        valid_history_mask = valid_mask[:frame_idx + 1] > 0.5
        history_points = original_traj[:frame_idx + 1][valid_history_mask]
        if history_points.size > 0:
            ax.scatter(history_points[:, 0], history_points[:, 1], history_points[:, 2], color=history_color, s=18, alpha=0.9, label='History (Points)')
        if panel_title in sparse_titles:
            dropped_points = original_traj[:frame_idx + 1][~valid_history_mask]
            if dropped_points.size > 0:
                ax.scatter(dropped_points[:, 0], dropped_points[:, 1], dropped_points[:, 2], color='#9ca3af', marker='x', s=28, alpha=0.95, label='Dropped Points')

        current_color = 'blue' if valid_mask[frame_idx] > 0.5 or panel_title not in sparse_titles else '#6b7280'
        current_point = current_actual if panel_title in sparse_titles else history_until_now[-1]
        ax.scatter(current_point[0], current_point[1], current_point[2], color=current_color, s=95, edgecolors='white', zorder=5, label='Current Pos')

        n_steps = min(args.headlight_steps, len(gt_future))
        gt_headlight = np.concatenate((current_point.reshape(1, 3), gt_future[:n_steps]), axis=0)
        pred_headlight = np.concatenate((current_point.reshape(1, 3), pred_future[:n_steps]), axis=0)
        ax.plot(gt_headlight[:, 0], gt_headlight[:, 1], gt_headlight[:, 2], color='green', linestyle='--', linewidth=2.0, alpha=0.6, label='GT Future')
        ax.scatter(gt_future[:n_steps, 0], gt_future[:n_steps, 1], gt_future[:n_steps, 2], color='green', marker='x', alpha=0.8)
        ax.plot(pred_headlight[:, 0], pred_headlight[:, 1], pred_headlight[:, 2], color='red', linestyle='-', linewidth=2.4, label='Predicted Headlight')
        ax.scatter(pred_future[:n_steps, 0], pred_future[:n_steps, 1], pred_future[:n_steps, 2], color='red', marker='^', s=36)
        ax.legend(loc='upper left', fontsize=8, frameon=True)

    def save_dynamic_compare_gif(output_path, panel_sequences, panel_predictions, ground_truth_futures, playback_indices, meta_title):
        fig = plt.figure(figsize=(15, 11))
        axes = [
            fig.add_subplot(2, 2, 1, projection='3d'),
            fig.add_subplot(2, 2, 2, projection='3d'),
            fig.add_subplot(2, 2, 3, projection='3d'),
            fig.add_subplot(2, 2, 4, projection='3d'),
        ]
        frames = []
        panel_layout = [('Original', 'original'), ('Sparse', 'sparse'), ('Linear', 'linear'), ('Adapter', 'adapter')]

        for local_idx, frame_idx in enumerate(playback_indices):
            for ax in axes:
                ax.cla()
            fig.suptitle('{} | Frame {}/{} | Track Index {}'.format(meta_title, local_idx + 1, len(playback_indices), frame_idx), fontsize=14, y=0.98)
            gt_future = ground_truth_futures[local_idx]
            for ax, (title, key) in zip(axes, panel_layout):
                panel_data = panel_sequences[key]
                unavailable = panel_data.get('display') is None or panel_predictions.get(key) is None
                render_dynamic_panel(
                    ax,
                    title,
                    panel_data.get('display'),
                    panel_sequences['original']['display'],
                    panel_data.get('valid_mask'),
                    frame_idx,
                    gt_future,
                    gt_future if unavailable else panel_predictions[key][local_idx],
                    unavailable=unavailable,
                )

            buffer = io.BytesIO()
            plt.tight_layout(rect=[0, 0, 1, 0.96])
            plt.savefig(buffer, format='png', dpi=140)
            buffer.seek(0)
            frames.append(Image.open(buffer).copy())
            buffer.close()

        ensure_parent_dir(output_path)
        frames[0].save(output_path, format='GIF', append_images=frames[1:], save_all=True, duration=max(1000 // max(args.gif_fps, 1), 1), loop=0)
        plt.close(fig)

    def save_sparse_direct_overview(output_path, original_traj, valid_mask, sparse_display, legacy_display, sparse_direct_display, meta_title):
        fig = plt.figure(figsize=(15, 12))
        axes = [
            fig.add_subplot(2, 2, 1, projection='3d'),
            fig.add_subplot(2, 2, 2, projection='3d'),
            fig.add_subplot(2, 2, 3, projection='3d'),
            fig.add_subplot(2, 2, 4, projection='3d'),
        ]
        render_static_long_panel(axes[0], 'Original Long Trajectory', original_traj, np.ones_like(valid_mask))
        render_static_long_panel(axes[1], 'Sparse Long Trajectory', original_traj, valid_mask)
        render_static_long_panel(axes[2], 'Legacy Sparse Direct', original_traj, valid_mask, legacy_display)
        if sparse_direct_display is None:
            render_static_long_panel(axes[3], 'Sparse-Direct Causal', original_traj, valid_mask, unavailable=True)
        else:
            render_static_long_panel(axes[3], 'Sparse-Direct Causal', original_traj, valid_mask, sparse_direct_display)
        handles, labels = axes[2].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.98))
        fig.suptitle(meta_title, fontsize=14, y=0.995)
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        ensure_parent_dir(output_path)
        fig.savefig(output_path, dpi=180)
        plt.close(fig)

    def save_sparse_direct_dynamic_gif(output_path, panel_sequences, panel_predictions, ground_truth_futures, playback_indices, meta_title):
        fig = plt.figure(figsize=(12, 6))
        axes = [
            fig.add_subplot(1, 2, 1, projection='3d'),
            fig.add_subplot(1, 2, 2, projection='3d'),
        ]
        frames = []
        panel_layout = [('Legacy Sparse Direct', 'legacy_sparse_direct'), ('Sparse-Direct Causal', 'sparse_direct')]

        for local_idx, frame_idx in enumerate(playback_indices):
            for ax in axes:
                ax.cla()
            fig.suptitle('{} | Frame {}/{} | Track Index {}'.format(meta_title, local_idx + 1, len(playback_indices), frame_idx), fontsize=14, y=0.98)
            gt_future = ground_truth_futures[local_idx]
            for ax, (title, key) in zip(axes, panel_layout):
                panel_data = panel_sequences[key]
                unavailable = panel_predictions.get(key) is None
                render_dynamic_panel(
                    ax,
                    title,
                    panel_data.get('display'),
                    panel_sequences['original']['display'],
                    panel_data.get('valid_mask'),
                    frame_idx,
                    gt_future,
                    gt_future if unavailable else panel_predictions[key][local_idx],
                    unavailable=unavailable,
                )

            buffer = io.BytesIO()
            plt.tight_layout(rect=[0, 0, 1, 0.96])
            plt.savefig(buffer, format='png', dpi=140)
            buffer.seek(0)
            frames.append(Image.open(buffer).copy())
            buffer.close()

        ensure_parent_dir(output_path)
        frames[0].save(output_path, format='GIF', append_images=frames[1:], save_all=True, duration=max(1000 // max(args.gif_fps, 1), 1), loop=0)
        plt.close(fig)

    def visualize_sparse_pipeline(args):
        nonlocal axis_limits

        frames_np, original_traj_np = read_long_trajectory(args.trajectory_file, args.agent_id)
        set_seed(args.viz_seed)
        original_tensor, frame_tensor = sequence_to_tensors(original_traj_np, frames_np)
        sparse_tensor, valid_mask_tensor = sparse_generator.corrupt(original_tensor.clone(), frame_tensor)
        linear_tensor = linear_interpolate_sparse_sequence(sparse_tensor, valid_mask_tensor, frame_tensor)

        backbone = build_backbone()
        load_checkpoint(backbone, args.model_path)
        backbone.eval()

        if args.sparse_direct_mode:
            sparse_direct_model = load_sparse_direct_model()
            original_traj = original_tensor[0].float()
            sparse_traj = sparse_tensor[0].float()
            valid_mask = valid_mask_tensor[0].detach().cpu().numpy()

            original_display = original_traj.detach().cpu().numpy()
            sparse_display = original_display.copy()
            sparse_display[valid_mask < 0.5] = np.nan

            axis_limits = compute_axis_limits(original_display)
            playback_indices = list(range(args.past_length - 1, len(original_display) - args.future_length))
            playback_indices = playback_indices[:max(args.max_frames_to_record, 1)]
            if not playback_indices:
                raise ValueError("No valid playback frames were found for the selected trajectory.")

            ground_truth_futures = [original_display[idx + 1: idx + 1 + args.future_length] for idx in playback_indices]
            panel_sequences = {
                'original': {'display': original_display, 'valid_mask': np.ones(len(original_display), dtype=np.float32)},
                'legacy_sparse_direct': {'display': sparse_display, 'valid_mask': valid_mask},
                'sparse_direct': {'display': sparse_display, 'valid_mask': valid_mask},
            }

            metrics = {}
            predictions = {}
            legacy_branch = predict_long_trajectory_windows(backbone, sparse_traj, original_traj, playback_indices, 'legacy_sparse_direct')
            metrics['legacy_sparse_direct'] = {'ade': float(legacy_branch['ade']), 'fde': float(legacy_branch['fde'])}
            predictions['legacy_sparse_direct'] = legacy_branch['predictions']

            if sparse_direct_model is None:
                metrics['sparse_direct'] = None
                predictions['sparse_direct'] = None
            else:
                frame_sequence = frame_tensor[0].float()
                valid_mask_sequence = valid_mask_tensor[0].float()
                sparse_direct_branch = predict_long_trajectory_windows_sparse_direct(
                    sparse_direct_model,
                    original_traj,
                    frame_sequence,
                    original_traj,
                    valid_mask_sequence,
                    playback_indices,
                    'sparse_direct',
                )
                metrics['sparse_direct'] = {'ade': float(sparse_direct_branch['ade']), 'fde': float(sparse_direct_branch['fde'])}
                predictions['sparse_direct'] = sparse_direct_branch['predictions']

            agent_token = format_agent_token(args.agent_id)
            output_root = args.viz_output_dir
            if not output_root:
                output_root = os.path.join(output_dir, 'long_trajectory_visualizations', '{}_agent_{}'.format(os.path.splitext(os.path.basename(args.trajectory_file))[0], agent_token))
            os.makedirs(output_root, exist_ok=True)

            gif_path = os.path.join(output_root, 'agent_{}_sparse_direct_compare.gif'.format(agent_token))
            summary_path = os.path.join(output_root, 'agent_{}_sparse_direct_summary.json'.format(agent_token))

            meta_title = '{} | Agent {} | Points {}'.format(os.path.basename(args.trajectory_file), agent_token, len(original_display))
            save_sparse_direct_dynamic_gif(gif_path, panel_sequences, predictions, ground_truth_futures, playback_indices, meta_title)

            summary = {
                'trajectory_file': os.path.abspath(args.trajectory_file),
                'agent_id': float(args.agent_id),
                'total_points': int(len(original_display)),
                'playback_frames': int(len(playback_indices)),
                'playback_start_index': int(playback_indices[0]),
                'playback_end_index': int(playback_indices[-1]),
                'missing_indices': np.where(valid_mask < 0.5)[0].tolist(),
                'metrics': metrics,
                'gif_path': gif_path,
            }
            with open(summary_path, 'w', encoding='utf-8') as file_obj:
                json.dump(summary, file_obj, indent=2, ensure_ascii=False)

            logger.info("Sparse-direct compare GIF saved to {}".format(gif_path))
            logger.info("Sparse-direct visualization summary saved to {}".format(summary_path))
            return

        adapter = load_sparse_adapter()
        adapter_tensor = None
        if adapter is not None:
            with torch.no_grad():
                adapter_tensor = adapter(sparse_tensor.double().cuda(), valid_mask_tensor.double().cuda(), frame_tensor.double().cuda()).detach().cpu().float()

        original_tensor = original_tensor.float()
        sparse_tensor = sparse_tensor.float()
        linear_tensor = linear_tensor.float()

        original_traj = original_tensor[0]
        sparse_traj = sparse_tensor[0]
        linear_traj = linear_tensor[0]
        valid_mask = valid_mask_tensor[0].detach().cpu().numpy()
        adapter_traj = None if adapter_tensor is None else adapter_tensor[0]

        original_display = original_traj.detach().cpu().numpy()
        sparse_display = original_display.copy()
        sparse_display[valid_mask < 0.5] = np.nan
        linear_display = linear_traj.detach().cpu().numpy()
        adapter_display = None if adapter_traj is None else adapter_traj.detach().cpu().numpy()

        axis_limits = compute_axis_limits(original_display, linear_display, adapter_display)
        playback_indices = list(range(args.past_length - 1, len(original_display) - args.future_length))
        playback_indices = playback_indices[:max(args.max_frames_to_record, 1)]
        if not playback_indices:
            raise ValueError("No valid playback frames were found for the selected trajectory.")

        ground_truth_futures = [original_display[idx + 1: idx + 1 + args.future_length] for idx in playback_indices]
        panel_sequences = {
            'original': {'model': original_traj, 'display': original_display, 'valid_mask': np.ones(len(original_display), dtype=np.float32)},
            'sparse': {'model': sparse_traj, 'display': sparse_display, 'valid_mask': valid_mask},
            'linear': {'model': linear_traj, 'display': linear_display, 'valid_mask': np.ones(len(original_display), dtype=np.float32)},
            'adapter': {'model': adapter_traj, 'display': adapter_display, 'valid_mask': np.ones(len(original_display), dtype=np.float32) if adapter_traj is not None else None},
        }

        metrics = {}
        predictions = {}
        for key in ['original', 'sparse', 'linear', 'adapter']:
            panel_model_sequence = panel_sequences[key]['model']
            if panel_model_sequence is None:
                metrics[key] = None
                predictions[key] = None
                continue
            branch_result = predict_long_trajectory_windows(backbone, panel_model_sequence, original_traj, playback_indices, key)
            metrics[key] = {'ade': float(branch_result['ade']), 'fde': float(branch_result['fde'])}
            predictions[key] = branch_result['predictions']

        agent_token = format_agent_token(args.agent_id)
        output_root = args.viz_output_dir
        if not output_root:
            output_root = os.path.join(output_dir, 'long_trajectory_visualizations', '{}_agent_{}'.format(os.path.splitext(os.path.basename(args.trajectory_file))[0], agent_token))
        os.makedirs(output_root, exist_ok=True)

        overview_path = os.path.join(output_root, 'agent_{}_long_trajectory_overview.png'.format(agent_token))
        gif_path = os.path.join(output_root, 'agent_{}_dynamic_compare.gif'.format(agent_token))
        summary_path = os.path.join(output_root, 'agent_{}_summary.json'.format(agent_token))

        meta_title = '{} | Agent {} | Points {}'.format(os.path.basename(args.trajectory_file), agent_token, len(original_display))
        save_long_trajectory_overview(overview_path, original_display, valid_mask, linear_display, adapter_display, meta_title)
        save_dynamic_compare_gif(gif_path, panel_sequences, predictions, ground_truth_futures, playback_indices, meta_title)

        summary = {
            'trajectory_file': os.path.abspath(args.trajectory_file),
            'agent_id': float(args.agent_id),
            'total_points': int(len(original_display)),
            'playback_frames': int(len(playback_indices)),
            'playback_start_index': int(playback_indices[0]),
            'playback_end_index': int(playback_indices[-1]),
            'missing_indices': np.where(valid_mask < 0.5)[0].tolist(),
            'metrics': metrics,
            'overview_path': overview_path,
            'gif_path': gif_path,
        }
        with open(summary_path, 'w', encoding='utf-8') as file_obj:
            json.dump(summary, file_obj, indent=2, ensure_ascii=False)

        logger.info("Long trajectory overview saved to {}".format(overview_path))
        logger.info("Dynamic compare GIF saved to {}".format(gif_path))
        logger.info("Visualization summary saved to {}".format(summary_path))

    def train(model, optimizer, epoch, sub_goal_indexes):
        model.train()
        train_loss, total_dest_loss, total_future_loss, total_offset_loss = 0, 0, 0, 0
        train_ade_sum, train_fde_sum, train_batch_count = 0.0, 0.0, 0
        criterion = nn.MSELoss()

        for i, trajx in enumerate(tr_dl):
            x, y, _ = prepare_batch(trajx, apply_augmentation=True)

            init_point = x[:, -1:, :3]
            x = x - init_point
            y = y - init_point

            x *= args.data_scale
            y *= args.data_scale
            x = x.double().cuda()
            y = y.double().cuda()

            x = x.view(-1, x.shape[1]*x.shape[2])
            dest = y[:, sub_goal_indexes, :].detach().clone().view(y.size(0), -1)
            future = y.view(y.size(0),-1)

            torch.autograd.set_detect_anomaly(True)

            dest_recon_x, dest_recon_y, dest_recon_z, mu, var, interpolated_future_x, interpolated_future_y, interpolated_future_z, \
            cd, en_pos, en_neg, pcd, offset_x, offset_y, offset_z = model.forward(x, dest=dest, mask=None, iteration=i)
            
            optimizer.zero_grad()

            # strategy 3 + offset x, y, z
            dest_x_loss, dest_y_loss, dest_z_loss, future_x_loss, future_y_loss, future_z_loss, kld, subgoal_x_reg, subgoal_y_reg, subgoal_z_reg, offset_x_loss, offset_y_loss, offset_z_loss \
                = calculate_loss_3dtraj_3d_offset(dest, dest_recon_x, dest_recon_y, dest_recon_z, mu, var, criterion, future, interpolated_future_x, interpolated_future_y, interpolated_future_z, \
                sub_goal_indexes, offset_x, offset_y, offset_z)
            
            loss = args.dest_loss_coeff * (dest_x_loss + dest_y_loss + dest_z_loss) + args.future_loss_coeff * (future_x_loss + future_y_loss + future_z_loss) \
                + args.kld_coeff * kld + cd + (subgoal_x_reg + subgoal_y_reg + subgoal_z_reg) + (offset_x_loss + offset_y_loss + offset_z_loss)

            loss.backward()

            train_loss += loss.item()
            total_dest_loss += (dest_x_loss.item()+dest_y_loss.item()+dest_z_loss.item())
            total_future_loss += (future_x_loss.item()+future_y_loss.item()+future_z_loss.item())
            total_offset_loss += (offset_x_loss.item()+offset_y_loss.item()+offset_z_loss.item())
            optimizer.step()

            if (i+1) % args.print_log == 0:
                logger.info('{:5d}/{:5d} '.format(i, epoch) +
                            'dest_loss={:8.6f} '.format(dest_x_loss.item()+dest_y_loss.item()+dest_z_loss.item()) +
                            'future_loss={:8.6f} '.format(future_x_loss.item()+future_y_loss.item()+future_z_loss.item()) +
                            'offset_loss={:8.6f} '.format(offset_x_loss.item()+offset_y_loss.item()+offset_z_loss.item()) + 
                            'kld={:8.6f} '.format(kld.item()) +
                            'cd={:8.6f} '.format(cd.item()) +
                            'en_pos={:8.6f} '.format(en_pos.item()) +
                            'en_neg={:8.6f} '.format(en_neg.item()) +
                            'pcd={} '.format(pcd) +
                            'subgoal_reg={} '.format((subgoal_x_reg+subgoal_y_reg+subgoal_z_reg).detach().cpu().numpy()) 
                )

            with torch.no_grad():
                generated_dest_xyz = torch.cat(
                    (
                        dest_recon_x.unsqueeze(2),
                        dest_recon_y.unsqueeze(2),
                        dest_recon_z.unsqueeze(2),
                    ),
                    dim=-1,
                ).view(y.size(0), -1)
                predicted_future = model.predict(x, generated_dest_xyz).view(-1, args.future_length, 3)
                batch_ade, batch_fde = compute_ade_fde(predicted_future / args.data_scale, y / args.data_scale)
            train_ade_sum += batch_ade
            train_fde_sum += batch_fde
            train_batch_count += 1

        train_ade = train_ade_sum / max(train_batch_count, 1)
        train_fde = train_fde_sum / max(train_batch_count, 1)
        return train_loss, total_dest_loss, total_future_loss, train_ade, train_fde

    def test(model, dataloader, dataset, sub_goal_indexes, best_of_n=20):
        model.eval()
        total_dest_err = 0.
        total_overall_err = 0.

        for trajx in dataloader:
            x, y, _ = prepare_batch(trajx, apply_augmentation=False)
            overall_err, best_dest_err = run_backbone_batch(model, x, y, best_of_n=best_of_n)
            total_overall_err += overall_err
            total_dest_err += best_dest_err

        total_overall_err /= len(dataset)
        total_dest_err /= len(dataset)

        return total_overall_err, total_dest_err

    def train_sparse_adapter(backbone, adapter, optimizer, epoch):
        backbone.eval()
        adapter.train()
        total_loss = 0.0
        total_recon = 0.0
        total_smooth = 0.0
        total_consistency = 0.0
        total_feature = 0.0
        total_recon_axis_sq = [0.0, 0.0, 0.0]
        total_recon_axis_count = 0.0
        train_ade_sum = 0.0
        train_fde_sum = 0.0
        train_batch_count = 0

        for i, trajx in enumerate(tr_dl):
            dense_obs_abs, future_abs, frame_index = prepare_batch(trajx, apply_augmentation=True)
            sparse_obs_abs, valid_mask = sparse_generator.corrupt(dense_obs_abs, frame_index)

            dense_obs_abs = dense_obs_abs.double().cuda()
            future_abs = future_abs.double().cuda()
            sparse_obs_abs = sparse_obs_abs.double().cuda()
            valid_mask = valid_mask.double().cuda()
            frame_index = frame_index.double().cuda()

            recon_obs_abs = adapter(sparse_obs_abs, valid_mask, frame_index)

            dense_obs_rel, future_dense_rel, dense_reference = convert_to_relative(dense_obs_abs, future_abs)
            recon_obs_rel, future_recon_rel, recon_reference = convert_to_relative(recon_obs_abs, future_abs)

            dense_obs_flat = dense_obs_rel.view(dense_obs_rel.size(0), -1)
            recon_obs_flat = recon_obs_rel.view(recon_obs_rel.size(0), -1)
            dense_dest = extract_subgoals(future_dense_rel)
            recon_dest = extract_subgoals(future_recon_rel)

            with torch.no_grad():
                teacher_future_rel = predict_future_from_dest(backbone, dense_obs_flat, dense_dest)
                teacher_feature = backbone.encoder_past(dense_obs_flat)

            student_future_rel = predict_future_from_dest(backbone, recon_obs_flat, recon_dest)
            student_feature = backbone.encoder_past(recon_obs_flat)

            teacher_future_abs = absolute_future(teacher_future_rel, dense_reference)
            student_future_abs = absolute_future(student_future_rel, recon_reference)

            missing_mask = (1.0 - valid_mask).unsqueeze(-1)
            axis_weights = torch.tensor(
                args.adapter_recon_axis_weights,
                dtype=dense_obs_abs.dtype,
                device=dense_obs_abs.device,
            ).view(1, 1, 3)
            weighted_mask = missing_mask * axis_weights
            recon_error_sq = (recon_obs_abs - dense_obs_abs) ** 2
            recon_loss = (recon_error_sq * weighted_mask).sum() / weighted_mask.sum().clamp_min(1.0)
            recon_axis_sq = (recon_error_sq * missing_mask).sum(dim=(0, 1))
            recon_axis_count = missing_mask.sum().clamp_min(1.0)
            recon_axis_rmse = torch.sqrt(recon_axis_sq / recon_axis_count)

            velocity = recon_obs_abs[:, 1:] - recon_obs_abs[:, :-1]
            acceleration = velocity[:, 1:] - velocity[:, :-1]
            smooth_loss = acceleration.pow(2).mean()
            consistency_loss = F.mse_loss(student_future_abs, teacher_future_abs.detach())
            feature_loss = F.mse_loss(student_feature, teacher_feature.detach())
            loss = args.adapter_recon_coeff * recon_loss + args.adapter_smooth_coeff * smooth_loss + args.adapter_consistency_coeff * consistency_loss + args.adapter_feature_coeff * feature_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_recon += recon_loss.item()
            total_smooth += smooth_loss.item()
            total_consistency += consistency_loss.item()
            total_feature += feature_loss.item()
            recon_axis_sq_cpu = recon_axis_sq.detach().cpu()
            for axis_idx in range(3):
                total_recon_axis_sq[axis_idx] += recon_axis_sq_cpu[axis_idx].item()
            total_recon_axis_count += missing_mask.sum().detach().cpu().item()
            batch_ade, batch_fde = compute_ade_fde(student_future_abs, future_abs)
            train_ade_sum += batch_ade
            train_fde_sum += batch_fde
            train_batch_count += 1

            if (i + 1) % args.print_log == 0:
                logger.info(
                    '{:5d}/{:5d} '.format(i, epoch) +
                    'adapter_loss={:8.6f} '.format(loss.item()) +
                    'recon={:8.6f} '.format(recon_loss.item()) +
                    'recon_x={:8.6f} '.format(recon_axis_rmse[0].item()) +
                    'recon_y={:8.6f} '.format(recon_axis_rmse[1].item()) +
                    'recon_z={:8.6f} '.format(recon_axis_rmse[2].item()) +
                    'smooth={:8.6f} '.format(smooth_loss.item()) +
                    'consistency={:8.6f} '.format(consistency_loss.item()) +
                    'feature={:8.6f} '.format(feature_loss.item())
                )

        recon_axis_count = max(total_recon_axis_count, 1.0)
        train_recon_axis_rmse = [math.sqrt(axis_sq / recon_axis_count) for axis_sq in total_recon_axis_sq]
        return {
            'total': total_loss,
            'recon': total_recon,
            'recon_x': train_recon_axis_rmse[0],
            'recon_y': train_recon_axis_rmse[1],
            'recon_z': train_recon_axis_rmse[2],
            'smooth': total_smooth,
            'consistency': total_consistency,
            'feature': total_feature,
            'train_ade': train_ade_sum / max(train_batch_count, 1),
            'train_fde': train_fde_sum / max(train_batch_count, 1),
        }

    def train_sparse_direct(model, optimizer, epoch):
        model.train()
        train_loss, total_dest_loss, total_future_loss, total_offset_loss = 0, 0, 0, 0
        train_ade_sum, train_fde_sum, train_batch_count = 0.0, 0.0, 0
        criterion = nn.MSELoss()

        for i, trajx in enumerate(tr_dl):
            observed_abs, future_abs, frame_index = prepare_batch(trajx, apply_augmentation=True)
            _, valid_mask = sparse_generator.corrupt(observed_abs, frame_index)
            sparse_past, future_rel, reference = prepare_sparse_direct_inputs(observed_abs, future_abs, frame_index, valid_mask)

            sparse_past = sparse_past.double().cuda()
            future_rel = future_rel.double().cuda()
            future_abs = future_abs.double().cuda()
            reference = reference.double().cuda()

            dest = extract_subgoals(future_rel)
            future = future_rel.view(future_rel.size(0), -1)

            torch.autograd.set_detect_anomaly(True)

            dest_recon_x, dest_recon_y, dest_recon_z, mu, var, interpolated_future_x, interpolated_future_y, interpolated_future_z, \
            cd, en_pos, en_neg, pcd, offset_x, offset_y, offset_z = model.forward(sparse_past, dest=dest, mask=None, iteration=i)

            optimizer.zero_grad()
            dest_x_loss, dest_y_loss, dest_z_loss, future_x_loss, future_y_loss, future_z_loss, kld, subgoal_x_reg, subgoal_y_reg, subgoal_z_reg, offset_x_loss, offset_y_loss, offset_z_loss \
                = calculate_loss_3dtraj_3d_offset(dest, dest_recon_x, dest_recon_y, dest_recon_z, mu, var, criterion, future, interpolated_future_x, interpolated_future_y, interpolated_future_z, args.sub_goal_indexes, offset_x, offset_y, offset_z)

            loss = args.dest_loss_coeff * (dest_x_loss + dest_y_loss + dest_z_loss) + args.future_loss_coeff * (future_x_loss + future_y_loss + future_z_loss) \
                + args.kld_coeff * kld + cd + (subgoal_x_reg + subgoal_y_reg + subgoal_z_reg) + (offset_x_loss + offset_y_loss + offset_z_loss)

            loss.backward()

            train_loss += loss.item()
            total_dest_loss += (dest_x_loss.item()+dest_y_loss.item()+dest_z_loss.item())
            total_future_loss += (future_x_loss.item()+future_y_loss.item()+future_z_loss.item())
            total_offset_loss += (offset_x_loss.item()+offset_y_loss.item()+offset_z_loss.item())
            optimizer.step()

            if (i+1) % args.print_log == 0:
                logger.info('{:5d}/{:5d} '.format(i, epoch) +
                            'dest_loss={:8.6f} '.format(dest_x_loss.item()+dest_y_loss.item()+dest_z_loss.item()) +
                            'future_loss={:8.6f} '.format(future_x_loss.item()+future_y_loss.item()+future_z_loss.item()) +
                            'offset_loss={:8.6f} '.format(offset_x_loss.item()+offset_y_loss.item()+offset_z_loss.item()) +
                            'kld={:8.6f} '.format(kld.item()) +
                            'cd={:8.6f} '.format(cd.item()) +
                            'en_pos={:8.6f} '.format(en_pos.item()) +
                            'en_neg={:8.6f} '.format(en_neg.item()) +
                            'pcd={} '.format(pcd) +
                            'subgoal_reg={} '.format((subgoal_x_reg+subgoal_y_reg+subgoal_z_reg).detach().cpu().numpy())
                )

            with torch.no_grad():
                generated_dest_xyz = torch.cat(
                    (
                        dest_recon_x.unsqueeze(2),
                        dest_recon_y.unsqueeze(2),
                        dest_recon_z.unsqueeze(2),
                    ),
                    dim=-1,
                ).view(future_rel.size(0), -1)
                predicted_future_rel = model.predict(sparse_past, generated_dest_xyz)
                predicted_future_abs = absolute_future(predicted_future_rel, reference)
                batch_ade, batch_fde = compute_ade_fde(predicted_future_abs, future_abs)
            train_ade_sum += batch_ade
            train_fde_sum += batch_fde
            train_batch_count += 1

        train_ade = train_ade_sum / max(train_batch_count, 1)
        train_fde = train_fde_sum / max(train_batch_count, 1)
        return train_loss, total_dest_loss, total_future_loss, train_ade, train_fde

    def test_sparse(backbone, adapter, dataloader, dataset, best_of_n=20, sparse_seed=None, baselines_override=None):
        backbone.eval()
        if adapter is not None:
            adapter.eval()

        sparse_rng = random.Random(sparse_seed) if sparse_seed is not None else None
        baselines = baselines_override if baselines_override is not None else select_sparse_baselines(adapter is not None)
        metrics = {
            name: {
                'ade': 0.0,
                'fde': 0.0,
                'recon_mse': 0.0,
                'recon_mse_x': 0.0,
                'recon_mse_y': 0.0,
                'recon_mse_z': 0.0,
                'recon_bias_x': 0.0,
                'recon_bias_y': 0.0,
                'recon_bias_z': 0.0,
                '_recon_sq_sum': 0.0,
                '_recon_sq_sum_x': 0.0,
                '_recon_sq_sum_y': 0.0,
                '_recon_sq_sum_z': 0.0,
                '_recon_bias_sum_x': 0.0,
                '_recon_bias_sum_y': 0.0,
                '_recon_bias_sum_z': 0.0,
                '_recon_missing_count': 0.0,
            }
            for name in baselines
        }

        for trajx in dataloader:
            dense_obs_abs, future_abs, frame_index = prepare_batch(trajx, apply_augmentation=False)
            sparse_obs_abs, valid_mask = sparse_generator.corrupt(dense_obs_abs, frame_index, rng=sparse_rng)
            missing_mask = (1.0 - valid_mask).unsqueeze(-1)

            candidate_obs = {}
            if 'direct' in baselines:
                candidate_obs['direct'] = sparse_obs_abs
            if 'linear' in baselines:
                candidate_obs['linear'] = linear_interpolate_sparse_sequence(sparse_obs_abs, valid_mask, frame_index)
            if 'adapter' in baselines:
                sparse_cuda = sparse_obs_abs.double().cuda()
                valid_cuda = valid_mask.double().cuda()
                frame_cuda = frame_index.double().cuda()
                with torch.no_grad():
                    candidate_obs['adapter'] = adapter(sparse_cuda, valid_cuda, frame_cuda).detach().cpu()

            for name, obs_abs in candidate_obs.items():
                overall_err, dest_err = run_backbone_batch(backbone, obs_abs, future_abs, best_of_n=best_of_n)
                metrics[name]['ade'] += overall_err
                metrics[name]['fde'] += dest_err
                recon_error = (obs_abs - dense_obs_abs) * missing_mask
                recon_error_sq = ((obs_abs - dense_obs_abs) ** 2) * missing_mask
                recon_bias_sum = recon_error.sum(dim=(0, 1))
                recon_sq_sum = recon_error_sq.sum(dim=(0, 1))
                missing_count = missing_mask.sum().item()
                metrics[name]['_recon_sq_sum'] += recon_sq_sum.sum().item()
                metrics[name]['_recon_sq_sum_x'] += recon_sq_sum[0].item()
                metrics[name]['_recon_sq_sum_y'] += recon_sq_sum[1].item()
                metrics[name]['_recon_sq_sum_z'] += recon_sq_sum[2].item()
                metrics[name]['_recon_bias_sum_x'] += recon_bias_sum[0].item()
                metrics[name]['_recon_bias_sum_y'] += recon_bias_sum[1].item()
                metrics[name]['_recon_bias_sum_z'] += recon_bias_sum[2].item()
                metrics[name]['_recon_missing_count'] += missing_count

        for name in metrics:
            metrics[name]['ade'] /= len(dataset)
            metrics[name]['fde'] /= len(dataset)
            missing_count = max(metrics[name]['_recon_missing_count'], 1.0)
            metrics[name]['recon_mse'] = metrics[name]['_recon_sq_sum'] / (missing_count * 3.0)
            metrics[name]['recon_mse_x'] = metrics[name]['_recon_sq_sum_x'] / missing_count
            metrics[name]['recon_mse_y'] = metrics[name]['_recon_sq_sum_y'] / missing_count
            metrics[name]['recon_mse_z'] = metrics[name]['_recon_sq_sum_z'] / missing_count
            metrics[name]['recon_bias_x'] = metrics[name]['_recon_bias_sum_x'] / missing_count
            metrics[name]['recon_bias_y'] = metrics[name]['_recon_bias_sum_y'] / missing_count
            metrics[name]['recon_bias_z'] = metrics[name]['_recon_bias_sum_z'] / missing_count
            del metrics[name]['_recon_sq_sum']
            del metrics[name]['_recon_sq_sum_x']
            del metrics[name]['_recon_sq_sum_y']
            del metrics[name]['_recon_sq_sum_z']
            del metrics[name]['_recon_bias_sum_x']
            del metrics[name]['_recon_bias_sum_y']
            del metrics[name]['_recon_bias_sum_z']
            del metrics[name]['_recon_missing_count']

        return metrics

    def test_sparse_direct(model, dataloader, dataset, best_of_n=20, sparse_seed=None):
        model.eval()
        total_dense_err = 0.0
        total_dense_dest_err = 0.0
        total_sparse_err = 0.0
        total_sparse_dest_err = 0.0
        sparse_rng = random.Random(sparse_seed) if sparse_seed is not None else None

        for trajx in dataloader:
            observed_abs, future_abs, frame_index = prepare_batch(trajx, apply_augmentation=False)
            dense_valid_mask = torch.ones(observed_abs.shape[:2], dtype=observed_abs.dtype, device=observed_abs.device)
            sparse_valid_mask = sparse_generator.corrupt(observed_abs, frame_index, rng=sparse_rng)[1]

            dense_err, dense_dest_err = run_sparse_direct_batch(model, observed_abs, future_abs, frame_index, dense_valid_mask, best_of_n=best_of_n)
            sparse_err, sparse_dest_err = run_sparse_direct_batch(model, observed_abs, future_abs, frame_index, sparse_valid_mask, best_of_n=best_of_n)

            total_dense_err += dense_err
            total_dense_dest_err += dense_dest_err
            total_sparse_err += sparse_err
            total_sparse_dest_err += sparse_dest_err

        total_dense_err /= len(dataset)
        total_dense_dest_err /= len(dataset)
        total_sparse_err /= len(dataset)
        total_sparse_dest_err /= len(dataset)
        return {
            'dense_ade': total_dense_err,
            'dense_fde': total_dense_dest_err,
            'sparse_direct_causal_ade': total_sparse_err,
            'sparse_direct_causal_fde': total_sparse_dest_err,
        }


    def run_training(args):
        if args.sparse_direct_mode:
            model = build_sparse_direct_model()
            if args.sparse_direct_freeze_future_head:
                if not os.path.exists(args.model_path):
                    raise FileNotFoundError("Sparse-direct freezing requires an existing dense checkpoint in --model_path.")
                _, matched_keys = load_partial_checkpoint(model, args.model_path, skip_prefixes=('encoder_past',))
                freeze_except(model, trainable_prefixes=('encoder_past',))
                logger.info("Sparse-direct initialized from {} with {} shared parameters.".format(args.model_path, len(list(matched_keys))))

            curve_path = os.path.join(output_dir, f'{args.dataset_name}_sparse_direct_ade_fde.png')
            metric_history = {'train_ade': [], 'train_fde': [], 'val_ade': [], 'val_fde': []}
            optimizer = optim.Adam(filter(lambda param: param.requires_grad, model.parameters()), lr=args.learning_rate)
            scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_decay_step_size, gamma=args.lr_decay_gamma)

            best_val_ade = float('inf')
            best_val_fde = float('inf')
            best_epoch = -1
            epochs_without_improve = 0
            val_sparse_seed = args.sparse_val_seed if args.fixed_sparse_val else None

            for epoch in range(args.num_epochs):
                start_time = time.time()
                train_loss, dest_loss, overall_loss, train_ade, train_fde = train_sparse_direct(model, optimizer, epoch)
                sparse_direct_metrics = test_sparse_direct(model, val_dl, val_dataset, args.n_values, sparse_seed=val_sparse_seed)
                metric_history['train_ade'].append(train_ade)
                metric_history['train_fde'].append(train_fde)
                metric_history['val_ade'].append(sparse_direct_metrics['sparse_direct_causal_ade'])
                metric_history['val_fde'].append(sparse_direct_metrics['sparse_direct_causal_fde'])
                plot_metric_curves(metric_history, f'{args.dataset_name} Sparse-Direct ADE/FDE', curve_path)

                improved = sparse_direct_metrics['sparse_direct_causal_ade'] < (best_val_ade - args.early_stop_min_delta)
                if improved:
                    best_val_ade = sparse_direct_metrics['sparse_direct_causal_ade']
                    best_val_fde = sparse_direct_metrics['sparse_direct_causal_fde']
                    best_epoch = epoch
                    epochs_without_improve = 0

                    ensure_parent_dir(args.sparse_direct_model_path)
                    torch.save({
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'best_epoch': best_epoch,
                        'best_val_ade': best_val_ade,
                        'best_val_fde': best_val_fde,
                    }, args.sparse_direct_model_path)
                    print("Saved sparse-direct model to:\n{}".format(args.sparse_direct_model_path))
                elif epoch + 1 >= args.early_stop_min_epochs:
                    epochs_without_improve += 1

                epoch_time = time.time() - start_time
                print(f"Time taken for sparse-direct {args.dataset_name} epoch {epoch}: {epoch_time:.2f} seconds")
                logger.info("Sparse-Direct Train Loss {}".format(train_loss))
                logger.info("Sparse-Direct Overall Loss {}".format(overall_loss))
                logger.info("Sparse-Direct Dest Loss {}".format(dest_loss))
                logger.info("Sparse-Direct Train ADE {}".format(train_ade))
                logger.info("Sparse-Direct Train FDE {}".format(train_fde))
                logger.info("Val Sparse-Direct Dense ADE {}".format(sparse_direct_metrics['dense_ade']))
                logger.info("Val Sparse-Direct Dense FDE {}".format(sparse_direct_metrics['dense_fde']))
                logger.info("Val Sparse-Direct Causal ADE {}".format(sparse_direct_metrics['sparse_direct_causal_ade']))
                logger.info("Val Sparse-Direct Causal FDE {}".format(sparse_direct_metrics['sparse_direct_causal_fde']))
                logger.info("Val Best Sparse-Direct ADE {}".format(best_val_ade))
                logger.info("Val Best Sparse-Direct FDE {}".format(best_val_fde))
                logger.info("Best Sparse-Direct Epoch {}".format(best_epoch))
                logger.info("Sparse-Direct Early Stop Counter {}".format(epochs_without_improve))
                logger.info("Sparse-Direct Curve {}".format(curve_path))
                logger.info("----->learning rate {}".format(optimizer.param_groups[0]['lr']))

                scheduler.step()
                if epoch + 1 >= args.early_stop_min_epochs and epochs_without_improve >= args.early_stop_patience:
                    logger.info(
                        "Sparse-direct early stopping triggered at epoch {}. Best epoch: {}, best val ADE: {}, best val FDE: {}".format(
                            epoch, best_epoch, best_val_ade, best_val_fde
                        )
                    )
                    break
            return

        if not args.use_sparse_adapter:
            model = build_backbone()
            curve_path = os.path.join(output_dir, f'{args.dataset_name}_backbone_ade_fde.png')
            metric_history = {'train_ade': [], 'train_fde': [], 'val_ade': [], 'val_fde': []}

            def get_param_groups(model, special_lr_layers):
                special_params = []
                base_params = []

                for name, param in model.named_parameters():
                    if any(layer_name in name for layer_name in special_lr_layers):
                        special_params.append(param)
                    else:
                        base_params.append(param)

                return special_params, base_params

            special_lr_layers = ['scale_weight_x', 'scale_weight_y', 'scale_weight_z']
            special_params, base_params = get_param_groups(model, special_lr_layers)

            optimizer = optim.Adam([
                {'params': special_params, 'lr': args.learning_rate * 100},
                {'params': base_params, 'lr': args.learning_rate}
            ])

            scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_decay_step_size, gamma=args.lr_decay_gamma)

            best_val_ade = 50
            best_val_fde = 50

            for epoch in range(args.num_epochs):
                start_time = time.time()
                train_loss, dest_loss, overall_loss, train_ade, train_fde = train(model, optimizer, epoch, args.sub_goal_indexes)
                overall_err, dest_err = test(model, val_dl, val_dataset, args.sub_goal_indexes, args.n_values)
                metric_history['train_ade'].append(train_ade)
                metric_history['train_fde'].append(train_fde)
                metric_history['val_ade'].append(overall_err)
                metric_history['val_fde'].append(dest_err)
                plot_metric_curves(metric_history, f'{args.dataset_name} Backbone ADE/FDE', curve_path)

                if best_val_ade > overall_err:
                    best_val_ade = overall_err
                    best_val_fde = dest_err

                    ensure_parent_dir(args.model_path)
                    torch.save({
						'model_state_dict': model.state_dict(),
						'optimizer_state_dict': optimizer.state_dict()
						}, args.model_path)
                    print("Saved model to:\n{}".format(args.model_path))

                epoch_time = time.time() - start_time
                print(f"Time taken for dataset {args.dataset_name} epoch {epoch}: {epoch_time:.2f} seconds")
                logger.info("Train Loss {}".format(train_loss))
                logger.info("Overall Loss {}".format(overall_loss))
                logger.info("Dest Loss {}".format(dest_loss))
                logger.info("Train ADE {}".format(train_ade))
                logger.info("Train FDE {}".format(train_fde))
                logger.info("Val ADE {}".format(overall_err))
                logger.info("Val FDE {}".format(dest_err))
                logger.info("Val Best ADE {}".format(best_val_ade))
                logger.info("Val Best FDE {}".format(best_val_fde))
                logger.info("Backbone Curve {}".format(curve_path))
                logger.info("----->learning rate {}".format(optimizer.param_groups[0]['lr']))

                scheduler.step()
            return

        if not os.path.exists(args.model_path):
            raise FileNotFoundError("Sparse adapter training requires an existing backbone checkpoint in --model_path.")

        backbone = build_backbone()
        load_checkpoint(backbone, args.model_path)
        freeze_module(backbone)

        adapter = SparseTrajectoryAdapter(
            hidden_dim=args.adapter_hidden_dim,
            num_layers=args.adapter_num_layers,
            dropout=args.adapter_dropout,
            min_valid_points=args.min_valid_points,
        ).double().cuda()

        optimizer = optim.Adam(adapter.parameters(), lr=args.adapter_learning_rate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=args.adapter_plateau_factor,
            patience=args.adapter_plateau_patience,
            min_lr=args.adapter_plateau_min_lr,
        )
        best_sparse_ade = float('inf')
        best_sparse_fde = float('inf')
        best_epoch = -1
        epochs_without_improve = 0
        curve_path = os.path.join(output_dir, f'{args.dataset_name}_sparse_adapter_ade_fde.png')
        metric_history = {'train_ade': [], 'train_fde': [], 'val_ade': [], 'val_fde': []}
        val_sparse_seed = args.sparse_val_seed if args.fixed_sparse_val else None

        for epoch in range(args.num_epochs):
            start_time = time.time()
            train_stats = train_sparse_adapter(backbone, adapter, optimizer, epoch)
            sparse_metrics = test_sparse(backbone, adapter, val_dl, val_dataset, best_of_n=args.n_values, sparse_seed=val_sparse_seed)
            dense_ade, dense_fde = test(backbone, val_dl, val_dataset, args.sub_goal_indexes, args.n_values)
            adapter_metrics = sparse_metrics['adapter']
            metric_history['train_ade'].append(train_stats['train_ade'])
            metric_history['train_fde'].append(train_stats['train_fde'])
            metric_history['val_ade'].append(adapter_metrics['ade'])
            metric_history['val_fde'].append(adapter_metrics['fde'])
            plot_metric_curves(metric_history, f'{args.dataset_name} Sparse Adapter ADE/FDE', curve_path)
            scheduler.step(adapter_metrics['ade'])

            improved = adapter_metrics['ade'] < (best_sparse_ade - args.early_stop_min_delta)
            if improved:
                best_sparse_ade = adapter_metrics['ade']
                best_sparse_fde = adapter_metrics['fde']
                best_epoch = epoch
                epochs_without_improve = 0
                ensure_parent_dir(args.adapter_model_path)
                torch.save({
                    'adapter_state_dict': adapter.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'backbone_model_path': args.model_path,
                    'best_epoch': best_epoch,
                    'best_val_ade': best_sparse_ade,
                    'best_val_fde': best_sparse_fde,
                }, args.adapter_model_path)
                print("Saved sparse adapter to:\n{}".format(args.adapter_model_path))
            elif epoch + 1 >= args.early_stop_min_epochs:
                epochs_without_improve += 1

            epoch_time = time.time() - start_time
            print(f"Time taken for sparse adapter {args.dataset_name} epoch {epoch}: {epoch_time:.2f} seconds")
            logger.info("Adapter Train Loss {}".format(train_stats['total']))
            logger.info("Adapter Recon Loss {}".format(train_stats['recon']))
            logger.info("Adapter Recon RMSE X {}".format(train_stats['recon_x']))
            logger.info("Adapter Recon RMSE Y {}".format(train_stats['recon_y']))
            logger.info("Adapter Recon RMSE Z {}".format(train_stats['recon_z']))
            logger.info("Adapter Smooth Loss {}".format(train_stats['smooth']))
            logger.info("Adapter Consistency Loss {}".format(train_stats['consistency']))
            logger.info("Adapter Feature Loss {}".format(train_stats['feature']))
            logger.info("Adapter Train ADE {}".format(train_stats['train_ade']))
            logger.info("Adapter Train FDE {}".format(train_stats['train_fde']))
            logger.info("Val Dense ADE {}".format(dense_ade))
            logger.info("Val Dense FDE {}".format(dense_fde))
            logger.info("Val Sparse Direct ADE {}".format(sparse_metrics.get('direct', {}).get('ade', float('nan'))))
            logger.info("Val Sparse Direct FDE {}".format(sparse_metrics.get('direct', {}).get('fde', float('nan'))))
            logger.info("Val Sparse Linear ADE {}".format(sparse_metrics.get('linear', {}).get('ade', float('nan'))))
            logger.info("Val Sparse Linear FDE {}".format(sparse_metrics.get('linear', {}).get('fde', float('nan'))))
            logger.info("Val Sparse Adapter ADE {}".format(adapter_metrics['ade']))
            logger.info("Val Sparse Adapter FDE {}".format(adapter_metrics['fde']))
            logger.info("Best Sparse Adapter ADE {}".format(best_sparse_ade))
            logger.info("Best Sparse Adapter FDE {}".format(best_sparse_fde))
            logger.info("Best Epoch {}".format(best_epoch))
            logger.info("Early Stop Counter {}".format(epochs_without_improve))
            logger.info("Adapter LR {}".format(optimizer.param_groups[0]['lr']))
            logger.info("Sparse Adapter Curve {}".format(curve_path))

            if epoch + 1 >= args.early_stop_min_epochs and epochs_without_improve >= args.early_stop_patience:
                logger.info(
                    "Early stopping triggered at epoch {}. Best epoch: {}, best val ADE: {}, best val FDE: {}".format(
                        epoch,
                        best_epoch,
                        best_sparse_ade,
                        best_sparse_fde,
                    )
                )
                break

    def run_eval(args):
        if args.sparse_direct_mode:
            sparse_direct_model = build_sparse_direct_model()
            load_checkpoint(sparse_direct_model, args.sparse_direct_model_path)
            sparse_direct_metrics = test_sparse_direct(
                sparse_direct_model,
                test_dl,
                test_dataset,
                args.n_values,
                sparse_seed=args.sparse_eval_seed if args.fixed_sparse_test else None,
            )
            logger.info("{}, sparse-direct dense test ADE {}".format(args.dataset_name, sparse_direct_metrics['dense_ade']))
            logger.info("{}, sparse-direct dense test FDE {}".format(args.dataset_name, sparse_direct_metrics['dense_fde']))
            logger.info("{}, sparse-direct causal ADE {}".format(args.dataset_name, sparse_direct_metrics['sparse_direct_causal_ade']))
            logger.info("{}, sparse-direct causal FDE {}".format(args.dataset_name, sparse_direct_metrics['sparse_direct_causal_fde']))

            if os.path.exists(args.model_path):
                dense_backbone = build_backbone()
                load_checkpoint(dense_backbone, args.model_path)
                dense_ade, dense_fde = test(dense_backbone, test_dl, test_dataset, args.sub_goal_indexes, args.n_values)
                legacy_sparse_metrics = test_sparse(
                    dense_backbone,
                    None,
                    test_dl,
                    test_dataset,
                    best_of_n=args.n_values,
                    sparse_seed=args.sparse_eval_seed if args.fixed_sparse_test else None,
                    baselines_override=['direct'],
                )
                logger.info("{}, dense test ADE {}".format(args.dataset_name, dense_ade))
                logger.info("{}, dense test FDE {}".format(args.dataset_name, dense_fde))
                logger.info("{}, sparse direct ADE {}".format(args.dataset_name, legacy_sparse_metrics['direct']['ade']))
                logger.info("{}, sparse direct FDE {}".format(args.dataset_name, legacy_sparse_metrics['direct']['fde']))
            return

        backbone = build_backbone()
        load_checkpoint(backbone, args.model_path)

        if not args.use_sparse_adapter:
            overall_err, dest_err = test(backbone, test_dl, test_dataset, args.sub_goal_indexes, args.n_values)
            logger.info("{}, test ADE {}".format(args.dataset_name, overall_err))
            logger.info("{}, test FDE {}".format(args.dataset_name, dest_err))
            return

        adapter = None
        baselines = select_sparse_baselines(args.sparse_baseline == 'adapter' or args.sparse_baseline == 'all')
        if 'adapter' in baselines:
            if not os.path.exists(args.adapter_model_path):
                raise FileNotFoundError("Sparse adapter evaluation requires --adapter_model_path.")
            adapter = SparseTrajectoryAdapter(
                hidden_dim=args.adapter_hidden_dim,
                num_layers=args.adapter_num_layers,
                dropout=args.adapter_dropout,
                min_valid_points=args.min_valid_points,
            ).double().cuda()
            load_checkpoint(adapter, args.adapter_model_path, state_key='adapter_state_dict')
            adapter.eval()

        if args.sparse_eval_mode in ['dense', 'all']:
            dense_ade, dense_fde = test(backbone, test_dl, test_dataset, args.sub_goal_indexes, args.n_values)
            logger.info("{}, dense test ADE {}".format(args.dataset_name, dense_ade))
            logger.info("{}, dense test FDE {}".format(args.dataset_name, dense_fde))

        if args.sparse_eval_mode in ['sparse', 'all']:
            test_sparse_seed = args.sparse_eval_seed if args.fixed_sparse_test else None
            sparse_metrics = test_sparse(backbone, adapter, test_dl, test_dataset, best_of_n=args.n_values, sparse_seed=test_sparse_seed)
            for name, values in sparse_metrics.items():
                logger.info("{}, sparse {} ADE {}".format(args.dataset_name, name, values['ade']))
                logger.info("{}, sparse {} FDE {}".format(args.dataset_name, name, values['fde']))
                logger.info("{}, sparse {} Recon MSE {}".format(args.dataset_name, name, values['recon_mse']))
                logger.info("{}, sparse {} Recon MSE X {}".format(args.dataset_name, name, values['recon_mse_x']))
                logger.info("{}, sparse {} Recon MSE Y {}".format(args.dataset_name, name, values['recon_mse_y']))
                logger.info("{}, sparse {} Recon MSE Z {}".format(args.dataset_name, name, values['recon_mse_z']))
                logger.info("{}, sparse {} Recon Bias X {}".format(args.dataset_name, name, values['recon_bias_x']))
                logger.info("{}, sparse {} Recon Bias Y {}".format(args.dataset_name, name, values['recon_bias_y']))
                logger.info("{}, sparse {} Recon Bias Z {}".format(args.dataset_name, name, values['recon_bias_z']))

    if args.visualize_sparse_pipeline:
        visualize_sparse_pipeline(args)
    elif not args.test_mode:
        run_training(args)
    else:
        run_eval(args)


if __name__ == '__main__':
    main()
