import argparse
import random

import numpy as np
import torch

from exp.exp_main import Exp_Main

parser = argparse.ArgumentParser(description='AsyTO: Asymmetric Temporal Operator')

parser.add_argument('--random_seed', type=int, default=2024)
parser.add_argument('--model', type=str, default='AsyTO',
                    choices=['AsyTO', 'OperatorControl', 'CycleNet', 'DLinear', 'FilterNet', 'FITS', 'FreqCycle',
                             'FreTS', 'iTransformer', 'MixLinear', 'PatchTST', 'PhaseFormer', 'SparseTSF', 'TQNet'])
parser.add_argument('--model_id', type=str, default='AsyTO')
parser.add_argument('--checkpoints', type=str, default='./checkpoints/')

parser.add_argument('--data', type=str, required=True, help='ETTh1, ETTh2, ETTm1, ETTm2, custom or PEMS')
parser.add_argument('--root_path', type=str, required=True)
parser.add_argument('--data_path', type=str, required=True)
parser.add_argument('--enc_in', type=int, required=True, help='number of variables C')
parser.add_argument('--seq_len', type=int, default=720, help='look-back L')
parser.add_argument('--pred_len', type=int, default=96, help='horizon H')
parser.add_argument('--cycle', type=int, required=True, help='period P')

parser.add_argument('--use_revin', type=int, default=1, help='instance normalization of each window')
parser.add_argument('--cycle_rank', type=int, default=8, help='prototype rank R_p (capped at min(P, C))')
parser.add_argument('--mode_rank', type=int, default=32, help='number of residual modes R_m')
parser.add_argument('--prototype', type=str, default='lowrank', choices=['lowrank', 'full', 'shared', 'none'],
                    help='periodic prototype: low-rank U V^T, independent per variable, shared, or none')
parser.add_argument('--operator', type=str, default='factorized',
                    help="AsyTO: factorized | dense (one dense map per variable). "
                         "OperatorControl: asym | sym | toeplitz")
parser.add_argument('--response', type=str, default='cycle_shared',
                    choices=['cycle_shared', 'independent', 'scalar', 'shared'],
                    help='variable response G: computed from the prototype coordinates V, '
                         'learned per variable, one scalar per variable, or shared')
parser.add_argument('--history_basis', type=str, default='cest', choices=['cest', 'cosine', 'dense'],
                    help='history factor Psi: CeST, fixed cosine basis (L < P), or dense')
parser.add_argument('--future_basis', type=str, default='cest', choices=['cest', 'dense'],
                    help='future factor Phi: CeST (used when H > P) or dense')
parser.add_argument('--cest_rank', type=int, default=1, help='CeST rank R_k')
parser.add_argument('--dct_dim', type=int, default=64, help='number of cosine basis vectors J')
parser.add_argument('--recent_len', type=int, default=96, help='recent-window length M (0 disables)')
parser.add_argument('--phase_gate', type=int, default=1, help='phase modulation of the future factor')
parser.add_argument('--gate_cap', type=float, default=0.5)

parser.add_argument('--d_model', type=int, default=512)
parser.add_argument('--d_ff', type=int, default=2048)
parser.add_argument('--e_layers', type=int, default=2)
parser.add_argument('--n_heads', type=int, default=8)
parser.add_argument('--dropout', type=float, default=0.0)
parser.add_argument('--model_type', type=str, default='mlp', choices=['linear', 'mlp'], help='CycleNet backbone')
parser.add_argument('--period_len', type=int, default=24, help='segment length of SparseTSF, MixLinear and PhaseFormer')
parser.add_argument('--alpha', type=float, default=0.5, help='MixLinear time-domain weight')
parser.add_argument('--lpf', type=int, default=5, help='MixLinear low-pass cutoff')
parser.add_argument('--cut_freq', type=int, default=0, help='FITS cutoff frequency')
parser.add_argument('--individual', type=int, default=0, help='FITS: one upsampler per variable')
parser.add_argument('--seg_window', type=int, default=6, help='FreqCycle window length')
parser.add_argument('--seg_stride', type=int, default=6, help='FreqCycle window stride')
parser.add_argument('--window_type', type=str, default='rect', choices=['rect', 'hann', 'hamming'])
parser.add_argument('--embed_size', type=int, default=128)
parser.add_argument('--hidden_size', type=int, default=256)
parser.add_argument('--model_variant', type=str, default='PaiFilter', choices=['PaiFilter', 'TexFilter'])
parser.add_argument('--patch_len', type=int, default=16)
parser.add_argument('--stride', type=int, default=8)
parser.add_argument('--affine', type=int, default=0, help='PatchTST: learnable affine instance normalization')
parser.add_argument('--latent_dim', type=int, default=8)
parser.add_argument('--phase_layers', type=int, default=1)
parser.add_argument('--phase_num_routers', type=int, default=8)
parser.add_argument('--phase_attn_heads', type=int, default=1)
parser.add_argument('--phase_attn_dropout', type=float, default=0.1)

parser.add_argument('--train_epochs', type=int, default=30)
parser.add_argument('--patience', type=int, default=10)
parser.add_argument('--batch_size', type=int, default=256)
parser.add_argument('--learning_rate', type=float, default=0.005)
parser.add_argument('--lradj', type=str, default='type3', choices=['type3', 'type3slow', 'fits', 'constant', 'TST'])
parser.add_argument('--pct_start', type=float, default=0.3)
parser.add_argument('--loss', type=str, default='mse', choices=['mse', 'huber'])
parser.add_argument('--huber_delta', type=float, default=1.0)
parser.add_argument('--num_workers', type=int, default=2)
parser.add_argument('--gpu', type=int, default=0)

args = parser.parse_args()

random.seed(args.random_seed)
torch.manual_seed(args.random_seed)
np.random.seed(args.random_seed)
args.use_gpu = torch.cuda.is_available()

print('Args in experiment:')
print(args)

setting = '{}_{}_sl{}_pl{}_seed{}'.format(
    args.model_id, args.data_path.split('.')[0], args.seq_len, args.pred_len, args.random_seed)
exp = Exp_Main(args)
print('>>>>>>> training: {}'.format(setting))
exp.train(setting)
print('>>>>>>> testing: {}'.format(setting))
exp.test(setting)
