import csv
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.optim import lr_scheduler

from data_provider.data_factory import data_provider
from models import AsyTO, OperatorControl
from models.baselines import (CycleNet, DLinear, FilterNet, FITS, FreqCycle, FreTS, iTransformer, MixLinear,
                              PatchTST, PhaseFormer, SparseTSF, TQNet)
from utils.tools import EarlyStopping, adjust_learning_rate

MODELS = {
    'AsyTO': AsyTO, 'OperatorControl': OperatorControl,
    'CycleNet': CycleNet, 'DLinear': DLinear, 'FilterNet': FilterNet, 'FITS': FITS, 'FreqCycle': FreqCycle,
    'FreTS': FreTS, 'iTransformer': iTransformer, 'MixLinear': MixLinear, 'PatchTST': PatchTST,
    'PhaseFormer': PhaseFormer, 'SparseTSF': SparseTSF, 'TQNet': TQNet,
}
CYCLE_MODELS = {'AsyTO', 'OperatorControl', 'CycleNet', 'FreqCycle', 'TQNet'}


class Exp_Main:
    def __init__(self, args):
        self.args = args
        if args.use_gpu:
            self.device = torch.device('cuda:{}'.format(args.gpu))
        else:
            self.device = torch.device('cpu')
        self.model = MODELS[args.model].Model(args).float().to(self.device)

    def _get_data(self, flag):
        return data_provider(self.args, flag)

    def _forward(self, batch):
        batch_x, batch_y, cycle_index = batch[:3]
        batch_x = batch_x.float().to(self.device)
        batch_y = batch_y.float().to(self.device)
        if self.args.model in CYCLE_MODELS:
            return self.model(batch_x, cycle_index.int().to(self.device)), batch_y
        if self.args.model == 'iTransformer':
            return self.model(batch_x, batch[3].float().to(self.device)), batch_y
        return self.model(batch_x), batch_y

    def vali(self, vali_loader, criterion):
        total, weight = 0.0, 0
        self.model.eval()
        with torch.no_grad():
            for batch in vali_loader:
                outputs, batch_y = self._forward(batch)
                loss = criterion(outputs.detach().cpu(), batch_y.detach().cpu())
                total += float(loss) * int(batch_y.size(0))
                weight += int(batch_y.size(0))
        self.model.train()
        return total / max(weight, 1)

    def train(self, setting):
        _, train_loader = self._get_data(flag='train')
        _, vali_loader = self._get_data(flag='val')

        path = os.path.join(self.args.checkpoints, setting)
        os.makedirs(path, exist_ok=True)
        n_param = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print('n_param: {}'.format(n_param))

        early_stopping = EarlyStopping(patience=self.args.patience)
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        criterion = nn.SmoothL1Loss(beta=self.args.huber_delta) if self.args.loss == 'huber' else nn.MSELoss()
        scheduler = lr_scheduler.OneCycleLR(optimizer=model_optim, steps_per_epoch=len(train_loader),
                                            pct_start=self.args.pct_start, epochs=self.args.train_epochs,
                                            max_lr=self.args.learning_rate)

        for epoch in range(self.args.train_epochs):
            train_loss = []
            self.model.train()
            epoch_time = time.time()
            for batch in train_loader:
                model_optim.zero_grad()
                outputs, batch_y = self._forward(batch)
                loss = criterion(outputs, batch_y)
                train_loss.append(loss.item())
                loss.backward()
                model_optim.step()
                if self.args.lradj == 'TST':
                    scheduler.step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            vali_loss = self.vali(vali_loader, criterion)
            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f}".format(
                epoch + 1, len(train_loader), np.average(train_loss), vali_loss))
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break
            if self.args.lradj != 'TST':
                adjust_learning_rate(model_optim, epoch + 1, self.args)

        self.model.load_state_dict(torch.load(os.path.join(path, 'checkpoint.pth'), weights_only=True))
        return self.model

    def _metrics(self, loader):
        sse = sae = 0.0
        n_values = 0
        self.model.eval()
        with torch.no_grad():
            for batch in loader:
                outputs, batch_y = self._forward(batch)
                diff = outputs - batch_y
                sse += float(diff.square().sum(dim=(0, 1), dtype=torch.float64).cpu().sum())
                sae += float(diff.abs().sum(dim=(0, 1), dtype=torch.float64).cpu().sum())
                n_values += int(diff.numel())
        return sse / max(n_values, 1), sae / max(n_values, 1)

    def test(self, setting):
        self.model.load_state_dict(torch.load(os.path.join(self.args.checkpoints, setting, 'checkpoint.pth'),
                                              map_location=self.device, weights_only=True))
        mse, mae = self._metrics(self._get_data(flag='test')[1])
        val_mse, val_mae = self._metrics(self._get_data(flag='val')[1])
        print('mse:{}, mae:{}'.format(mse, mae))
        print('val_mse:{}, val_mae:{}'.format(val_mse, val_mae))

        row = {
            'setting': setting,
            'model': self.args.model,
            'data_path': self.args.data_path,
            'seq_len': self.args.seq_len,
            'pred_len': self.args.pred_len,
            'random_seed': self.args.random_seed,
            'mse': mse,
            'mae': mae,
            'val_mse': val_mse,
            'val_mae': val_mae,
            'param_count': int(sum(p.numel() for p in self.model.parameters())),
        }
        folder = os.path.join('./results', setting)
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, 'metrics_summary.csv'), 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerow(row)
