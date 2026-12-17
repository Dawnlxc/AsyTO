import os

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset


def time_features(dates):
    dates = pd.DatetimeIndex(pd.to_datetime(dates))
    return np.stack([
        dates.hour / 23.0 - 0.5,
        dates.dayofweek / 6.0 - 0.5,
        (dates.day - 1) / 30.0 - 0.5,
        (dates.dayofyear - 1) / 365.0 - 0.5,
    ], axis=1)


class _WindowDataset(Dataset):
    def __init__(self, root_path, data_path, flag, size, cycle, time_marks=False):
        assert flag in ['train', 'val', 'test']
        self.set_type = {'train': 0, 'val': 1, 'test': 2}[flag]
        self.seq_len, self.pred_len = size
        self.cycle = cycle
        self.root_path = root_path
        self.data_path = data_path
        data, border1s, border2s, dates = self._load()
        scaler = StandardScaler()
        scaler.fit(data[border1s[0]:border2s[0]])
        data = scaler.transform(data)
        border1, border2 = border1s[self.set_type], border2s[self.set_type]
        self.data = data[border1:border2]
        self.cycle_index = (np.arange(len(data)) % self.cycle)[border1:border2]
        self.marks = None
        if time_marks:
            marks = np.zeros((len(data), 1)) if dates is None else time_features(dates)
            self.marks = marks[border1:border2]

    def __getitem__(self, index):
        s_end = index + self.seq_len
        seq_x = self.data[index:s_end]
        seq_y = self.data[s_end:s_end + self.pred_len]
        cycle_index = torch.tensor(self.cycle_index[s_end])
        if self.marks is not None:
            return seq_x, seq_y, cycle_index, self.marks[index:s_end]
        return seq_x, seq_y, cycle_index

    def __len__(self):
        return len(self.data) - self.seq_len - self.pred_len + 1


class Dataset_ETT_hour(_WindowDataset):
    def _load(self):
        df = pd.read_csv(os.path.join(self.root_path, self.data_path))
        m = 30 * 24
        border1s = [0, 12 * m - self.seq_len, 16 * m - self.seq_len]
        border2s = [12 * m, 16 * m, 20 * m]
        return df[df.columns[1:]].values, border1s, border2s, df['date'].values


class Dataset_ETT_minute(_WindowDataset):
    def _load(self):
        df = pd.read_csv(os.path.join(self.root_path, self.data_path))
        m = 30 * 24 * 4
        border1s = [0, 12 * m - self.seq_len, 16 * m - self.seq_len]
        border2s = [12 * m, 16 * m, 20 * m]
        return df[df.columns[1:]].values, border1s, border2s, df['date'].values


class Dataset_Custom(_WindowDataset):
    def _load(self):
        df = pd.read_csv(os.path.join(self.root_path, self.data_path))
        cols = [c for c in df.columns if c not in ('date', 'OT')]
        values = df[cols + ['OT']].values
        n = len(df)
        num_train, num_test = int(n * 0.7), int(n * 0.2)
        num_vali = n - num_train - num_test
        border1s = [0, num_train - self.seq_len, n - num_test - self.seq_len]
        border2s = [num_train, num_train + num_vali, n]
        return values, border1s, border2s, df['date'].values


class Dataset_PEMS(_WindowDataset):
    def _load(self):
        data = np.load(os.path.join(self.root_path, self.data_path), allow_pickle=True)['data'][:, :, 0]
        n = len(data)
        num_train, num_test, num_valid = int(n * 0.6), int(n * 0.2), int(n * 0.2)
        border1s = [0, num_train - self.seq_len, n - num_test - self.seq_len]
        border2s = [num_train, num_train + num_valid, n]
        return data, border1s, border2s, None
