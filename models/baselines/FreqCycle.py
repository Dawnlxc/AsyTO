import torch
import torch.nn as nn


class RecurrentCycle(nn.Module):
    def __init__(self, cycle_len, channel_size):
        super().__init__()
        self.cycle_len = cycle_len
        self.channel_size = channel_size
        self.data = nn.Parameter(torch.zeros(cycle_len, channel_size), requires_grad=True)

    def forward(self, index, length):
        gather_index = (index.view(-1, 1) + torch.arange(length, device=index.device).view(1, -1)) % self.cycle_len
        return self.data[gather_index]


class TimeSeg(nn.Module):
    def __init__(self, input_len, pred_len, window_size, stride, d_model, window_type, device):
        super().__init__()
        self.input_len = input_len
        self.pred_len = pred_len
        self.seg_num = (input_len - window_size) // stride + 1
        self.windows = {}
        for i in range(self.seg_num):
            start = i * stride
            end = start + window_size
            if window_type == "hamming":
                window = torch.hamming_window(window_size, periodic=False, device=device)
            elif window_type == "hann":
                window = torch.hann_window(window_size, periodic=False, device=device)
            elif window_type == "rect":
                window = torch.ones(window_size, device=device)
            else:
                raise ValueError(f"unknown window_type {window_type!r}")
            full_window = torch.zeros(self.input_len, device=device)
            full_window[start:end] = window
            self.windows[i] = full_window

        self.time_linear = nn.Sequential(
            nn.Linear(self.input_len, d_model),
            nn.ReLU(),
            nn.Linear(d_model, self.pred_len),
        )

    def forward(self, x, Tweight):
        x = x.unsqueeze(2)
        segx = torch.zeros((x.shape[0], x.shape[1], self.seg_num, x.shape[3]), device=x.device)
        for i in range(self.seg_num):
            segx[:, :, i:i + 1, :] = x * self.windows[i].to(x.device)

        segw = torch.fft.rfft(segx)
        segw = segw * torch.softmax(Tweight, dim=0)
        segw = torch.sum(segw, dim=2)
        y = torch.fft.irfft(segw, n=self.input_len)
        return self.time_linear(y)


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.cycle_len = configs.cycle
        self.d_model = configs.d_model
        self.use_revin = configs.use_revin
        self.seg_num = (self.seq_len - configs.seg_window) // configs.seg_stride + 1

        self.cycleQueue = RecurrentCycle(cycle_len=self.cycle_len, channel_size=self.enc_in)
        self.Tweight = nn.Parameter(
            1 / self.seg_num * torch.ones(self.seg_num, self.seq_len // 2 + 1),
            requires_grad=True,
        )
        self.model = nn.Sequential(
            nn.Linear(self.seq_len, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, self.pred_len),
        )
        device = torch.device("cuda", configs.gpu) if configs.use_gpu else torch.device("cpu")
        self.seg_layer = TimeSeg(
            self.seq_len, self.pred_len, configs.seg_window, configs.seg_stride,
            self.d_model, configs.window_type, device,
        )

    def forward(self, x, cycle_index):
        if self.use_revin:
            seq_mean = torch.mean(x, dim=1, keepdim=True)
            seq_var = torch.var(x, dim=1, keepdim=True) + 1e-5
            x = (x - seq_mean) / torch.sqrt(seq_var)

        x = x - self.cycleQueue(cycle_index, self.seq_len)
        y = self.seg_layer(x.permute(0, 2, 1), self.Tweight).permute(0, 2, 1)
        y = y + self.cycleQueue((cycle_index + self.seq_len) % self.cycle_len, self.pred_len)

        if self.use_revin:
            y = y * torch.sqrt(seq_var) + seq_mean
        return y
