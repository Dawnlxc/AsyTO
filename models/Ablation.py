import torch
import torch.nn as nn


class PerVariablePrototype(nn.Module):
    def __init__(self, cycle_len, channels):
        super().__init__()
        self.cycle_len = int(cycle_len)
        self.channels = int(channels)
        self.q = nn.Parameter(torch.zeros(self.cycle_len, self.channels))

    def forward(self, index, length):
        gather = (
            index.view(-1, 1)
            + torch.arange(length, device=index.device).view(1, -1)
        ) % self.cycle_len
        return self.q[gather]


class SharedPrototype(nn.Module):
    def __init__(self, cycle_len, channels):
        super().__init__()
        self.cycle_len = int(cycle_len)
        self.channels = int(channels)
        self.q = nn.Parameter(torch.zeros(self.cycle_len))

    def forward(self, index, length):
        gather = (
            index.view(-1, 1)
            + torch.arange(length, device=index.device).view(1, -1)
        ) % self.cycle_len
        return self.q[gather].unsqueeze(-1).expand(-1, -1, self.channels)


class PerVariableDenseOperator(nn.Module):
    def __init__(self, seq_len, pred_len, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(int(channels), int(pred_len), int(seq_len)))
        for c in range(int(channels)):
            nn.init.xavier_uniform_(self.weight[c])

    def forward(self, x):
        return torch.einsum("btc,cht->bhc", x, self.weight).contiguous()
