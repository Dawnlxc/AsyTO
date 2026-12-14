import torch
import torch.nn as nn

from models.AsyTO import LowRankPeriodicPrototype


class AsymmetricOperator(nn.Module):
    def __init__(self, seq_len, pred_len, channels, rank):
        super().__init__()
        self.channels = int(channels)
        self.rank = max(1, int(rank))
        self.input = nn.Linear(int(seq_len), self.rank, bias=False)
        self.output = nn.Linear(self.rank, int(pred_len), bias=False)
        self.channel = nn.Parameter(torch.ones(self.channels, self.rank))
        nn.init.orthogonal_(self.input.weight)
        nn.init.xavier_uniform_(self.output.weight)

    def forward(self, x):
        latent = self.input(x.permute(0, 2, 1))
        latent = latent * self.channel.view(1, self.channels, self.rank)
        return self.output(latent).permute(0, 2, 1).contiguous()


class SymmetricOperator(nn.Module):
    def __init__(self, seq_len, pred_len, channels, rank):
        super().__init__()
        if int(seq_len) != int(pred_len):
            raise ValueError("the symmetric operator requires seq_len == pred_len")
        self.channels = int(channels)
        self.rank = max(1, int(rank))
        self.phi = nn.Parameter(torch.empty(int(seq_len), self.rank))
        self.channel = nn.Parameter(torch.ones(self.channels, self.rank))
        nn.init.orthogonal_(self.phi)

    def forward(self, x):
        latent = torch.einsum("btc,tr->bcr", x, self.phi)
        latent = latent * self.channel.view(1, self.channels, self.rank)
        return torch.einsum("bcr,hr->bhc", latent, self.phi).contiguous()


class ToeplitzOperator(nn.Module):
    def __init__(self, seq_len, pred_len, channels, rank=None):
        super().__init__()
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.kernel = nn.Parameter(torch.zeros(self.seq_len + self.pred_len - 1))
        self.gain = nn.Parameter(torch.ones(int(channels), 1))
        with torch.no_grad():
            self.kernel[self.seq_len - 1] = 1.0
        idx = (torch.arange(self.pred_len).view(-1, 1)
               - torch.arange(self.seq_len).view(1, -1)
               + self.seq_len - 1)
        self.register_buffer("idx", idx.long(), persistent=False)

    def forward(self, x):
        w = self.kernel[self.idx]
        y = torch.einsum("btc,ht->bhc", x, w)
        return (y * self.gain.T.unsqueeze(1)).contiguous()


OPERATORS = {"asym": AsymmetricOperator, "sym": SymmetricOperator, "toeplitz": ToeplitzOperator}


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = int(configs.seq_len)
        self.pred_len = int(configs.pred_len)
        self.enc_in = int(configs.enc_in)
        self.cycle_len = int(configs.cycle)
        self.use_revin = bool(int(configs.use_revin))
        self.cycle = LowRankPeriodicPrototype(self.cycle_len, self.enc_in, int(configs.cycle_rank))
        if configs.operator not in OPERATORS:
            raise ValueError(f"OperatorControl supports --operator {sorted(OPERATORS)}")
        self.transfer = OPERATORS[configs.operator](
            self.seq_len, self.pred_len, self.enc_in, int(configs.mode_rank))

    def forward(self, x, cycle_index):
        if self.use_revin:
            mean = x.mean(dim=1, keepdim=True)
            std = torch.sqrt(torch.var(x, dim=1, keepdim=True) + 1e-5)
            x = (x - mean) / std
        x = x - self.cycle(cycle_index, self.seq_len)
        y = self.transfer(x)
        y = y + self.cycle((cycle_index + self.seq_len) % self.cycle_len, self.pred_len)
        if self.use_revin:
            y = y * std + mean
        return y
