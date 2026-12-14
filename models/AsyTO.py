import math

import torch
import torch.nn as nn

from models.Ablation import PerVariableDenseOperator, PerVariablePrototype, SharedPrototype


class LowRankPeriodicPrototype(nn.Module):
    def __init__(self, cycle_len, channels, rank):
        super().__init__()
        self.cycle_len = int(cycle_len)
        self.channels = int(channels)
        self.rank = max(1, min(int(rank), self.cycle_len, self.channels))
        self.phase = nn.Parameter(torch.empty(self.cycle_len, self.rank))
        self.channel = nn.Parameter(torch.zeros(self.channels, self.rank))
        nn.init.orthogonal_(self.phase)

    def forward(self, index, length):
        gather = (
            index.view(-1, 1)
            + torch.arange(int(length), device=index.device).view(1, -1)
        ) % self.cycle_len
        return torch.einsum("blr,cr->blc", self.phase[gather], self.channel)


class DenseFactor(nn.Module):
    def __init__(self, length, mode_rank, init):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(int(length), int(mode_rank)))
        if init == "orthogonal":
            nn.init.orthogonal_(self.weight)
        else:
            nn.init.xavier_uniform_(self.weight)

    def dense_weight(self):
        return self.weight

    def forward(self, x):
        return torch.matmul(x, self.weight)


class CeST(nn.Module):
    def __init__(self, length, cycle_len, mode_rank, cest_rank, side, recent_len=0):
        super().__init__()
        self.length = int(length)
        self.cycle_len = int(cycle_len)
        self.mode_rank = int(mode_rank)
        self.cest_rank = max(1, int(cest_rank))
        self.cycles = int(math.ceil(self.length / self.cycle_len))
        self.recent_len = max(0, min(int(recent_len), self.length)) if side == "history" else 0

        self.cycle_factor = nn.Parameter(torch.zeros(self.cycles, self.cest_rank, self.mode_rank))
        self.phase_factor = nn.Parameter(torch.empty(self.cycle_len, self.cest_rank, self.mode_rank))
        with torch.no_grad():
            self.cycle_factor[:, 0, :].fill_(1.0)
            for component in range(self.cest_rank):
                if side == "history":
                    nn.init.orthogonal_(self.phase_factor[:, component, :])
                else:
                    nn.init.xavier_uniform_(self.phase_factor[:, component, :])
            if side == "history":
                self.phase_factor[:, 0, :].div_(math.sqrt(self.cycles))

        if self.recent_len:
            self.recent_weight = nn.Parameter(torch.zeros(self.recent_len, self.mode_rank))
        else:
            self.register_parameter("recent_weight", None)

        position = torch.arange(self.length, dtype=torch.long)
        self.register_buffer("_cycle_index", position // self.cycle_len, persistent=False)
        self.register_buffer("_phase_index", position % self.cycle_len, persistent=False)

    def dense_weight(self):
        cycle = self.cycle_factor[self._cycle_index]
        phase = self.phase_factor[self._phase_index]
        return (cycle * phase).sum(dim=1)

    def forward(self, x):
        latent = torch.matmul(x, self.dense_weight())
        if self.recent_weight is not None:
            latent = latent + torch.matmul(x[..., -self.recent_len:], self.recent_weight)
        return latent


class CosineBasisFactor(nn.Module):
    def __init__(self, seq_len, mode_rank, basis_dim, recent_len=0):
        super().__init__()
        self.seq_len = int(seq_len)
        self.mode_rank = int(mode_rank)
        self.basis_dim = max(1, min(int(basis_dim), self.seq_len))
        self.recent_len = max(0, min(int(recent_len), self.seq_len))

        position = torch.arange(self.seq_len, dtype=torch.float32).view(-1, 1)
        frequency = torch.arange(self.basis_dim, dtype=torch.float32).view(1, -1)
        basis = torch.cos(math.pi * (position + 0.5) * frequency / self.seq_len)
        basis[:, 0].mul_(math.sqrt(1.0 / self.seq_len))
        if self.basis_dim > 1:
            basis[:, 1:].mul_(math.sqrt(2.0 / self.seq_len))
        self.register_buffer("basis", basis, persistent=True)

        self.mix = nn.Parameter(torch.empty(self.basis_dim, self.mode_rank))
        if self.basis_dim >= self.mode_rank:
            nn.init.orthogonal_(self.mix)
        else:
            nn.init.xavier_uniform_(self.mix)
        if self.recent_len:
            self.recent_weight = nn.Parameter(
                torch.zeros(self.recent_len, self.mode_rank)
            )
        else:
            self.register_parameter("recent_weight", None)

    def dense_weight(self):
        weight = torch.matmul(self.basis, self.mix)
        if self.recent_weight is not None:
            weight = weight.clone()
            weight[-self.recent_len:] += self.recent_weight
        return weight

    def forward(self, x):
        return torch.matmul(x, self.dense_weight())


class AsymmetricTemporalOperator(nn.Module):
    def __init__(self, seq_len, pred_len, channels, cycle_len, cycle_rank, mode_rank, *,
                 history_basis="cest", cest_rank=1, dct_dim=64, recent_len=0,
                 future_basis="cest", response="cycle_shared", phase_gate=False, gate_cap=0.5):
        super().__init__()
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.channels = int(channels)
        self.cycle_len = int(cycle_len)
        self.cycle_rank = int(cycle_rank)
        self.mode_rank = max(1, int(mode_rank))
        self.response = str(response)
        self.use_phase_gate = bool(phase_gate)
        self.gate_cap = float(gate_cap)

        if history_basis == "cest":
            self.psi = CeST(self.seq_len, self.cycle_len, self.mode_rank, cest_rank, "history", recent_len)
        elif history_basis == "cosine":
            self.psi = CosineBasisFactor(self.seq_len, self.mode_rank, dct_dim, recent_len)
        elif history_basis == "dense":
            self.psi = DenseFactor(self.seq_len, self.mode_rank, "orthogonal")
        else:
            raise ValueError(f"unknown history_basis {history_basis!r}")

        if future_basis == "cest" and self.pred_len > self.cycle_len:
            self.phi = CeST(self.pred_len, self.cycle_len, self.mode_rank, cest_rank, "future")
        else:
            self.phi = DenseFactor(self.pred_len, self.mode_rank, "xavier")

        if self.response == "independent":
            self.channel = nn.Parameter(torch.ones(self.channels, self.mode_rank))
            self.register_parameter("channel_map", None)
        elif self.response == "scalar":
            self.channel = nn.Parameter(torch.ones(self.channels, 1))
            self.register_parameter("channel_map", None)
        elif self.response == "cycle_shared":
            self.register_parameter("channel", None)
            self.channel_map = nn.Parameter(torch.empty(self.cycle_rank, self.mode_rank))
            nn.init.orthogonal_(self.channel_map)
        elif self.response == "shared":
            self.register_parameter("channel", None)
            self.register_parameter("channel_map", None)
        else:
            raise ValueError(f"unknown response {self.response!r}")

        if self.use_phase_gate:
            self.phase_map = nn.Parameter(torch.zeros(self.cycle_rank, self.mode_rank))
        else:
            self.register_parameter("phase_map", None)

    def _future_phase_features(self, cycle, future_phase_start):
        gather = (
            future_phase_start.view(-1, 1).long()
            + torch.arange(self.pred_len, device=future_phase_start.device).view(1, -1)
        ) % self.cycle_len
        return cycle.phase[gather]

    def forward(self, residual, cycle, future_phase_start):
        latent = self.psi(residual.permute(0, 2, 1))
        if self.response in {"independent", "scalar"}:
            latent = latent * self.channel.unsqueeze(0)
        elif self.response == "cycle_shared":
            channel_scale = 1.0 + self.gate_cap * torch.tanh(
                torch.matmul(cycle.channel, self.channel_map)
            )
            latent = latent * channel_scale.unsqueeze(0)

        weight = self.phi.dense_weight()
        if self.use_phase_gate:
            phase = self._future_phase_features(cycle, future_phase_start)
            phase_scale = 1.0 + self.gate_cap * torch.tanh(torch.matmul(phase, self.phase_map))
            return torch.bmm(phase_scale * weight.unsqueeze(0), latent.transpose(1, 2))
        return torch.matmul(latent, weight.T).permute(0, 2, 1).contiguous()


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = int(configs.seq_len)
        self.pred_len = int(configs.pred_len)
        self.enc_in = int(configs.enc_in)
        self.cycle_len = int(configs.cycle)
        self.use_revin = bool(int(configs.use_revin))

        self.cycle = LowRankPeriodicPrototype(self.cycle_len, self.enc_in, int(configs.cycle_rank))
        self.prototype = str(configs.prototype)
        self.residual_cycle = None
        if self.prototype == "full":
            self.residual_cycle = PerVariablePrototype(self.cycle_len, self.enc_in)
        elif self.prototype == "shared":
            self.residual_cycle = SharedPrototype(self.cycle_len, self.enc_in)
        elif self.prototype not in {"lowrank", "none"}:
            raise ValueError(f"unknown prototype {self.prototype!r}")
        self.use_prototype = self.prototype != "none"

        self.operator = str(configs.operator)
        if self.operator == "dense":
            self.transfer = PerVariableDenseOperator(self.seq_len, self.pred_len, self.enc_in)
        elif self.operator == "factorized":
            self.transfer = AsymmetricTemporalOperator(
                self.seq_len, self.pred_len, self.enc_in, self.cycle_len,
                self.cycle.rank, int(configs.mode_rank),
                history_basis=configs.history_basis,
                cest_rank=int(configs.cest_rank),
                dct_dim=int(configs.dct_dim),
                recent_len=int(configs.recent_len),
                future_basis=configs.future_basis,
                response=configs.response,
                phase_gate=bool(int(configs.phase_gate)),
                gate_cap=float(configs.gate_cap),
            )
        else:
            raise ValueError(f"unknown operator {self.operator!r}")

    def _prototype(self):
        return self.cycle if self.prototype == "lowrank" else self.residual_cycle

    def forward(self, x, cycle_index):
        if self.use_revin:
            mean = x.mean(dim=1, keepdim=True)
            std = torch.sqrt(torch.var(x, dim=1, keepdim=True) + 1e-5)
            x = (x - mean) / std

        residual = x
        if self.use_prototype:
            residual = residual - self._prototype()(cycle_index, self.seq_len)
        future_phase = (cycle_index + self.seq_len) % self.cycle_len
        if self.operator == "factorized":
            y = self.transfer(residual, self.cycle, future_phase)
        else:
            y = self.transfer(residual)
        if self.use_prototype:
            y = y + self._prototype()(future_phase, self.pred_len)

        if self.use_revin:
            y = y * std + mean
        return y
