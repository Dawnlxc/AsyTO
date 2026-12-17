from math import sqrt

import torch
import torch.nn as nn
import torch.nn.functional as F


class FullAttention(nn.Module):
    def __init__(self, attention_dropout):
        super().__init__()
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values):
        B, L, H, E = queries.shape
        scale = 1.0 / sqrt(E)
        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        V = torch.einsum("bhls,bshd->blhd", A, values)
        return V.contiguous()


class AttentionLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads):
        super().__init__()
        d_keys = d_model // n_heads
        d_values = d_model // n_heads
        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

    def forward(self, queries, keys, values):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads
        queries = self.query_projection(queries).view(B, L, H, -1)
        keys = self.key_projection(keys).view(B, S, H, -1)
        values = self.value_projection(values).view(B, S, H, -1)
        out = self.inner_attention(queries, keys, values)
        out = out.view(B, L, -1)
        return self.out_projection(out)


class CrossPhaseRoutingLayer(nn.Module):
    def __init__(self, latent_dim, num_routers, num_heads, dropout, period_len):
        super().__init__()
        self.period_len = period_len

        self.router = nn.Parameter(torch.randn(num_routers, latent_dim))
        nn.init.trunc_normal_(self.router, std=0.02)
        self.pos_embedding = nn.Parameter(torch.zeros(period_len, latent_dim))
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

        self.router_sender = AttentionLayer(FullAttention(dropout), latent_dim, num_heads)
        self.router_receiver = AttentionLayer(FullAttention(dropout), latent_dim, num_heads)

        self.norm1 = nn.LayerNorm(latent_dim)
        self.norm2 = nn.LayerNorm(latent_dim)
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, 4 * latent_dim),
            nn.GELU(),
            nn.Linear(4 * latent_dim, latent_dim),
        )
        self.dropout_layer = nn.Dropout(dropout)

    def forward(self, Z):
        B, C, L, D = Z.shape
        x = Z.view(B * C, L, D)

        if L == self.period_len:
            pe = self.pos_embedding.unsqueeze(0).expand(B * C, -1, -1)
        elif L < self.period_len:
            pe = self.pos_embedding[:L, :].unsqueeze(0).expand(B * C, -1, -1)
        else:
            repeat_factor = (L + self.period_len - 1) // self.period_len
            expanded_pe = self.pos_embedding.repeat(repeat_factor, 1)
            pe = expanded_pe[:L, :].unsqueeze(0).expand(B * C, -1, -1)
        x = x + pe

        batch_router = self.router.unsqueeze(0).expand(B * C, -1, -1)
        router_buffer = self.router_sender(batch_router, x, x)
        router_receive = self.router_receiver(x, router_buffer, router_buffer)

        out = x + self.dropout_layer(router_receive)
        out = self.norm1(out)
        mlp_out = self.mlp(out)
        out = out + self.dropout_layer(mlp_out)
        out = self.norm2(out)
        return out.view(B, C, L, D)


class PhaseEmbedding(nn.Module):
    def __init__(self, p_in, latent_dim):
        super().__init__()
        self.norm = nn.LayerNorm(latent_dim)
        self.projection = nn.Linear(p_in, latent_dim)

    def forward(self, phase_series):
        return self.norm(self.projection(phase_series))


class CrossPhaseRoutingUnit(nn.Module):
    def __init__(self, apply_in_proj, apply_out_proj, num_periods_input, latent_dim,
                 num_routers, num_heads, dropout, period_len):
        super().__init__()
        self.apply_in_proj = apply_in_proj
        if apply_in_proj:
            self.in_proj = nn.Sequential(
                nn.Linear(num_periods_input, latent_dim),
                nn.LayerNorm(latent_dim),
            )
        else:
            self.in_proj = None
        self.interact = CrossPhaseRoutingLayer(latent_dim, num_routers, num_heads, dropout, period_len)
        self.out_proj = nn.Linear(latent_dim, num_periods_input) if apply_out_proj else None

    def forward(self, phase_series, z_prev):
        z = z_prev
        if self.apply_in_proj:
            z = z_prev + self.in_proj(phase_series)
        z = self.interact(z)
        y_phase_steps = self.out_proj(z) if self.out_proj is not None else None
        return z, y_phase_steps


class PhasePredictor(nn.Module):
    def __init__(self, p_out, latent_dim):
        super().__init__()
        self.decoder = nn.Linear(latent_dim, p_out)

    def forward(self, z):
        return self.decoder(z)


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.period_len = configs.period_len
        self.latent_dim = configs.latent_dim
        self.use_revin = bool(configs.use_revin)
        self.revin_eps = 1e-5

        self.num_periods_input = (self.seq_len + self.period_len - 1) // self.period_len
        self.num_periods_output = (self.pred_len + self.period_len - 1) // self.period_len
        self.pad_seq_len = self.num_periods_input * self.period_len - self.seq_len

        self.embedding = PhaseEmbedding(self.num_periods_input, self.latent_dim)
        self.routing_layers = nn.ModuleList([
            CrossPhaseRoutingUnit(
                apply_in_proj=layer > 0,
                apply_out_proj=layer < configs.phase_layers - 1,
                num_periods_input=self.num_periods_input,
                latent_dim=self.latent_dim,
                num_routers=configs.phase_num_routers,
                num_heads=configs.phase_attn_heads,
                dropout=configs.phase_attn_dropout,
                period_len=self.period_len,
            ) for layer in range(configs.phase_layers)
        ])
        self.predictor = PhasePredictor(self.num_periods_output, self.latent_dim)

    def forward(self, x_enc):
        if self.use_revin:
            mu = x_enc.mean(dim=1, keepdim=True)
            var = x_enc.var(dim=1, keepdim=True, unbiased=False)
            sigma = (var + self.revin_eps).sqrt()
            x_enc = (x_enc - mu) / sigma

        x = x_enc.permute(0, 2, 1)
        B, C, L = x.shape
        if self.pad_seq_len > 0:
            x = F.pad(x, (0, self.pad_seq_len), mode="circular")
        x_periods = x.view(B, C, self.num_periods_input, self.period_len)
        phase_series = x_periods.permute(0, 1, 3, 2).contiguous()

        Z = self.embedding(phase_series)
        phase_series_cur = phase_series
        for layer_index, unit in enumerate(self.routing_layers):
            Z, y_phase_steps_p_in = unit(phase_series_cur, Z)
            if layer_index < len(self.routing_layers) - 1:
                phase_series_cur = y_phase_steps_p_in

        y_phase_steps = self.predictor(Z)
        y_periods = y_phase_steps.permute(0, 1, 3, 2).contiguous()
        y_hat = y_periods.reshape(B, C, -1)[..., :self.pred_len].permute(0, 2, 1)

        if self.use_revin:
            y_hat = y_hat * sigma + mu
        return y_hat
