import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t[:, None] * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)

class ResidualBlock1D(nn.Module):
    def __init__(self, channels, time_emb_dim, dilation):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels * 2, kernel_size=3, padding=dilation, dilation=dilation)
        self.time_mlp = nn.Linear(time_emb_dim, channels)
        self.out_proj = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x, t_emb):
        h = x + self.time_mlp(t_emb).unsqueeze(-1)
        h = self.conv(h)
        gate, filt = torch.chunk(h, 2, dim=1)
        h = torch.sigmoid(gate) * torch.tanh(filt)
        return x + self.out_proj(h)

class MiniDiffWaveASR(nn.Module):

    def __init__(self, hidden_channels=64, num_layers=6, time_emb_dim=128):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )
        self.input_proj = nn.Conv1d(2, hidden_channels, kernel_size=1)
        
        self.blocks = nn.ModuleList([
            ResidualBlock1D(hidden_channels, time_emb_dim, dilation=2 ** (i % 4))
            for i in range(num_layers)
        ])
        
        self.output_proj = nn.Sequential(
            nn.SiLU(),
            nn.Conv1d(hidden_channels, 1, kernel_size=1)
        )

    def forward(self, x_noisy, cond_lr, t):
        t_emb = self.time_mlp(t)
        x = torch.cat([x_noisy, cond_lr], dim=1)  # (B, 2, L)
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h, t_emb)
        return self.output_proj(h)
