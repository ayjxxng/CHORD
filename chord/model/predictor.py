"""Predictor head for masked latent prediction."""

import torch.nn as nn


class MLPPredictor(nn.Module):
    def __init__(self, dim, hidden_mult=2):
        super().__init__()
        self.dim = dim
        hidden = dim * hidden_mult
        self.norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        return self.proj(x + self.mlp(self.norm(x)))
