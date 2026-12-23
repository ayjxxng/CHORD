"""Classification heads."""

import torch
import torch.nn as nn


class AttentionPooling1d(nn.Module):
    """Learned attention pooling over the token axis: ``(B, T, D) -> (B, D)``."""

    def __init__(self, d_model, attn_hidden=None):
        super().__init__()
        hidden = attn_hidden or d_model
        self.attn = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        weights = torch.softmax(self.attn(x).squeeze(-1), dim=1)
        return torch.einsum("bt,btc->bc", weights, x)


class TemporalHead(nn.Module):
    """Attention-pool the tokens, then classify with a two-layer MLP."""

    def __init__(self, d_model, num_classes, dropout=0.2, attn_hidden=None):
        super().__init__()
        self.pool = AttentionPooling1d(d_model, attn_hidden=attn_hidden)
        self.mlp = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, num_classes),
        )

    def forward(self, x):
        return self.mlp(self.pool(x))


class ConcatHead(nn.Module):
    """Flatten the tokens, normalize, and classify with one linear layer."""

    def __init__(self, in_dim, num_classes):
        super().__init__()
        self.norm = nn.BatchNorm1d(in_dim, affine=False)
        self.linear = nn.Linear(in_dim, num_classes)

    def forward(self, x):
        return self.linear(self.norm(x.reshape(x.shape[0], -1)))
