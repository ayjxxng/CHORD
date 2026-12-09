"""CHORD-Mamba block."""

import torch
import torch.nn as nn

from chord.model.ssm import CHORDSSMCell, CHORDSSMConfig


class CHORDMambaBlock(nn.Module):
    def __init__(
        self,
        d_model,
        state_size,
        n_channels,
        expand=2,
        d_conv=4,
        dropout=0.1,
        r=4,
    ):
        super().__init__()
        self.d_model = d_model
        self.norm_in = nn.RMSNorm(d_model)

        self.ssm = CHORDSSMCell(
            CHORDSSMConfig(
                d_model=d_model,
                d_state=state_size,
                expand_factor=expand,
                d_conv=d_conv,
                n_channels=n_channels,
                r=r,
                mode="parallel",
            )
        )
        self.norm_ssm = nn.LayerNorm(d_model)
        self.alpha = nn.Parameter(torch.tensor(0.2))

        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm_out = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, Q, L, D)
        residual = x

        x = self.norm_in(x)

        y = self.ssm(x)
        # The scaled residual mix is accumulated in fp32 for stability under
        # mixed-precision training.
        y = (self.alpha.float() * self.norm_ssm(y.float()) + residual.float()).to(x.dtype)

        out = self.out_proj(y).float() + residual.float()
        return self.dropout(self.norm_out(out).to(x.dtype))
