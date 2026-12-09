"""Decode latent channels back to recording channels."""

import torch.nn as nn
from timm.layers import Mlp as TimmMlp

from chord.conf.channels import NUM_CHANNEL_NAMES
from chord.model.embedder import nerf_positional_encoding, normalize_coordinates


# Adapted from LUNA (https://github.com/pulp-bio/BioFoundation),
# Copyright (C) 2025 ETH Zurich, Apache License 2.0
# (THIRD_PARTY_LICENSES/Apache-2.0.txt). Modified for CHORD.
class LatentToChannelDecoder(nn.Module):
    """Project ``(B, Q, L, D)`` latent channels onto ``(B, C, L, output_dim)``."""

    def __init__(self, embed_dim, num_heads=4, n_layers=1, dropout=0.0,
                 output_dim=None):
        super().__init__()
        self.embed_dim = embed_dim
        self.output_dim = output_dim if output_dim is not None else embed_dim

        self.channel_location_embedder = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.LayerNorm(embed_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
        )
        self.channel_emb = nn.Embedding(NUM_CHANNEL_NAMES, embed_dim)

        layer = nn.TransformerDecoderLayer(
            d_model=embed_dim, nhead=num_heads, dropout=dropout,
            batch_first=True, activation="gelu",
            dim_feedforward=int(embed_dim * 4), norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = TimmMlp(
            in_features=embed_dim,
            hidden_features=int(embed_dim * 4),
            out_features=self.output_dim,
            act_layer=nn.GELU,
            drop=0.0,
        )

    def _build_queries(self, input_coords, input_chans, channel_mask=None):
        coords = input_coords.to(dtype=self.norm.weight.dtype)
        coords = normalize_coordinates(coords)
        loc_emb = self.channel_location_embedder(
            nerf_positional_encoding(coords, self.embed_dim)
        )

        if (input_chans is not None and input_chans.numel() > 0
                and input_chans.dim() == 2
                and input_chans.shape == loc_emb.shape[:2]):
            # Index -1 marks a channel absent from the name vocabulary; its
            # name contribution is zeroed so only the coordinate term remains.
            valid = (input_chans >= 0).to(loc_emb.dtype).unsqueeze(-1)
            name_emb = self.channel_emb(input_chans.clamp(min=0).long()) * valid
            return loc_emb + name_emb
        return loc_emb

    def forward(self, x, input_coords, input_chans=None, channel_mask=None):
        B, Q, L, D = x.shape
        queries = self._build_queries(input_coords, input_chans, channel_mask)
        C = queries.shape[1]

        # Decode each patch position independently.
        q_per_l = queries.unsqueeze(1).expand(B, L, C, D).reshape(B * L, C, D)
        memory = x.permute(0, 2, 1, 3).reshape(B * L, Q, D)

        tgt_key_padding_mask = None
        if channel_mask is not None:
            tgt_key_padding_mask = (
                (~channel_mask).unsqueeze(1).expand(B, L, C).reshape(B * L, C)
            )

        out = self.decoder(
            tgt=q_per_l, memory=memory, tgt_key_padding_mask=tgt_key_padding_mask
        )
        out = self.head(self.norm(out))
        return out.reshape(B, L, C, self.output_dim).permute(0, 2, 1, 3)
