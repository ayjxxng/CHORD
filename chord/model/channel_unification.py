"""Channel Unification Module."""

import torch
import torch.nn as nn
from timm.layers import Mlp as TimmMlp

from chord.model.embedder import nerf_positional_encoding, normalize_coordinates

# Jitter added to normalized coordinates during pretraining.
_COORD_NOISE_STD = 0.02


# Adapted from LUNA (https://github.com/pulp-bio/BioFoundation),
# Copyright (C) 2025 ETH Zurich, Apache License 2.0
# (THIRD_PARTY_LICENSES/Apache-2.0.txt). Modified for CHORD.
class CrossAttentionBlock(nn.Module):
    """Learned queries attend over the channel axis, then self-attend."""

    def __init__(self, num_queries, embed_dim, num_heads, dropout_p=0.1,
                 ff_dim=2048, sa_layers=1, ortho_init=True, learn_query=True):
        super().__init__()
        self.num_queries = num_queries
        self.ortho_init = ortho_init

        self.query_embed = nn.Parameter(torch.randn(1, num_queries, embed_dim))
        self.query_embed.requires_grad = learn_query

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout_p, batch_first=True
        )
        self.ffn = TimmMlp(
            in_features=embed_dim, hidden_features=ff_dim, out_features=embed_dim,
            act_layer=nn.GELU, drop=dropout_p, norm_layer=nn.LayerNorm,
        )
        self.keys_norm = nn.LayerNorm(embed_dim)
        self.values_norm = nn.LayerNorm(embed_dim)
        self.queries_norm = nn.LayerNorm(embed_dim)
        self.query_self_attn = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                embed_dim, nhead=num_heads, activation="gelu",
                dim_feedforward=ff_dim, batch_first=True, norm_first=True,
            ),
            num_layers=sa_layers,
            enable_nested_tensor=False,
        )
        self._init_weights()

    def _init_weights(self):
        if self.ortho_init:
            nn.init.orthogonal_(self.query_embed[0], gain=1.0)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)

    def forward(self, x, key_padding_mask=None):
        queries = self.queries_norm(self.query_embed.repeat(x.size(0), 1, 1))
        attention_out, attn_weights = self.cross_attention(
            query=queries, key=self.keys_norm(x), value=self.values_norm(x),
            key_padding_mask=key_padding_mask,
        )
        attention_out = self.ffn(attention_out) + attention_out
        return self.query_self_attn(attention_out), attn_weights


# Adapted from LUNA (https://github.com/pulp-bio/BioFoundation),
# Copyright (C) 2025 ETH Zurich, Apache License 2.0
# (THIRD_PARTY_LICENSES/Apache-2.0.txt). Modified for CHORD.
class ChannelUnification(nn.Module):
    """Map ``(B, C, L, D)`` recordings onto ``(B, Q, L, D)`` latent channels."""

    def __init__(self, embed_dim=64, num_queries=4, num_heads=4, dropout=0.1,
                 sa_layers=1, ortho_init=True, learn_query=True):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_queries = num_queries

        self.channel_location_embedder = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.LayerNorm(embed_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
        )
        self.cross_attn_block = CrossAttentionBlock(
            num_queries=num_queries, embed_dim=embed_dim, num_heads=num_heads,
            dropout_p=dropout, ff_dim=embed_dim * 4, sa_layers=sa_layers,
            ortho_init=ortho_init, learn_query=learn_query,
        )
        self._init_weights()

        # Populated on every forward; consumed by the training loop.
        self.specialization_loss = torch.tensor(0.0)

    def _init_weights(self):
        for m in self.channel_location_embedder.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)

    def forward(self, x, input_coords, channel_mask=None):
        """
        Args:
            x: ``(B, C, L, D)`` per-channel tokens.
            input_coords: ``(B, C, 3)`` electrode coordinates.
            channel_mask: ``(B, C)`` bool, ``True`` for real channels.
        """
        if input_coords is None:
            raise ValueError("ChannelUnification requires input_coords.")

        B, C, L, D = x.shape
        device, dtype = x.device, x.dtype

        pos = normalize_coordinates(
            input_coords.to(dtype=dtype, device=device, non_blocking=True)
        )
        # Pretraining batches mix montages and pass a channel mask; the jitter
        # covers padded slots too, so they do not collapse onto one embedding.
        if self.training and channel_mask is not None:
            pos = pos + torch.randn_like(pos) * _COORD_NOISE_STD
        pos_emb = self.channel_location_embedder(
            nerf_positional_encoding(pos, self.embed_dim)
        )
        x = x + pos_emb.unsqueeze(-2)

        x_r = x.permute(0, 2, 1, 3).reshape(B * L, C, D)
        key_padding_mask = None
        if channel_mask is not None:
            key_padding_mask = (
                (~channel_mask).unsqueeze(1).expand(B, L, C).reshape(B * L, C)
            )
        attention_out, attn_weights = self.cross_attn_block(
            x_r, key_padding_mask=key_padding_mask
        )

        # Query specialization: penalize overlap between the queries' attention maps.
        if self.training:
            gram = torch.bmm(attn_weights, attn_weights.transpose(1, 2))
            diag = torch.eye(
                self.num_queries, device=gram.device, dtype=torch.bool
            ).unsqueeze(0)
            off_diag = gram.masked_fill(diag, 0.0)
            denom = (B * L) * self.num_queries * max(1, self.num_queries - 1)
            self.specialization_loss = (off_diag ** 2).sum() / max(1, denom)
        else:
            self.specialization_loss = torch.tensor(0.0, device=device)

        return attention_out.reshape(B, L, self.num_queries, D).permute(0, 2, 1, 3)
