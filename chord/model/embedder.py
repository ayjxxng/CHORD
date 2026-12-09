"""Temporal tokenization and coordinate positional encoding."""

import torch
import torch.nn as nn
from einops import rearrange


def _patchwise_group_norm(x, norm):
    """Apply GroupNorm independently at each channel-patch position."""
    B, D, CL, R = x.shape
    x = x.permute(0, 2, 1, 3).reshape(B * CL, D, R)
    x = norm(x)
    return x.reshape(B, CL, D, R).permute(0, 2, 1, 3).contiguous()


# Adapted from LaBraM (https://github.com/935963004/LaBraM),
# MIT License (THIRD_PARTY_LICENSES/LaBraM-MIT.txt).
class PatchEmbedding(nn.Module):
    """Embed each raw EEG patch with a stack of strided temporal convolutions."""

    def __init__(self, patch_size, embed_dim, in_chans=1, out_chans=8, dropout=0.1):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim

        self.conv1 = nn.Conv2d(
            in_chans, out_chans, kernel_size=(1, 15), stride=(1, 8), padding=(0, 7)
        )
        self.norm1 = nn.GroupNorm(4, out_chans)
        self.conv2 = nn.Conv2d(out_chans, out_chans, kernel_size=(1, 3), padding=(0, 1))
        self.norm2 = nn.GroupNorm(4, out_chans)
        self.conv3 = nn.Conv2d(out_chans, out_chans, kernel_size=(1, 3), padding=(0, 1))
        self.norm3 = nn.GroupNorm(4, out_chans)
        self.gelu = nn.GELU()

        reduced_p = (patch_size + 2 * 7 - 15) // 8 + 1
        flat_dim = reduced_p * out_chans
        self.proj = (
            nn.Linear(flat_dim, embed_dim) if flat_dim != embed_dim else nn.Identity()
        )
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        B, C, L, P = x.shape
        x = x.reshape(B, C * L, P).unsqueeze(1)

        x = self.gelu(_patchwise_group_norm(self.conv1(x), self.norm1))
        x = self.gelu(_patchwise_group_norm(self.conv2(x), self.norm2))
        x = self.gelu(_patchwise_group_norm(self.conv3(x), self.norm3))

        x = rearrange(x, "B OC CL RP -> B CL (RP OC)")
        x = self.dropout(self.proj(x))
        return x.view(B, C, L, -1)


# Largest electrode radius in the MNE standard_1005 montage (343 electrodes, MNE 1.9.0), in metres.
_ATLAS_RADIUS = 0.12202231746102842


def normalize_coordinates(coords: torch.Tensor) -> torch.Tensor:
    """Map head coordinates (metres) into ``[0, 1]^3``.

    One isotropic scale, shared by every montage, so an electrode keeps the same
    normalized position whichever subset of electrodes a recording contains.
    """
    return 0.5 + coords / (2.0 * _ATLAS_RADIUS)


# Adapted from LUNA (https://github.com/pulp-bio/BioFoundation),
# Copyright (C) 2025 ETH Zurich, Apache License 2.0
# (THIRD_PARTY_LICENSES/Apache-2.0.txt). Modified for CHORD.
def nerf_positional_encoding(coords: torch.Tensor, embed_size: int) -> torch.Tensor:
    """Encode 3-D electrode coordinates on a bank of sinusoids.

    Args:
        coords: ``(B, C, 3)`` or ``(C, 3)``.
        embed_size: width of the returned encoding.

    Returns:
        ``(..., C, embed_size)``; zero-padded when ``embed_size`` is not a
        multiple of ``2 * 3``.
    """
    orig_shape = coords.shape
    if coords.dim() == 2:
        coords = coords.unsqueeze(0)

    N, C, dim = coords.shape
    freqs = embed_size // (2 * dim)
    leftover = embed_size - freqs * 2 * dim

    freq_bands = 2.0 ** torch.arange(freqs, device=coords.device).float()
    scaled = coords.unsqueeze(-1) * freq_bands.view(1, 1, 1, -1)
    encoded = (
        torch.stack([torch.sin(scaled), torch.cos(scaled)], dim=-1)
        .permute(0, 1, 3, 2, 4)
        .reshape(N, C, freqs * dim * 2)
    )
    if leftover > 0:
        pad = torch.zeros(N, C, leftover, device=coords.device, dtype=coords.dtype)
        encoded = torch.cat([encoded, pad], dim=-1)

    if len(orig_shape) == 2:
        encoded = encoded.squeeze(0)
    return encoded
