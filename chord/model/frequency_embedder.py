# *----------------------------------------------------------------------------*
# * Copyright (C) 2025 ETH Zurich, Switzerland                                 *
# * SPDX-License-Identifier: Apache-2.0                                        *
# *                                                                            *
# * Licensed under the Apache License, Version 2.0 (the "License");            *
# * you may not use this file except in compliance with the License.           *
# * You may obtain a copy of the License at                                    *
# *                                                                            *
# * http://www.apache.org/licenses/LICENSE-2.0                                 *
# *                                                                            *
# * Unless required by applicable law or agreed to in writing, software        *
# * distributed under the License is distributed on an "AS IS" BASIS,          *
# * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.   *
# * See the License for the specific language governing permissions and        *
# * limitations under the License.                                             *
# *                                                                            *
# * Original authors: Berkay Döner, Thorir Mar Ingolfsson                      *
# * Modified for CHORD.                                                        *
# *----------------------------------------------------------------------------*

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft as fft

from einops import rearrange
from timm.layers import Mlp


class FrequencyFeatureEmbedder(nn.Module):
    """Patch-wise frequency-domain embedding."""

    def __init__(self, patch_size, embed_dim):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        in_features = 2 * (patch_size // 2 + 1)
        self.frequency_to_embed = Mlp(
            in_features=in_features,
            hidden_features=int(4 * in_features),
            out_features=embed_dim,
        )

    def forward(self, x):
        B, C, T = x.size()
        # Pad the last axis if T is not divisible by patch_size.
        if T % self.patch_size != 0:
            pad = self.patch_size - (T % self.patch_size)
            x = F.pad(x, (0, pad))
            T = x.size(-1)
        S = T // self.patch_size
        x = x.view(B, C, S, self.patch_size)

        freq = fft.rfft(x, dim=-1)                          # (B, C, S, patch_size//2 + 1)
        freq_features = torch.cat((torch.abs(freq), torch.angle(freq)), dim=-1)
        embedded = self.frequency_to_embed(freq_features)   # (B, C, S, D)
        return rearrange(embedded, 'B C S D -> B (C S) D')
