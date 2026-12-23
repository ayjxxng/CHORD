"""CHORD — an EEG foundation model with a cross-channel low-rank update.

Pipeline
--------
1. **Temporal-spectral tokenization.** Each raw patch is embedded by a stack of
   temporal convolutions and by a frequency-domain embedder; the two are summed.
2. **Channel unification.** Coordinate-conditioned queries map the recording's
   electrode layout onto ``Q`` latent channels.
3. **CHORD-Mamba blocks.** The latent-channel sequences evolve over time, with
   their recurrent states coupled through a shared low-rank core.
4. **Head.** Either a classifier over the pooled tokens, or — during masked
   latent prediction — a decoder back to channel space followed by a predictor.
"""

import torch
import torch.nn as nn

from chord.model.channel_decoder import LatentToChannelDecoder
from chord.model.channel_unification import ChannelUnification
from chord.model.chord_mamba import CHORDMambaBlock
from chord.model.embedder import PatchEmbedding
from chord.model.frequency_embedder import FrequencyFeatureEmbedder
from chord.model.heads import ConcatHead, TemporalHead
from chord.model.predictor import MLPPredictor


class CHORD(nn.Module):
    def __init__(
        self,
        num_classes,
        embed_dim,
        expand,
        num_layers,
        num_queries,
        rank,
        sa_layers,
        state_size=16,
        patch_size=200,
        ortho_init=True,
        learn_query=True,
        pretrain=False,
        tuning_mode="full",
        decoder_n_layers=1,
        predictor_hidden_mult=2,
        decoder_n_heads=4,
        target_layers=1,
        head="temporal",
        num_patches=None,
    ):
        super().__init__()
        self.pretrain = pretrain
        self.patch_size = patch_size
        self.tuning_mode = tuning_mode
        # The pretraining target is the mean output of the teacher's last
        # ``target_layers`` blocks (1 = final block only).
        self.target_layers = target_layers

        # 1. Tokenization: temporal patches plus spectral features.
        self.patch_embed = PatchEmbedding(patch_size, embed_dim)
        self.freq_embed = FrequencyFeatureEmbedder(patch_size, embed_dim)

        # Learned token substituted at masked positions during pretraining.
        self.mask_token = None
        if pretrain:
            self.mask_token = nn.Parameter(torch.zeros(1, 1, 1, embed_dim))
            nn.init.normal_(self.mask_token, std=0.02)

        # 2. Channel unification onto Q latent channels.
        self.channel_unification = ChannelUnification(
            embed_dim=embed_dim,
            num_queries=num_queries,
            sa_layers=sa_layers,
            ortho_init=ortho_init,
            learn_query=learn_query,
        )

        # 3. Recurrent backbone.
        self.blocks = nn.ModuleList(
            CHORDMambaBlock(
                d_model=embed_dim,
                state_size=state_size,
                n_channels=num_queries,
                expand=expand,
                r=rank,
            )
            for _ in range(num_layers)
        )

        # 4. Head.
        if pretrain:
            self.decoder = LatentToChannelDecoder(
                embed_dim=embed_dim,
                num_heads=decoder_n_heads,
                n_layers=decoder_n_layers,
                output_dim=embed_dim,
            )
            self.predictor = MLPPredictor(
                dim=embed_dim, hidden_mult=predictor_hidden_mult
            )
            self.fc = None
        else:
            self.decoder = None
            self.predictor = None
            if num_classes <= 0:
                self.fc = None
            elif tuning_mode == "lp":
                linear = nn.Linear(embed_dim, num_classes)
                nn.init.zeros_(linear.weight)
                nn.init.zeros_(linear.bias)
                self.fc = linear
            elif head == "concat":
                if not num_patches:
                    raise ValueError("the concat head needs num_patches (patches per window)")
                self.fc = ConcatHead(num_queries * num_patches * embed_dim, num_classes)
            elif head == "temporal":
                self.fc = TemporalHead(
                    d_model=embed_dim,
                    num_classes=num_classes,
                    attn_hidden=embed_dim,
                )
            else:
                raise ValueError(f"unknown head '{head}'")

    def forward(self, x, input_coords, input_chans=None, channel_mask=None,
                bool_masked_pos=None):
        """
        Args:
            x: ``(B, C, L, P)`` patched signal.
            input_coords: ``(B, C, 3)`` electrode coordinates.
            input_chans: ``(B, C)`` channel-name indices (pretraining decoder).
            channel_mask: ``(B, C)`` bool, ``True`` for real channels.
            bool_masked_pos: ``(B, C, L)`` bool; masked positions for the
                student pass of masked latent prediction.
        """
        B, C, L, P = x.shape

        tokens = self.patch_embed(x)
        tokens = tokens + self.freq_embed(x.reshape(B, C, L * P)).view(B, C, L, -1)

        if bool_masked_pos is not None:
            mask_token = self.mask_token.expand(B, C, L, -1)
            w = bool_masked_pos.unsqueeze(-1).type_as(mask_token)
            tokens = tokens * (1 - w) + mask_token * w

        latent = self.channel_unification(
            tokens, input_coords=input_coords, channel_mask=channel_mask
        )

        average_blocks = (self.pretrain and bool_masked_pos is None
                          and self.target_layers > 1)
        block_outputs = []
        for block in self.blocks:
            latent = block(latent)
            if average_blocks:
                block_outputs.append(latent)
        if average_blocks:
            latent = torch.stack(block_outputs[-self.target_layers:], dim=0).mean(dim=0)

        if self.pretrain:
            decoded = self.decoder(
                latent,
                input_coords=input_coords,
                input_chans=input_chans,
                channel_mask=channel_mask,
            )
            # The teacher stops at the decoder; the student refines with the predictor.
            if bool_masked_pos is None:
                return decoded
            return self.predictor(decoded)

        if self.fc is None:
            return latent
        tokens = latent.reshape(B, -1, latent.shape[-1])
        if self.tuning_mode == "lp":
            tokens = tokens.mean(dim=1)
        return self.fc(tokens)
