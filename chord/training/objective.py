"""Masked latent prediction objective: teacher-target normalization and the loss."""

import torch
import torch.nn.functional as F

_TARGET_EPS = 1e-4


def standardize_tokens(target):
    """Standardize each token's features so the loss is scale-free."""
    t64 = target.double()
    return (
        (t64 - t64.mean(dim=-1, keepdim=True))
        / (t64.std(dim=-1, keepdim=True) + _TARGET_EPS)
    ).float()


class ChannelIdentityCenter:
    """Per-electrode running mean of the target, subtracted before standardization.

    An exponential moving average of the target is kept for each channel name
    and removed from that channel's tokens, in the spirit of DINO's teacher
    centering (Caron et al. 2021) applied per electrode.
    Channels without a name index (``< 0``) are left as they are. The center is
    a training-time buffer, not a model parameter.
    """

    def __init__(self, num_names, dim, momentum=0.9, device=None):
        self.center = torch.zeros(num_names, dim, device=device, dtype=torch.float64)
        self.seen = torch.zeros(num_names, dtype=torch.bool, device=device)
        self.m = float(momentum)

    @torch.no_grad()
    def __call__(self, target, names, channel_mask):
        """
        Args:
            target: ``(B, C, L, D)`` decoded teacher output.
            names: ``(B, C)`` channel-name indices.
            channel_mask: ``(B, C)`` bool, ``True`` for real channels, or None.
        """
        B, C, L, D = target.shape
        t = target.double()
        names = names[:, :C].long().to(t.device)
        valid = names >= 0
        if channel_mask is not None:
            valid &= channel_mask[:, :C].to(device=t.device, dtype=torch.bool)
        idx = names.clamp_min(0)[:, :, None].expand(B, C, L).reshape(-1)
        w = valid[:, :, None].expand(B, C, L).reshape(-1).double()
        sums = torch.zeros_like(self.center).index_add_(0, idx, t.reshape(-1, D) * w[:, None])
        counts = torch.zeros(
            self.center.shape[0], device=t.device, dtype=torch.float64
        ).index_add_(0, idx, w)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(sums)
            torch.distributed.all_reduce(counts)
        present = counts > 0
        batch_mean = sums[present] / counts[present, None]
        self.center[present] = torch.where(
            self.seen[present, None],
            self.m * self.center[present] + (1 - self.m) * batch_mean,
            batch_mean,
        )
        self.seen |= present
        sub = self.center[names.clamp_min(0)] * valid[..., None].double()
        return (t - sub[:, :, None, :]).float()


def masked_smooth_l1(pred, target, mask, beta=1.0):
    """Smooth-L1 restricted to the masked (channel, patch) positions.

    Args:
        pred, target: ``(B, C, L, D)`` in fp32.
        mask: ``(B, C, L)`` bool, ``True`` where the loss applies.
        beta: Smooth-L1 transition point.
    """
    if mask is None or mask.sum() == 0:
        return F.smooth_l1_loss(pred, target, beta=beta)

    keep = mask.unsqueeze(-1)
    pred = pred.masked_fill(~keep, 0.0)
    target = target.masked_fill(~keep, 0.0)

    abs_diff = (pred - target).abs()
    elem = torch.where(
        abs_diff < beta, 0.5 * abs_diff * abs_diff / beta, abs_diff - 0.5 * beta
    )
    weight = keep.float()
    return (elem * weight).sum() / (weight.sum() * pred.shape[-1] + 1e-8)
