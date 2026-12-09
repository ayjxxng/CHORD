"""Mask sampling for masked latent prediction."""

import torch


def random_mask(n_rows, length, ratio, device):
    """Uniformly sample ``ratio`` of the positions in each row."""
    n_keep = int(length * (1 - ratio))
    order = torch.argsort(torch.rand(n_rows, length, device=device), dim=1)
    restore = torch.argsort(order, dim=1)
    mask = torch.ones(n_rows, length, device=device)
    mask[:, :n_keep] = 0
    return torch.gather(mask, 1, restore).to(torch.bool)


def spatial_multiblock_mask(coords, channel_mask, length, num_blocks=4,
                            channel_frac=(0.39, 0.845), time_frac=(0.325, 0.715)):
    """Union of spatio-temporal blocks on the (channel, patch) grid.

    Each block covers the ``k`` electrodes nearest to a random seed electrode
    (``k`` a fraction of the recording's channel count, drawn from
    ``channel_frac``) over a contiguous span of patches (a fraction of
    ``length``, drawn from ``time_frac``). Grouping electrodes by 3-D distance
    rather than by storage order makes the blocks independent of how a dataset
    lists its channels, and the fractional block size keeps their granularity
    comparable across montages of different density.

    Args:
        coords: ``(B, C, 3)`` electrode coordinates.
        channel_mask: ``(B, C)`` bool, ``True`` for real channels, or None.
        length: number of patches ``L``.

    Returns:
        ``(B, C, L)`` bool, ``True`` at masked positions.
    """
    B, C, _ = coords.shape
    device = coords.device
    mask = torch.zeros(B, C, length, dtype=torch.bool, device=device)
    if channel_mask is None:
        valid = torch.ones(B, C, dtype=torch.bool, device=device)
    else:
        valid = channel_mask.to(device=device, dtype=torch.bool)
    # Padded slots are never among a seed's neighbours.
    dist = torch.cdist(coords.float(), coords.float()).masked_fill(
        ~valid.unsqueeze(1), float("inf")
    )
    n_valid = valid.sum(dim=1)
    for b in range(B):
        nv = int(n_valid[b].item())
        if nv == 0:
            continue
        valid_idx = valid[b].nonzero(as_tuple=False).squeeze(-1)
        for _ in range(num_blocks):
            r = channel_frac[0] + torch.rand(1).item() * (channel_frac[1] - channel_frac[0])
            t = time_frac[0] + torch.rand(1).item() * (time_frac[1] - time_frac[0])
            k = max(1, min(nv, int(round(nv * r))))
            w = max(1, int(round(length * t)))
            seed = valid_idx[torch.randint(0, valid_idx.numel(), (1,)).item()].item()
            nearest = torch.topk(dist[b, seed], k, largest=False).indices
            start = torch.randint(0, max(1, length - w + 1), (1,)).item()
            mask[b, nearest, start:start + w] = True
    return mask
