"""Reducer for the Newton-linearized scan over the CLC recurrence.

A Newton step on the trajectory reduces to the linear prefix recurrence

    dH_t = J_t dH_{t-1} + r_t,

whose per-step transition is the CLC Jacobian ``J_t = D_t + U_t V_t^T``: a
diagonal channel transition plus a rank-``N`` correction routed through the
shared core, regardless of the channel count ``Q``. This module solves that
recurrence for the whole sequence at once with a pairwise up-sweep followed by
a down-sweep.

The up-sweep composes adjacent segment maps while *keeping the diagonal-plus-
low-rank structure*: composing two DPLR maps of ranks ``r_1`` and ``r_2`` yields
a DPLR map of rank ``r_1 + r_2``. An operator is materialized as a dense
``QN x QN`` matrix only once its accumulated rank would reach ``QN`` (where the
dense form is no larger). Lower levels remain factored, while higher levels use
the dense representation after rank saturation, where fewer nodes remain.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


def _padded_length(length: int) -> int:
    return 1 << (length - 1).bit_length()


# --------------------------------------------------------------------------- #
# Diagonal affine scan -- used to seed the Newton iteration with the uncoupled
# (core-free) per-channel recurrence h_t = a_t * h_{t-1} + b_t, h_{-1} = 0.
# --------------------------------------------------------------------------- #
def diagonal_affine_scan(
    multiplier: torch.Tensor, addend: torch.Tensor
) -> torch.Tensor:
    """Solve ``h_t = multiplier_t * h_{t-1} + addend_t`` (``h_{-1}=0``).

    Both tensors have shape ``[..., T, H]``. Adjacent affine maps ``(a, b)``
    compose as ``(a2, b2) o (a1, b1) = (a2 a1, a2 b1 + b2)``; the work-efficient
    up-/down-sweep evaluates the whole prefix in parallel.
    """
    if multiplier.shape != addend.shape:
        raise ValueError("multiplier and addend must have the same shape")

    original_length = addend.shape[-2]
    padded_length = _padded_length(original_length)
    padding = padded_length - original_length

    transition = multiplier
    forcing = addend
    if padding:
        prefix = addend.shape[:-2]
        hidden_dim = addend.shape[-1]
        transition = torch.cat(
            (
                transition,
                torch.ones(
                    *prefix, padding, hidden_dim,
                    device=addend.device, dtype=addend.dtype,
                ),
            ),
            dim=-2,
        )
        forcing = torch.cat(
            (
                forcing,
                torch.zeros(
                    *prefix, padding, hidden_dim,
                    device=addend.device, dtype=addend.dtype,
                ),
            ),
            dim=-2,
        )

    levels = [(transition, forcing)]
    while forcing.shape[-2] > 1:
        before_transition = transition[..., 0::2, :]
        after_transition = transition[..., 1::2, :]
        before_forcing = forcing[..., 0::2, :]
        after_forcing = forcing[..., 1::2, :]
        forcing = after_transition * before_forcing + after_forcing
        transition = after_transition * before_transition
        levels.append((transition, forcing))

    incoming = torch.zeros_like(levels[-1][1])
    for child_transition, child_forcing in reversed(levels[:-1]):
        right_incoming = (
            child_transition[..., 0::2, :] * incoming + child_forcing[..., 0::2, :]
        )
        incoming = torch.stack((incoming, right_incoming), dim=-2).flatten(-3, -2)

    leaf_transition, leaf_forcing = levels[0]
    solution = leaf_transition * incoming + leaf_forcing
    return solution[..., :original_length, :]


# --------------------------------------------------------------------------- #
# Diagonal-plus-low-rank reducer (the Newton correction solve).
# --------------------------------------------------------------------------- #
@dataclass
class _Level:
    """A level of the segment-composition tree, batched over its nodes.

    Nodes are stored either in diagonal-plus-low-rank form (``diagonal``,
    ``left``, ``right``) or, once the rank would reach the hidden dimension,
    as dense ``[..., H, H]`` matrices (``dense``). ``forcing`` is the segment
    offset vector for every node.
    """

    forcing: torch.Tensor
    diagonal: Optional[torch.Tensor] = None
    left: Optional[torch.Tensor] = None
    right: Optional[torch.Tensor] = None
    dense: Optional[torch.Tensor] = None

    @property
    def is_dense(self) -> bool:
        return self.dense is not None

    @property
    def rank(self) -> int:
        return self.dense.shape[-1] if self.is_dense else self.left.shape[-1]


def _validate(jac_tuple, rhs: torch.Tensor) -> None:
    if len(jac_tuple) != 3:
        raise ValueError("jac_tuple must be (diagonal, left, right)")
    diagonal, left, right = jac_tuple
    if rhs.ndim < 2:
        raise ValueError("rhs must have shape [..., T, H]")
    if diagonal.shape != rhs.shape:
        raise ValueError(
            f"diagonal shape {diagonal.shape} must match rhs shape {rhs.shape}"
        )
    prefix = rhs.shape[:-1]
    if left.shape[:-2] != prefix or right.shape[:-2] != prefix:
        raise ValueError("left/right must have shape [..., T, H, R]")
    if left.shape[-2] != rhs.shape[-1] or right.shape[-2] != rhs.shape[-1]:
        raise ValueError("left/right hidden dimension must match rhs")
    if left.shape[-1] != right.shape[-1]:
        raise ValueError("left and right ranks must match")
    if rhs.shape[-2] < 1:
        raise ValueError("sequence length must be positive")


def _apply_level(level: _Level, vector: torch.Tensor) -> torch.Tensor:
    """Apply every node's operator to the matching ``vector`` node."""
    if level.is_dense:
        return torch.matmul(level.dense, vector.unsqueeze(-1)).squeeze(-1)
    projected = torch.matmul(
        level.right.transpose(-1, -2), vector.unsqueeze(-1)
    ).squeeze(-1)
    return level.diagonal * vector + torch.matmul(
        level.left, projected.unsqueeze(-1)
    ).squeeze(-1)


def _pad_leaf_level(
    diagonal: torch.Tensor,
    left: torch.Tensor,
    right: torch.Tensor,
    rhs: torch.Tensor,
) -> tuple[_Level, int]:
    """Build the leaf level, padding to a power of two with identity maps."""
    length = rhs.shape[-2]
    padded_length = _padded_length(length)
    padding = padded_length - length
    if padding == 0:
        return _Level(diagonal=diagonal, left=left, right=right, forcing=rhs), length

    prefix = rhs.shape[:-2]
    hidden_dim = rhs.shape[-1]
    rank = left.shape[-1]
    diagonal_pad = torch.ones(
        *prefix, padding, hidden_dim, device=rhs.device, dtype=rhs.dtype
    )
    factor_pad = torch.zeros(
        *prefix, padding, hidden_dim, rank, device=rhs.device, dtype=rhs.dtype
    )
    rhs_pad = torch.zeros(
        *prefix, padding, hidden_dim, device=rhs.device, dtype=rhs.dtype
    )
    return _Level(
        diagonal=torch.cat((diagonal, diagonal_pad), dim=-2),
        left=torch.cat((left, factor_pad), dim=-3),
        right=torch.cat((right, factor_pad), dim=-3),
        forcing=torch.cat((rhs, rhs_pad), dim=-2),
    ), length


def _compose_level(children: _Level, dense_rank_threshold: int) -> _Level:
    """Compose adjacent (even, odd) child maps into their parent maps.

    ``(D2 + U2 V2^T)(D1 + U1 V1^T)`` stays diagonal-plus-low-rank with the
    factors concatenated; it is densified once the doubled rank reaches the
    threshold.
    """
    before_forcing = children.forcing[..., 0::2, :]
    after_forcing = children.forcing[..., 1::2, :]

    if children.is_dense:
        before_dense = children.dense[..., 0::2, :, :]
        after_dense = children.dense[..., 1::2, :, :]
        forcing = (
            torch.matmul(after_dense, before_forcing.unsqueeze(-1)).squeeze(-1)
            + after_forcing
        )
        return _Level(dense=torch.matmul(after_dense, before_dense), forcing=forcing)

    before_diagonal = children.diagonal[..., 0::2, :]
    after_diagonal = children.diagonal[..., 1::2, :]
    before_left = children.left[..., 0::2, :, :]
    after_left = children.left[..., 1::2, :, :]
    before_right = children.right[..., 0::2, :, :]
    after_right = children.right[..., 1::2, :, :]

    forcing = (
        after_diagonal * before_forcing
        + torch.matmul(
            after_left,
            torch.matmul(after_right.transpose(-1, -2), before_forcing.unsqueeze(-1)),
        ).squeeze(-1)
        + after_forcing
    )

    output_rank = 2 * children.rank
    if output_rank >= dense_rank_threshold:
        before_dense = torch.diag_embed(before_diagonal) + torch.matmul(
            before_left, before_right.transpose(-1, -2)
        )
        after_dense = torch.diag_embed(after_diagonal) + torch.matmul(
            after_left, after_right.transpose(-1, -2)
        )
        return _Level(dense=torch.matmul(after_dense, before_dense), forcing=forcing)

    cross = torch.matmul(after_right.transpose(-1, -2), before_left)
    diagonal = after_diagonal * before_diagonal
    left = torch.cat(
        (after_diagonal.unsqueeze(-1) * before_left, after_left), dim=-1
    )
    second_right = before_diagonal.unsqueeze(-1) * after_right + torch.matmul(
        before_right, cross.transpose(-1, -2)
    )
    right = torch.cat((before_right, second_right), dim=-1)
    return _Level(diagonal=diagonal, left=left, right=right, forcing=forcing)


def _reduce(jac_tuple, rhs: torch.Tensor) -> torch.Tensor:
    _validate(jac_tuple, rhs)
    diagonal, left, right = jac_tuple
    hidden_dim = rhs.shape[-1]
    threshold = hidden_dim  # densify only where the low-rank form is no smaller

    # The solver is given the negated recurrence Jacobian A_t = -J_t. Negating a
    # DPLR matrix preserves rank: -(D + U V^T) = (-D) + (-U) V^T.
    leaf_level, original_length = _pad_leaf_level(-diagonal, -left, right, rhs)

    levels = [leaf_level]
    current = leaf_level
    while current.forcing.shape[-2] > 1:
        current = _compose_level(current, threshold)
        levels.append(current)

    # Down-sweep: propagate the boundary vector to every leaf.
    incoming = torch.zeros_like(levels[-1].forcing)
    for child_level in reversed(levels[:-1]):
        left_level = _Level(
            diagonal=None if child_level.is_dense else child_level.diagonal[..., 0::2, :],
            left=None if child_level.is_dense else child_level.left[..., 0::2, :, :],
            right=None if child_level.is_dense else child_level.right[..., 0::2, :, :],
            dense=child_level.dense[..., 0::2, :, :] if child_level.is_dense else None,
            forcing=child_level.forcing[..., 0::2, :],
        )
        right_incoming = _apply_level(left_level, incoming) + left_level.forcing
        incoming = torch.stack((incoming, right_incoming), dim=-2).flatten(-3, -2)

    solution = _apply_level(leaf_level, incoming) + leaf_level.forcing
    return solution[..., :original_length, :]


def newton_scan_reduce(jac_tuple, rhs: torch.Tensor) -> torch.Tensor:
    """Solve the Newton prefix recurrence for a diagonal-plus-low-rank transition.

    Args:
        jac_tuple: ``(D, U, V)`` with shapes ``[..., T, H]``, ``[..., T, H, R]``,
            ``[..., T, H, R]``, giving the negated per-step Jacobian ``D + U V^T``.
        rhs: residual forcing of shape ``[..., T, H]``.

    Returns:
        The solved increments, shape ``[..., T, H]``.
    """
    if not rhs.is_cuda:
        return _reduce(jac_tuple, rhs)

    output_dtype = rhs.dtype
    with torch.amp.autocast(device_type="cuda", enabled=False):
        output = _reduce(
            tuple(component.float() for component in jac_tuple), rhs.float()
        )
    return output.to(output_dtype)
