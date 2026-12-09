"""CHORD-SSM: a selective state-space recurrence with cross-channel coupling.

Each latent channel ``q`` carries its own state ``h_q`` and evolves under a
stable diagonal transition. The Cross-Channel Low-Rank Coupling (CLC) couples
those states: the channel states are aggregated by a learned softmax into a
single ``N``-dimensional shared core, the core is transformed, and the result
is injected back into every channel.

Because the channels interact only through the shared core, the per-step
transition Jacobian separates into a diagonal transition
plus a correction induced by the core,

    J_t = D_t + U_t V_t^T,

whose correction has rank at most ``N`` regardless of the channel count. The
Newton-linearized scan exploits this structure to evaluate the coupled
recurrence in parallel over time.
"""

import math
import typing as typ
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from pararnn.rnn_cell.rnn_cell import BaseRNNCell
from pararnn.rnn_cell.rnn_cell_impl import RNNCellImpl
from pararnn.rnn_cell.rnn_cell_utils import Config, SystemParameters

from chord.model.ssm.clc_scan import diagonal_affine_scan, newton_scan_reduce

T = typ.TypeVar("T")

_CORE_EPS = 1e-6


@dataclass(frozen=True)
class CHORDSSMTrait:
    pass


@dataclass
class CHORDSSMConfig(Config[CHORDSSMTrait]):
    state_dim: int = 0
    input_dim: int = 0
    mode: str = "parallel"

    d_model: int = 64
    expand_factor: int = 2
    d_state: int = 16
    d_conv: int = 4
    dt_rank: typ.Union[int, str] = "auto"

    n_channels: int = 24
    r: typ.Union[int, bool, None] = 4  # Low-rank factorization of B and C.

    base_std: float = 0.02
    bias: bool = False
    conv_bias: bool = True

    def __post_init__(self):
        self.d_inner = self.expand_factor * self.d_model
        if self.dt_rank == "auto":
            self.dt_rank = math.ceil(self.d_model / 16)

        if self.r:
            self.B_left_size = self.d_state * self.r
            self.B_right_size = self.d_inner * self.r
            self.C_left_size = self.d_inner * self.r
            self.C_right_size = self.d_state * self.r
        else:
            self.B_left_size = self.d_state * self.d_inner
            self.B_right_size = 0
            self.C_left_size = self.d_inner * self.d_state
            self.C_right_size = 0

        self.dt_feat_dim = (
            self.dt_rank
            + self.B_left_size
            + self.B_right_size
            + self.C_left_size
            + self.C_right_size
        )
        object.__setattr__(self, "input_dim", self.d_inner + self.dt_feat_dim)
        object.__setattr__(self, "state_dim", self.n_channels * self.d_state)


@dataclass
class CHORDSSMSystemParameters(SystemParameters[CHORDSSMTrait]):
    A_log: torch.Tensor       # (Q, N)
    D: torch.Tensor           # (Q,)
    dt_proj_w: torch.Tensor   # (Q, dt_rank)
    dt_proj_b: torch.Tensor   # (Q,)
    core_w_glu: torch.Tensor  # (N, 2N)
    core_b_glu: torch.Tensor  # (2N,)
    w_gate: torch.Tensor      # (N,)   aggregation-gate direction
    core_scale: torch.Tensor  # (1,)
    cfg_info: torch.Tensor    # [d_inner, r]

    def unpack(self):
        return (
            self.A_log, self.D, self.dt_proj_w, self.dt_proj_b,
            self.core_w_glu, self.core_b_glu, self.w_gate, self.core_scale,
            self.cfg_info,
        )

    @classmethod
    def repack(cls: T, pars: typ.Tuple[torch.Tensor, ...]) -> T:
        return cls(*pars)


def _build_params(m: nn.Module, cfg: CHORDSSMConfig):
    m._config = cfg
    m.in_proj = nn.Linear(cfg.d_model, 2 * cfg.d_inner, bias=cfg.bias)
    m.conv1d = nn.Conv1d(
        in_channels=cfg.d_inner, out_channels=cfg.d_inner,
        kernel_size=cfg.d_conv, bias=cfg.conv_bias,
        groups=cfg.d_inner, padding=cfg.d_conv - 1,
    )
    m.x_proj = nn.Linear(cfg.d_inner, cfg.dt_feat_dim, bias=False)
    m.dt_proj = nn.Linear(cfg.dt_rank, cfg.n_channels, bias=True)

    A = torch.arange(1, cfg.d_state + 1, dtype=torch.float32).repeat(cfg.n_channels, 1)
    m.A_log = nn.Parameter(torch.log(A))
    m.A_log._no_weight_decay = True

    m.D = nn.Parameter(torch.ones(cfg.n_channels))
    m.D._no_weight_decay = True

    m.out_proj = nn.Linear(cfg.d_inner, cfg.d_model, bias=cfg.bias)

    # CLC: shared-core transform, aggregation gate, and output scale.
    N = cfg.d_state
    m.core_w_glu = nn.Parameter(torch.randn(N, 2 * N) * cfg.base_std)
    m.core_b_glu = nn.Parameter(torch.zeros(2 * N))
    m.w_gate = nn.Parameter(torch.randn(N) * cfg.base_std)
    m.core_scale = nn.Parameter(torch.ones(1))


def _get_sp(m: nn.Module) -> CHORDSSMSystemParameters:
    return CHORDSSMSystemParameters(
        A_log=m.A_log, D=m.D,
        dt_proj_w=m.dt_proj.weight, dt_proj_b=m.dt_proj.bias,
        core_w_glu=m.core_w_glu, core_b_glu=m.core_b_glu,
        w_gate=m.w_gate, core_scale=m.core_scale,
        cfg_info=torch.tensor(
            [m._config.d_inner, m._config.r if m._config.r else 0],
            dtype=torch.long, device=m.A_log.device,
        ),
    )


def _unpack_input(packed_input, dt_proj_w, A_log, cfg_info):
    """Split the packed per-channel token into x, dt features, and B/C factors."""
    Q, N = A_log.shape
    dt_rank = dt_proj_w.shape[1]
    ED = cfg_info[0].item()
    r = cfg_info[1].item()

    packed = packed_input.view(*packed_input.shape[:-1], Q, -1)
    x_b = packed[..., :ED]
    rem = packed[..., ED:]

    if r > 0:
        delta_r, Bl, Br, Cl, Cr = torch.split(
            rem, [dt_rank, N * r, ED * r, ED * r, N * r], dim=-1
        )
        Bl = Bl.view(*Bl.shape[:-1], N, r)
        Br = Br.view(*Br.shape[:-1], ED, r)
        Cl = Cl.view(*Cl.shape[:-1], ED, r)
        Cr = Cr.view(*Cr.shape[:-1], N, r)
        return x_b, delta_r, Bl, Br, Cl, Cr

    delta_r, B_full, C_full = torch.split(rem, [dt_rank, N * ED, ED * N], dim=-1)
    Bl = B_full.view(*B_full.shape[:-1], N, ED)
    Cl = C_full.view(*C_full.shape[:-1], ED, N)
    return x_b, delta_r, Bl, None, Cl, None


def _delta_and_input_drive(packed_input, dt_proj_w, dt_proj_b, A_log, cfg_info):
    """Return the discretization step Δ and the input drive B·x, per channel."""
    x_b, delta_r, Bl, Br, _, _ = _unpack_input(packed_input, dt_proj_w, A_log, cfg_info)
    delta = torch.einsum("...cd,cd->...c", delta_r, dt_proj_w) + dt_proj_b
    delta = F.softplus(delta).unsqueeze(-1)
    if Br is not None:
        Br_x = torch.einsum("...cer,...ce->...cr", Br, x_b)
        BX = torch.einsum("...cnr,...cr->...cn", Bl, Br_x)
    else:
        BX = torch.einsum("...cne,...ce->...cn", Bl, x_b)
    return delta, BX


def _shared_core(h_channels, w_gate, w_glu, b_glu, core_scale):
    """Aggregate channel states into the shared core and transform it.

    Returns ``(core_out, core_in, agg_w)`` where ``core_in`` is the softmax-weighted
    aggregate and ``core_out`` is the injected update.
    """
    scores = torch.einsum("...cn,n->...c", h_channels, w_gate)
    agg_w = F.softmax(scores, dim=-1)
    core_in = torch.einsum("...cn,...c->...n", h_channels, agg_w)

    core_scaled = core_in / (core_in.norm(dim=-1, keepdim=True) + _CORE_EPS) * core_scale
    glu_proj = torch.einsum("...n,nm->...m", core_scaled, w_glu) + b_glu
    core_out = torch.tanh(F.glu(glu_proj, dim=-1))
    return core_out, core_in, agg_w


def _recurrence_step(packed_input, h, system_parameters):
    """One CLC step: diagonal channel transition + input drive + core injection."""
    (A_log, _, dt_proj_w, dt_proj_b,
     w_glu, b_glu, w_gate, core_scale, cfg_info) = system_parameters.unpack()

    Q, N = A_log.shape
    prefix = h.shape[:-1]

    delta, BX = _delta_and_input_drive(
        packed_input, dt_proj_w, dt_proj_b, A_log, cfg_info
    )

    # Exponential-Euler discretization used by the released Mamba-1/-2 implementations:
    # exponentiate the homogeneous transition and apply right-endpoint Euler updates to
    # the input and CLC coupling drives. See Lahoti et al., Mamba-3, Sec. 3.1.1
    # (arXiv:2603.15569) and state-spaces/mamba, ops/selective_scan_interface.py.
    deltaA = torch.exp(delta * -torch.exp(A_log.float()))

    h_channels = h.view(*prefix, Q, N)
    core_out, _, _ = _shared_core(h_channels, w_gate, w_glu, b_glu, core_scale)

    h_next = deltaA * h_channels + delta * BX + core_out.unsqueeze(-2) * delta
    return h_next.flatten(-2).to(dtype=h.dtype)


def _jacobian_factors(impl_cls, h_sol, x, system_parameters):
    """Factors of J_t = D_t + U_t V_t^T.

    ``D`` is the per-channel diagonal transition; ``U`` is the derivative of the
    injection with respect to the core; ``V^T`` is the derivative of the core
    with respect to the stacked channel states.
    """
    (A_log, _, dt_proj_w, dt_proj_b,
     w_glu, b_glu, w_gate, core_scale, cfg_info) = system_parameters.unpack()
    _, delta_r, *_ = _unpack_input(x, dt_proj_w, A_log, cfg_info)

    Q, N = A_log.shape

    delta = torch.einsum("...cd,cd->...c", delta_r, dt_proj_w) + dt_proj_b
    delta = F.softplus(delta).unsqueeze(-1)
    D_diag = torch.exp(delta * -torch.exp(A_log.float()))

    h_prev = impl_cls._roll_state(h_sol).view(*h_sol.shape[:-1], Q, N)
    scores = torch.einsum("...cn,n->...c", h_prev, w_gate)
    agg_w = F.softmax(scores, dim=-1)
    core_in = torch.einsum("...cn,...c->...n", h_prev, agg_w)

    core_norm = core_in.norm(dim=-1, keepdim=True)
    core_scaled = core_in / (core_norm + _CORE_EPS) * core_scale.detach()

    # Derivative of the gated core transform.
    z = torch.einsum("...n,nm->...m", core_scaled, w_glu) + b_glu
    z1, z2 = z.split(N, dim=-1)
    sig_z2 = torch.sigmoid(z2)
    J_core = (
        sig_z2.unsqueeze(-1) * w_glu[:, :N].T
        + (z1 * sig_z2 * (1.0 - sig_z2)).unsqueeze(-1) * w_glu[:, N:].T
    )
    J_core = J_core * (1.0 - torch.tanh(z1 * sig_z2) ** 2).unsqueeze(-1)

    # Derivative of the L2 normalization applied to the core.
    I_N = torch.eye(N, device=J_core.device, dtype=J_core.dtype)
    denom = core_norm + _CORE_EPS
    radial = torch.einsum("...i,...j->...ij", core_in, core_in)
    radial = radial / (core_norm.clamp_min(_CORE_EPS) * denom * denom).unsqueeze(-1)
    norm_jac = core_scale.detach() * ((1.0 / denom).unsqueeze(-1) * I_N - radial)
    J_core = torch.matmul(J_core, norm_jac)

    U_blocks = delta.unsqueeze(-1) * J_core.unsqueeze(-3)

    # Softmax aggregation derivative.
    h_diff = h_prev - core_in.unsqueeze(-2)
    outer = torch.einsum("...ci,n->...cni", h_diff, w_gate)
    V_blocks = agg_w.unsqueeze(-1).unsqueeze(-1) * (I_N + outer)
    V_blocks = V_blocks.expand_as(U_blocks)

    return D_diag, U_blocks, V_blocks


def _cell_forward(m: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Gated CHORD-Mamba branch: project, depthwise-convolve, scan, gate, project."""
    B, Q, L, _ = x.shape
    cfg = m._config

    xz = m.in_proj(x)
    x_b, z_b = xz.chunk(2, dim=-1)

    x_b = x_b.transpose(-2, -1)
    B_b, Q_b, ED_b, L_b = x_b.shape
    x_conv = m.conv1d(x_b.reshape(B_b * Q_b, ED_b, L_b))[:, :, :L]
    x_b = F.silu(x_conv.reshape(B_b, Q_b, ED_b, L_b).transpose(-2, -1))

    # Pack (B, Q, L, D) -> (B, L, Q*D); the solver scans along L.
    packed = torch.cat([x_b, m.x_proj(x_b)], dim=-1)
    packed = packed.transpose(1, 2).contiguous().view(B, L, -1)

    y_ssm = BaseRNNCell.forward(m, packed)
    y_ssm = y_ssm.view(B, L, Q, cfg.d_inner).transpose(1, 2).contiguous()

    return m.out_proj(y_ssm * F.silu(z_b))


class CHORDSSMImpl(RNNCellImpl[CHORDSSMSystemParameters]):
    """Recurrence, Jacobian factors, and readout for the CLC-coupled SSM."""

    @classmethod
    def recurrence_step(cls, packed_input, h, system_parameters):
        return _recurrence_step(packed_input, h, system_parameters)

    @classmethod
    def assemble_initial_guess(cls, x, state_dim, system_parameters):
        """Construct the Newton initial iterate without the CLC term."""
        (A_log, _, dt_proj_w, dt_proj_b, *_,
         cfg_info) = system_parameters.unpack()
        in_dtype = x.dtype
        device_type = x.device.type
        with torch.amp.autocast(device_type=device_type, enabled=False):
            delta, BX = _delta_and_input_drive(
                x.float(), dt_proj_w.float(), dt_proj_b.float(),
                A_log.float(), cfg_info,
            )
            B_size, L = BX.shape[0], BX.shape[1]
            deltaA = torch.exp(delta * -torch.exp(A_log.float()))
            drive = delta * BX
            h = diagonal_affine_scan(
                deltaA.reshape(B_size, L, -1), drive.reshape(B_size, L, -1)
            )
        return h.to(in_dtype)

    @classmethod
    def compute_jacobians(cls, h_sol, x, system_parameters):
        D_diag, U_blocks, V_blocks = _jacobian_factors(cls, h_sol, x, system_parameters)
        Q, N = D_diag.shape[-2:]
        U = U_blocks.reshape(*D_diag.shape[:-2], Q * N, N)
        V = V_blocks.reshape(*D_diag.shape[:-2], Q * N, N)
        # The solver expects the negated recurrence Jacobian.
        return -D_diag.flatten(-2), -U, V

    @classmethod
    def compute_jacobians_bwd(cls, h, x, system_parameters):
        D, U, V = cls.compute_jacobians(h, x, system_parameters)
        D_b = torch.roll(torch.flip(D, dims=[-2]), shifts=1, dims=-2)
        U_b = torch.roll(torch.flip(U, dims=[-3]), shifts=1, dims=-3)
        V_b = torch.roll(torch.flip(V, dims=[-3]), shifts=1, dims=-3)
        D_b[..., 0, :] = 0
        U_b[..., 0, :, :] = 0
        V_b[..., 0, :, :] = 0
        return D_b, V_b, U_b

    @classmethod
    def post_process(cls, h, packed_input, system_parameters):
        """Read out y_t = C h_t + D x_t from the solved states."""
        unpacked = system_parameters.unpack()
        A_log, D, dt_proj_w = unpacked[0], unpacked[1], unpacked[2]
        cfg_info = unpacked[-1]

        Q, N = A_log.shape
        x_b, _, _, _, Cl, Cr = _unpack_input(packed_input, dt_proj_w, A_log, cfg_info)
        h_channels = h.view(*h.shape[:-1], Q, N)

        if Cr is not None:
            Cr_h = torch.einsum("...cnr,...cn->...cr", Cr, h_channels)
            y = torch.einsum("...cer,...cr->...ce", Cl, Cr_h)
        else:
            y = torch.einsum("...cen,...cn->...ce", Cl, h_channels)

        return (y + D.view(Q, 1) * x_b).flatten(-2)

    @classmethod
    def parallel_reduce(cls) -> typ.Callable:
        return newton_scan_reduce


class CHORDSSMCell(
    BaseRNNCell[CHORDSSMConfig, CHORDSSMSystemParameters, CHORDSSMImpl]
):
    def _specific_init(self, cfg: CHORDSSMConfig):
        _build_params(self, cfg)
        self._impl_cls = CHORDSSMImpl

    @property
    def _system_parameters(self):
        return _get_sp(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _cell_forward(self, x)

    @torch.no_grad()
    def reset_parameters(self):
        self.dt_proj.reset_parameters()
