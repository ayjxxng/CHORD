"""Training utilities: presets, schedules, distributed setup, checkpoint I/O."""

import argparse
import glob
import logging
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist


# --------------------------------------------------------------------------- #
# argparse helpers
# --------------------------------------------------------------------------- #
def str2bool(v):
    if isinstance(v, bool):
        return v
    s = str(v).lower()
    if s in ("yes", "true", "t", "y", "1"):
        return True
    if s in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError("boolean value expected")


# --------------------------------------------------------------------------- #
# Model size presets
# --------------------------------------------------------------------------- #
SIZE_PRESETS = {
    "base": dict(
        num_layers=8, embed_dim=64, expand=4, rank=4, num_queries=4,
        sa_layers=3, decoder_n_layers=1, decoder_n_heads=4,
        predictor_hidden_mult=4,
    ),
    "large": dict(
        num_layers=10, embed_dim=96, expand=4, rank=8, num_queries=6,
        sa_layers=3, decoder_n_layers=1, decoder_n_heads=6,
        predictor_hidden_mult=4,
    ),
}

SIZE_PRESET_KEYS = tuple(SIZE_PRESETS["base"].keys())


def apply_size_preset(args, size):
    """Fill unset size arguments from the named preset; explicit values win."""
    if size not in SIZE_PRESETS:
        raise ValueError(f"unknown size '{size}'; available: {list(SIZE_PRESETS)}")
    preset = SIZE_PRESETS[size]
    for key in SIZE_PRESET_KEYS:
        if getattr(args, key, None) is None:
            setattr(args, key, preset[key])
    return preset


# --------------------------------------------------------------------------- #
# Distributed setup
# --------------------------------------------------------------------------- #
def setup_distributed(seed=42):
    """Initialize distributed training when launched by torchrun; seed per rank."""
    distributed = int(os.environ.get("RANK", -1)) != -1
    if distributed:
        dist.init_process_group(backend="nccl")
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
    else:
        rank = local_rank = 0
        world_size = 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seed = seed + rank
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = True

    return device, rank == 0, rank, local_rank, world_size, distributed


def reduce_mean(value, world_size):
    if world_size <= 1:
        return value
    t = torch.tensor(value, device=torch.cuda.current_device())
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return (t / world_size).item()


# --------------------------------------------------------------------------- #
# Schedules and gradients
# --------------------------------------------------------------------------- #
def cosine_scheduler(base_value, final_value, epochs, niter_per_ep,
                     warmup_epochs=0, start_warmup_value=0.0):
    """Linear warmup followed by cosine decay, as a per-iteration array."""
    warmup_iters = warmup_epochs * niter_per_ep
    warmup = (
        np.linspace(start_warmup_value, base_value, warmup_iters)
        if warmup_iters > 0
        else np.array([])
    )
    iters = np.arange(epochs * niter_per_ep - warmup_iters)
    decay = np.array([
        final_value + 0.5 * (base_value - final_value) * (1 + math.cos(math.pi * i / len(iters)))
        for i in iters
    ])
    schedule = np.concatenate((warmup, decay))
    assert len(schedule) == epochs * niter_per_ep
    return schedule


def linear_scheduler(base_value, final_value, epochs, niter_per_ep):
    """Linear ramp from ``base_value`` to ``final_value``, as a per-iteration array."""
    return np.linspace(base_value, final_value, epochs * niter_per_ep)


def get_grad_norm(parameters, norm_type=2.0):
    parameters = [p for p in parameters if p.grad is not None]
    if not parameters:
        return 0.0
    total = sum(p.grad.data.norm(norm_type).item() ** norm_type for p in parameters)
    return total ** (1.0 / norm_type)


class LossScaler:
    """Mixed-precision loss scaler that also reports the pre-clip gradient norm."""

    def __init__(self, enabled=True):
        self._scaler = torch.amp.GradScaler("cuda", enabled=enabled)

    def __call__(self, loss, optimizer, parameters, clip_grad=None, update_grad=True):
        self._scaler.scale(loss).backward()
        if not update_grad:
            return None
        self._scaler.unscale_(optimizer)
        if clip_grad is not None and clip_grad > 0:
            norm = torch.nn.utils.clip_grad_norm_(parameters, clip_grad).item()
        else:
            norm = get_grad_norm(parameters)
        self._scaler.step(optimizer)
        self._scaler.update()
        return norm

    def state_dict(self):
        return self._scaler.state_dict()

    def load_state_dict(self, state):
        self._scaler.load_state_dict(state)


@torch.no_grad()
def update_ema_teacher(student, teacher, momentum):
    """teacher <- momentum * teacher + (1 - momentum) * student."""
    for p_s, p_t in zip(student.parameters(), teacher.parameters()):
        p_t.data.mul_(momentum).add_(p_s.data, alpha=1 - momentum)


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
def setup_logging(output_dir, filename="train.log"):
    os.makedirs(output_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.FileHandler(os.path.join(output_dir, filename)),
            logging.StreamHandler(sys.stdout),
        ],
        force=True,
    )


def write_config(output_dir, args, extra=None):
    with open(os.path.join(output_dir, "config.txt"), "w") as f:
        for k, v in sorted(vars(args).items()):
            f.write(f"{k}: {v}\n")
        for k, v in (extra or {}).items():
            f.write(f"{k}: {v}\n")


# --------------------------------------------------------------------------- #
# Checkpoints
# --------------------------------------------------------------------------- #
def _latest_checkpoint(output_dir):
    latest = Path(output_dir) / "checkpoint.pth"
    if latest.exists():
        return str(latest)
    candidates = glob.glob(str(Path(output_dir) / "checkpoint-*.pth"))
    if candidates:
        return max(candidates, key=lambda p: int(p.split("-")[-1].split(".")[0]))
    return None


def save_checkpoint(args, epoch, model, optimizer, is_best=False):
    """Save the rolling checkpoint, plus a copy when validation improved."""
    if int(os.environ.get("RANK", 0)) != 0:
        return
    output_dir = Path(args.output_dir)
    state = {
        "epoch": epoch,
        "model": (model.module if hasattr(model, "module") else model).state_dict(),
        "optimizer": optimizer.state_dict(),
        "args": vars(args),
    }
    if args.save_ckpt_freq and (epoch + 1) % args.save_ckpt_freq == 0:
        torch.save(state, output_dir / f"checkpoint-{epoch}.pth")
    torch.save(state, output_dir / "checkpoint.pth")
    if is_best:
        torch.save(state, output_dir / "best_model.pth")


def auto_load_checkpoint(args, model, optimizer):
    resume = args.resume or (_latest_checkpoint(args.output_dir) if args.auto_resume else None)
    if not resume or not os.path.exists(resume):
        return False
    logging.info(f"[resume] {resume}")
    ckpt = torch.load(resume, map_location="cpu", weights_only=False)
    (model.module if hasattr(model, "module") else model).load_state_dict(ckpt["model"])
    if ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    args.start_epoch = ckpt["epoch"] + 1
    logging.info(f"[resume] continuing from epoch {ckpt['epoch']}")
    return True


def save_pretrain_checkpoint(args, epoch, student, teacher, optimizer, scaler):
    if int(os.environ.get("RANK", 0)) != 0:
        return
    output_dir = Path(args.output_dir)
    state = {
        "epoch": epoch,
        "model": (student.module if hasattr(student, "module") else student).state_dict(),
        "teacher": (teacher.module if hasattr(teacher, "module") else teacher).state_dict(),
        "optimizer": optimizer.state_dict(),
        "loss_scaler": scaler.state_dict() if scaler is not None else None,
        "args": vars(args),
    }
    if args.save_ckpt_freq and (epoch + 1) % args.save_ckpt_freq == 0:
        torch.save(state, output_dir / f"checkpoint-{epoch}.pth")
    torch.save(state, output_dir / "checkpoint.pth")


def auto_load_pretrain_checkpoint(args, student, teacher, optimizer, scaler):
    resume = args.resume or (_latest_checkpoint(args.output_dir) if args.auto_resume else None)
    if not resume or not os.path.exists(resume):
        return -1
    logging.info(f"[resume] {resume}")
    ckpt = torch.load(resume, map_location="cpu", weights_only=False)
    (student.module if hasattr(student, "module") else student).load_state_dict(ckpt["model"])
    teacher_state = ckpt.get("teacher") or ckpt["model"]
    (teacher.module if hasattr(teacher, "module") else teacher).load_state_dict(teacher_state)
    optimizer.load_state_dict(ckpt["optimizer"])
    if scaler is not None and ckpt.get("loss_scaler") is not None:
        scaler.load_state_dict(ckpt["loss_scaler"])
    logging.info(f"[resume] continuing from epoch {ckpt['epoch']}")
    return ckpt["epoch"]
