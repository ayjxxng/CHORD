"""Masked latent prediction pretraining for CHORD.

Two recipes are available through ``--recipe``:

* ``v1``: random (channel, patch) masking; the target is the teacher's final
  block, decoded to the recording's channels and standardized per token.
* ``v2``: spatio-temporal block masking over neighbouring electrodes; the target
  averages all teacher blocks, is decoded by a deeper (4-layer) decoder, and has
  a per-electrode running mean removed before per-token standardization.

Both recipes share the encoder, data, optimizer and schedule, so downstream
models load either checkpoint the same way.
"""

import argparse
import logging
import math
import os
import sys
import time
from functools import partial

import pandas as pd
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from chord.conf.channels import NUM_CHANNEL_NAMES
from chord.conf.config import OUTPUT_ROOT, PRETRAIN_CORPORA
from chord.dataset.pretrain_data import PretrainDataset, collate_pretrain
from chord.model import CHORD
from chord.training.engine import (
    LossScaler,
    apply_size_preset,
    auto_load_pretrain_checkpoint,
    cosine_scheduler,
    linear_scheduler,
    reduce_mean,
    save_pretrain_checkpoint,
    setup_distributed,
    setup_logging,
    str2bool,
    update_ema_teacher,
    write_config,
)
from chord.training.masking import random_mask, spatial_multiblock_mask
from chord.training.objective import (
    ChannelIdentityCenter, masked_smooth_l1, standardize_tokens,
)


# Per-GPU batch size and gradient accumulation; on four GPUs both sizes train
# with a total batch of 2,048.
_BATCH_SIZE_BY_MODEL = {"base": 512, "large": 256}
_GRAD_ACCUM_BY_MODEL = {"base": 1, "large": 2}

# Settings each recipe fills in when they are not given on the command line.
# ``target_layers=0`` averages all blocks.
RECIPES = {
    "v1": dict(mask_mode="random", target_norm="token", target_layers=1,
               decoder_n_layers=1),
    "v2": dict(mask_mode="spatial_multiblock", target_norm="identity_center",
               target_layers=0, decoder_n_layers=4),
}


def get_args():
    p = argparse.ArgumentParser(description="CHORD masked latent prediction pretraining.")

    g = p.add_argument_group("run")
    g.add_argument("--output_root", default=str(OUTPUT_ROOT), type=str)
    g.add_argument("--output_dir", default=None, type=str,
                   help="run directory; defaults to a new timestamped folder under "
                        "--output_root. An existing run directory resumes from its "
                        "last checkpoint")
    g.add_argument("--exp_tag", default="", type=str)
    g.add_argument("--seed", default=42, type=int)
    g.add_argument("--num_workers", default=8, type=int)

    g = p.add_argument_group("data")
    g.add_argument("--data_root", default=None, type=str,
                   help="dataset root; defaults to $CHORD_DATA_ROOT")
    g.add_argument("--corpora", nargs="+", default=PRETRAIN_CORPORA,
                   help="pretraining corpora to read")
    g.add_argument("--window_size", default=6000, type=int,
                   help="window length in samples (30 s at 200 Hz)")
    g.add_argument("--stride", default=6000, type=int)
    g.add_argument("--patch_size", default=200, type=int)
    g.add_argument("--max_channels", default=64, type=int)
    g.add_argument("--clip_amp", default=15.0, type=float)

    g = p.add_argument_group("model")
    g.add_argument("-s", "--size", default="base", choices=["base", "large"])
    g.add_argument("--num_layers", default=None, type=int)
    g.add_argument("--embed_dim", default=None, type=int)
    g.add_argument("--expand", default=None, type=int)
    g.add_argument("--rank", default=None, type=int)
    g.add_argument("--num_queries", default=None, type=int)
    g.add_argument("--sa_layers", default=None, type=int)
    g.add_argument("--decoder_n_layers", default=None, type=int)
    g.add_argument("--decoder_n_heads", default=None, type=int)
    g.add_argument("--predictor_hidden_mult", default=None, type=int)

    g = p.add_argument_group("objective")
    g.add_argument("--recipe", default="v1", choices=sorted(RECIPES),
                   help="pretraining recipe; explicit objective flags override it")
    g.add_argument("--mask_mode", default=None, choices=["random", "spatial_multiblock"])
    g.add_argument("--mask_ratio", default=0.5, type=float,
                   help="fraction of (channel, patch) positions masked (random mode)")
    g.add_argument("--mask_blocks", default=4, type=int,
                   help="blocks per sample (spatial_multiblock mode)")
    g.add_argument("--block_channel_frac", default=[0.39, 0.845], type=float, nargs=2,
                   help="range of a block's electrode count, as a fraction of the channels")
    g.add_argument("--block_time_frac", default=[0.325, 0.715], type=float, nargs=2,
                   help="range of a block's length, as a fraction of the patches")
    g.add_argument("--target_norm", default=None, choices=["token", "identity_center"],
                   help="token: per-token standardization; identity_center: subtract a "
                        "per-electrode running mean first")
    g.add_argument("--target_layers", default=None, type=int,
                   help="number of final teacher blocks averaged into the target (0 = all)")
    g.add_argument("--ema_momentum", default=0.999, type=float)
    g.add_argument("--ema_momentum_end", default=1.0, type=float)
    g.add_argument("--specialization_loss_weight", default=10.0, type=float)

    g = p.add_argument_group("optimization")
    g.add_argument("--lr", default=1e-4, type=float)
    g.add_argument("--min_lr", default=1e-6, type=float)
    g.add_argument("-wd", "--weight_decay", default=5e-2, type=float)
    g.add_argument("--warmup_epochs", default=5, type=int)
    g.add_argument("--clip_grad", default=1.0, type=float)
    g.add_argument("--opt_betas", default=[0.9, 0.98], type=float, nargs=2)
    g.add_argument(
        "-b", "--batch_size", default=None, type=int,
        help="per-GPU batch size; defaults to 512 (base) or 256 (large)",
    )
    g.add_argument("-ep", "--epochs", default=50, type=int)
    g.add_argument("--grad_accum", default=None, type=int,
                   help="gradient accumulation steps; defaults to 1 (base) or 2 (large)")
    g.add_argument("--amp", default=True, type=str2bool)

    g = p.add_argument_group("checkpointing")
    g.add_argument("--save_ckpt_freq", default=5, type=int)
    g.add_argument("--resume", default=None, type=str)
    g.add_argument("--auto_resume", default=True, type=str2bool)
    g.add_argument("--start_epoch", default=0, type=int)

    return p.parse_args()


def apply_recipe(args):
    """Fill unset objective arguments from the chosen recipe; explicit values win."""
    for key, value in RECIPES[args.recipe].items():
        if getattr(args, key, None) is None:
            setattr(args, key, value)


def build_model(args, device, pretrain=True):
    return CHORD(
        num_classes=0,
        embed_dim=args.embed_dim,
        expand=args.expand,
        num_layers=args.num_layers,
        num_queries=args.num_queries,
        rank=args.rank,
        sa_layers=args.sa_layers,
        patch_size=args.patch_size,
        pretrain=pretrain,
        decoder_n_layers=args.decoder_n_layers,
        decoder_n_heads=args.decoder_n_heads,
        predictor_hidden_mult=args.predictor_hidden_mult,
        target_layers=args.target_layers,
    ).to(device)


def main():
    args = get_args()
    apply_recipe(args)
    apply_size_preset(args, args.size)
    if args.target_layers <= 0:
        args.target_layers = args.num_layers
    if args.batch_size is None:
        args.batch_size = _BATCH_SIZE_BY_MODEL[args.size]
    if args.grad_accum is None:
        args.grad_accum = _GRAD_ACCUM_BY_MODEL[args.size]

    device, is_master, rank, local_rank, world_size, distributed = setup_distributed(args.seed)

    run_name = "_".join(
        [time.strftime("%Y%m%d-%H%M%S"), "pretrain", args.size, f"seed{args.seed}"]
        + ([args.exp_tag] if args.exp_tag else [])
    )
    args.output_dir = args.output_dir or os.path.join(args.output_root, run_name)
    if is_master:
        setup_logging(args.output_dir, "pretrain.log")
        logging.info(f"[run] {args.output_dir}")

    # ---------------------------------------------------------------- data
    dataset = PretrainDataset(
        corpora=args.corpora,
        data_root=args.data_root,
        window_size=args.window_size,
        stride=args.stride,
        clip_amp=args.clip_amp,
    )
    sampler = DistributedSampler(dataset, shuffle=True) if distributed else None
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        collate_fn=partial(collate_pretrain, max_channels=args.max_channels),
    )
    if is_master:
        logging.info("[data] ready")

    # --------------------------------------------------------------- model
    student = build_model(args, device)
    if distributed:
        for tensor in student.state_dict().values():
            torch.distributed.broadcast(tensor, src=0)
    teacher = build_model(args, device)
    teacher.load_state_dict(student.state_dict())
    for p in teacher.parameters():
        p.requires_grad = False

    if is_master:
        logging.info("[model] initialized")
        write_config(args.output_dir, args)

    optimizer = torch.optim.AdamW(
        [p for p in student.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=args.weight_decay, betas=tuple(args.opt_betas),
    )
    scaler = LossScaler(enabled=args.amp)
    identity_center = (
        ChannelIdentityCenter(NUM_CHANNEL_NAMES, args.embed_dim, device=device)
        if args.target_norm == "identity_center" else None
    )

    niter = max(1, len(loader))
    lr_sched = cosine_scheduler(
        args.lr, args.min_lr, args.epochs, niter, warmup_epochs=args.warmup_epochs
    )
    ema_sched = linear_scheduler(
        args.ema_momentum, args.ema_momentum_end, args.epochs, niter
    )

    resumed_epoch = auto_load_pretrain_checkpoint(args, student, teacher, optimizer, scaler)
    start_epoch = resumed_epoch + 1 if resumed_epoch >= 0 else args.start_epoch

    if distributed:
        student = DDP(student, device_ids=[local_rank])

    L_tokens = args.window_size // args.patch_size
    history = []

    # ------------------------------------------------------------ training
    for epoch in range(start_epoch, args.epochs):
        student.train()
        teacher.eval()
        if sampler is not None:
            sampler.set_epoch(epoch)

        t0, running, n_seen = time.time(), 0.0, 0
        momentum = args.ema_momentum

        for step, (x, coords, chan_idx, channel_mask) in enumerate(loader):
            it = epoch * niter + step
            for group in optimizer.param_groups:
                group["lr"] = lr_sched[min(it, len(lr_sched) - 1)]

            x = x.to(device, non_blocking=True)
            coords = coords.to(device, non_blocking=True)
            chan_idx = chan_idx.to(device, non_blocking=True)
            channel_mask = channel_mask.to(device, non_blocking=True)

            B, C, T = x.shape
            patches = x.view(B, C, L_tokens, args.patch_size)

            # Teacher sees the full view; its output is the prediction target.
            with torch.no_grad():
                target = teacher(
                    patches, input_coords=coords, input_chans=chan_idx,
                    channel_mask=channel_mask,
                )
                if identity_center is not None:
                    target = identity_center(target.float(), chan_idx, channel_mask)
                target = standardize_tokens(target)

            if args.mask_mode == "spatial_multiblock":
                masked_pos = spatial_multiblock_mask(
                    coords, channel_mask, L_tokens, num_blocks=args.mask_blocks,
                    channel_frac=tuple(args.block_channel_frac),
                    time_frac=tuple(args.block_time_frac),
                )
            else:
                masked_pos = random_mask(B * C, L_tokens, args.mask_ratio, device).view(B, C, L_tokens)
            # Restrict the objective to real channels.
            loss_mask = masked_pos & channel_mask.unsqueeze(-1).expand(B, C, L_tokens)

            update_now = ((step + 1) % args.grad_accum == 0) or (step + 1 == niter)
            if distributed:
                student.require_backward_grad_sync = update_now
            if step % args.grad_accum == 0:
                optimizer.zero_grad(set_to_none=True)

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
                pred = student(
                    patches, input_coords=coords, input_chans=chan_idx,
                    channel_mask=channel_mask, bool_masked_pos=masked_pos,
                )
                loss = masked_smooth_l1(pred.float(), target, loss_mask)

                encoder = student.module if distributed else student
                spec = encoder.channel_unification.specialization_loss
                loss = loss + args.specialization_loss_weight * spec

            if not math.isfinite(loss.item()):
                logging.error(f"[abort] non-finite loss at epoch {epoch} step {step}")
                sys.exit(1)

            params = [p for p in (student.module if distributed else student).parameters()]
            scaler(loss / args.grad_accum, optimizer, params,
                   clip_grad=args.clip_grad, update_grad=update_now)

            if update_now:
                momentum = float(ema_sched[min(it, len(ema_sched) - 1)])
                update_ema_teacher(student.module if distributed else student,
                                   teacher, momentum)

            running += loss.item() * B
            n_seen += B

        epoch_loss = reduce_mean(running / max(1, n_seen), world_size)

        if is_master:
            history.append({
                "epoch": epoch,
                "loss": epoch_loss,
                "lr": optimizer.param_groups[0]["lr"],
                "ema_momentum": momentum,
                "time_s": round(time.time() - t0, 1),
            })
            pd.DataFrame(history).to_csv(
                os.path.join(args.output_dir, "pretrain.csv"), index=False
            )
            logging.info(
                f"ep{epoch:03d} loss {epoch_loss:.4f} | "
                f"lr {optimizer.param_groups[0]['lr']:.2e} ema {momentum:.4f} | "
                f"{history[-1]['time_s']}s"
            )

        save_pretrain_checkpoint(
            args, epoch, student.module if distributed else student,
            teacher, optimizer, scaler,
        )

    if is_master:
        logging.info(f"[done] checkpoint -> {args.output_dir}/checkpoint.pth")


if __name__ == "__main__":
    main()
