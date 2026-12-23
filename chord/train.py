"""Downstream training for CHORD."""

import argparse
import logging
import math
import os
import sys
import time

import pandas as pd
import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from chord.conf.config import OUTPUT_ROOT, get_downstream
from chord.dataset.downstream_data import load_downstream
from chord.model import CHORD
from chord.training.engine import (
    apply_size_preset,
    auto_load_checkpoint,
    cosine_scheduler,
    save_checkpoint,
    setup_distributed,
    setup_logging,
    str2bool,
    write_config,
)
from chord.training.metrics import evaluate, evaluate_distributed
from chord.dataset.channel_resolver import resolve_channels

# Metric used for model selection on the validation split.
SELECTION_METRIC = "balanced_acc"
SELECTION_METRIC_REGRESSION = "pearson"


def get_args():
    p = argparse.ArgumentParser(description="CHORD downstream training.")

    g = p.add_argument_group("run")
    g.add_argument("--output_root", default=str(OUTPUT_ROOT), type=str)
    g.add_argument("--output_dir", default=None, type=str,
                   help="run directory; defaults to a new timestamped folder under "
                        "--output_root. An existing run directory resumes from its "
                        "last checkpoint")
    g.add_argument("--exp_tag", default="", type=str)
    g.add_argument("--seed", default=42, type=int)
    g.add_argument("--num_workers", default=4, type=int)

    g = p.add_argument_group("data")
    g.add_argument("--dataset", required=True, type=str)
    g.add_argument("--data_root", default=None, type=str,
                   help="dataset root; defaults to $CHORD_DATA_ROOT")
    g.add_argument("--patch_size", default=200, type=int)

    g = p.add_argument_group("model")
    g.add_argument("-s", "--size", default="base", choices=["base", "large"])
    g.add_argument("--num_layers", default=None, type=int)
    g.add_argument("--embed_dim", default=None, type=int)
    g.add_argument("--expand", default=None, type=int)
    g.add_argument("--rank", default=None, type=int)
    g.add_argument("--num_queries", default=None, type=int)
    g.add_argument("--sa_layers", default=None, type=int)

    g = p.add_argument_group("optimization")
    g.add_argument("--lr", default=1e-4, type=float)
    g.add_argument("--min_lr", default=1e-6, type=float)
    g.add_argument("-wd", "--weight_decay", default=1e-2, type=float)
    g.add_argument("--warmup_epochs", default=5, type=int)
    g.add_argument("--clip_grad", default=1.0, type=float)
    g.add_argument("--opt_betas", default=[0.9, 0.999], type=float, nargs=2)
    g.add_argument("-b", "--batch_size", default=64, type=int)
    g.add_argument("-ep", "--epochs", default=50, type=int)
    g.add_argument("--patience", default=15, type=int)
    g.add_argument("--mixup_alpha", default=None, type=float,
                   help="Beta(alpha, alpha) mixup of training inputs; defaults to the dataset's "
                        "value in the config (0 = off)")

    g = p.add_argument_group("transfer")
    g.add_argument("--tuning_mode", default="full", choices=["full", "lp"])
    g.add_argument("--head", default="auto", choices=["auto", "temporal", "concat"],
                   help="fine-tuning head; 'auto' uses the dataset's head from the config "
                        "(temporal if none is given)")
    g.add_argument("--pretrained_ckpt", default=None, type=str,
                   help="pretrained checkpoint; omitted means training from scratch")
    g.add_argument("--save_ckpt_freq", default=0, type=int)
    g.add_argument("--resume", default=None, type=str)
    g.add_argument("--auto_resume", default=True, type=str2bool)
    g.add_argument("--start_epoch", default=0, type=int)

    return p.parse_args()


def load_pretrained(model, path):
    """Load encoder weights, dropping entries whose shape does not match."""
    if str(path).endswith(".safetensors"):
        from safetensors.torch import load_file
        state = load_file(path, device="cpu")
    else:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        state = ckpt.get("teacher") or ckpt.get("model") or ckpt
    state = {k.replace("module.", ""): v for k, v in state.items()}

    target = model.state_dict()
    dropped = [k for k, v in state.items() if k in target and v.shape != target[k].shape]
    for k in dropped:
        state.pop(k)

    msg = model.load_state_dict(state, strict=False)
    # Everything except the task head must come from the checkpoint; a size
    # mismatch would otherwise leave the backbone randomly initialised.
    not_loaded = [k for k in msg.missing_keys if not k.startswith("fc.")]
    if not_loaded:
        raise RuntimeError(
            f"{len(not_loaded)} backbone weights were not loaded from {path} "
            f"(e.g. {not_loaded[:3]}); check that --size matches the checkpoint."
        )
    logging.info(f"[ckpt] loaded {path}")
    logging.info(
        f"[ckpt] missing={len(msg.missing_keys)} unexpected={len(msg.unexpected_keys)} "
        f"shape-dropped={len(dropped)}"
    )


def main():
    args = get_args()
    apply_size_preset(args, args.size)
    if args.tuning_mode == "lp" and not args.pretrained_ckpt:
        raise ValueError("--tuning_mode lp requires --pretrained_ckpt")

    spec = get_downstream(args.dataset, data_root=args.data_root)
    num_classes = spec["num_classes"]
    is_regression = spec["is_regression"]

    device, is_master, rank, local_rank, world_size, distributed = setup_distributed(args.seed)

    mode = args.tuning_mode if args.tuning_mode == "lp" else (
        "finetune" if args.pretrained_ckpt else "scratch"
    )
    run_name = "_".join(
        [time.strftime("%Y%m%d-%H%M%S"), args.dataset, args.size, mode, f"seed{args.seed}"]
        + ([args.exp_tag] if args.exp_tag else [])
    )
    args.output_dir = args.output_dir or os.path.join(args.output_root, run_name)
    if is_master:
        setup_logging(args.output_dir, "train.log")
        logging.info(f"[run] {args.output_dir}")

    # ---------------------------------------------------------------- data
    train_ds, val_ds, test_ds = load_downstream(
        args.dataset, data_root=args.data_root
    )
    loader_kw = dict(
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    train_sampler = DistributedSampler(train_ds, shuffle=True) if distributed else None
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=train_sampler is None,
        sampler=train_sampler, drop_last=len(train_ds) > args.batch_size, **loader_kw,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **loader_kw)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, **loader_kw)

    if is_master:
        logging.info(
            f"[data] {args.dataset}: train {len(train_ds)} | "
            f"val {len(val_ds)} | test {len(test_ds)}"
        )

    # ---------------------------------------------------- channel geometry
    coords_np, chan_idx_np = resolve_channels(spec["ch_names"])
    input_coords = torch.tensor(coords_np, dtype=torch.float32, device=device)
    input_chans = torch.tensor(chan_idx_np, dtype=torch.long, device=device)

    # --------------------------------------------------------------- model
    head = spec.get("head", "temporal") if args.head == "auto" else args.head
    if args.mixup_alpha is None:
        args.mixup_alpha = spec.get("mixup_alpha", 0.0)
    use_mixup = args.mixup_alpha > 0 and not is_regression and args.tuning_mode == "full"
    num_patches = train_ds[0][0].shape[-1] // args.patch_size
    model = CHORD(
        num_classes=num_classes,
        embed_dim=args.embed_dim,
        expand=args.expand,
        num_layers=args.num_layers,
        num_queries=args.num_queries,
        rank=args.rank,
        sa_layers=args.sa_layers,
        patch_size=args.patch_size,
        pretrain=False,
        tuning_mode=args.tuning_mode,
        head=head,
        num_patches=num_patches,
    ).to(device)

    if args.pretrained_ckpt and is_master:
        load_pretrained(model, args.pretrained_ckpt)
    if args.pretrained_ckpt and distributed:
        torch.distributed.barrier()

    if args.tuning_mode == "lp":
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith("fc.")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if is_master:
        logging.info(f"[model] {args.size} mode={mode} head={head if args.tuning_mode == 'full' else 'linear'} "
                     f"mixup_alpha={args.mixup_alpha if use_mixup else 0}")
        write_config(args.output_dir, args, {"mode": mode, "head": head})

    # ------------------------------------------------------- loss / optim
    if is_regression:
        criterion = nn.MSELoss()
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr, weight_decay=args.weight_decay,
        betas=tuple(args.opt_betas),
    )
    niter = max(1, len(train_loader))
    warmup = min(args.warmup_epochs, max(0, args.epochs - 1))
    lr_sched = cosine_scheduler(
        args.lr, args.min_lr, args.epochs, niter, warmup_epochs=warmup
    )

    auto_load_checkpoint(args, model, optimizer)
    if distributed:
        model = DDP(model, device_ids=[local_rank])

    eval_fn = evaluate_distributed if distributed else evaluate
    selection = SELECTION_METRIC_REGRESSION if is_regression else SELECTION_METRIC

    def run_eval(loader):
        return eval_fn(
            model, loader, patch_size=args.patch_size,
            input_chans=input_chans, input_coords=input_coords,
            is_regression=is_regression,
        )

    # ------------------------------------------------------------ training
    history = []
    best = {"score": -float("inf"), "epoch": -1, "val": None}
    stale = 0

    for epoch in range(args.start_epoch, args.epochs):
        if args.tuning_mode == "lp":
            model.eval()
            (model.module if hasattr(model, "module") else model).fc.train()
        else:
            model.train()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        t0, running, n_seen = time.time(), 0.0, 0
        for step, (x, y) in enumerate(train_loader):
            it = epoch * niter + step
            for group in optimizer.param_groups:
                group["lr"] = lr_sched[min(it, len(lr_sched) - 1)]

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            B, C, T = x.shape
            if use_mixup:
                lam = float(torch.distributions.Beta(args.mixup_alpha, args.mixup_alpha).sample())
                lam = max(lam, 1.0 - lam)
                perm = torch.randperm(B, device=device)
                x = lam * x + (1.0 - lam) * x[perm]
            patches = x.view(B, C, T // args.patch_size, args.patch_size)
            coords = input_coords.unsqueeze(0).expand(B, -1, -1)

            optimizer.zero_grad(set_to_none=True)
            logits = model(patches, input_coords=coords, input_chans=input_chans)
            if is_regression:
                loss = criterion(logits.squeeze(-1).float(), y.float())
            elif use_mixup:
                loss = lam * criterion(logits, y) + (1.0 - lam) * criterion(logits, y[perm])
            else:
                loss = criterion(logits, y)

            if not math.isfinite(loss.item()):
                logging.error(f"[abort] non-finite loss at epoch {epoch} step {step}")
                sys.exit(1)

            loss.backward()
            if args.clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, args.clip_grad)
            optimizer.step()

            running += loss.item() * B
            n_seen += B

        train_loss = running / max(1, n_seen)
        val_metrics = run_eval(val_loader)

        score = val_metrics.get(selection, -float("inf"))
        improved = score > best["score"]

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "lr": optimizer.param_groups[0]["lr"],
            "time_s": round(time.time() - t0, 1),
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(row)

        if improved:
            best.update(score=score, epoch=epoch, val=dict(val_metrics))
            stale = 0
        else:
            stale += 1

        if is_master:
            pd.DataFrame(history).to_csv(
                os.path.join(args.output_dir, "training.csv"), index=False
            )
            logging.info(
                f"ep{epoch:03d} loss {train_loss:.4f} | "
                f"val {selection} {score:.5f}"
                f"{'  *' if improved else ''} | {row['time_s']}s"
            )
            save_checkpoint(args, epoch, model, optimizer, is_best=improved)

        if stale >= args.patience:
            if is_master:
                logging.info(f"[early-stop] no validation gain for {stale} epochs")
            break

    # ------------------------------------------------- final test evaluation
    if distributed:
        torch.distributed.barrier()

    best_path = os.path.join(args.output_dir, "best_model.pth")
    if os.path.isfile(best_path):
        state = torch.load(best_path, map_location="cpu", weights_only=False)["model"]
        (model.module if distributed else model).load_state_dict(state)
    test_metrics = run_eval(test_loader)

    if is_master:
        logging.info(
            f"[done] selected epoch {best['epoch']} by val {selection}={best['score']:.5f}"
        )
        logging.info(f"[done] test at that epoch: {test_metrics}")
        logging.info(f"[done] results -> {args.output_dir}")

        result = {
            "dataset": args.dataset, "size": args.size, "seed": args.seed,
            "mode": mode, "selected_epoch": best["epoch"],
            **{f"val_{k}": v for k, v in (best["val"] or {}).items()},
            **{f"test_{k}": v for k, v in test_metrics.items()},
        }
        pd.DataFrame([result]).to_csv(
            os.path.join(args.output_dir, "test_result.csv"), index=False
        )


if __name__ == "__main__":
    main()
