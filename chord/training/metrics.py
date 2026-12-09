"""Evaluation over a data loader, with single-process and distributed variants."""

import numpy as np
import torch
import torch.distributed as dist
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)


def _regression_metrics(labels, preds):
    pearson = 0.0 if np.std(preds) < 1e-8 else float(np.corrcoef(labels, preds)[0, 1])
    return {
        "pearson": pearson,
        "r2": float(r2_score(labels, preds)),
        "rmse": float(np.sqrt(mean_squared_error(labels, preds))),
    }


def _classification_metrics(labels, preds, probs):
    metrics = {
        "acc": float(accuracy_score(labels, preds)),
        "balanced_acc": float(balanced_accuracy_score(labels, preds)),
        "kappa": float(cohen_kappa_score(labels, preds)),
        "f1_weighted": float(f1_score(labels, preds, average="weighted")),
    }
    if probs.shape[1] == 2:
        metrics["auroc"] = float(roc_auc_score(labels, probs[:, 1]))
        metrics["auc_pr"] = float(average_precision_score(labels, probs[:, 1]))
    return metrics


def _run(model, dataloader, patch_size, input_chans, input_coords, is_regression):
    device = next(model.parameters()).device
    model.eval()
    preds_all, probs_all, labels_all = [], [], []

    with torch.no_grad():
        for sample in dataloader:
            x, y = sample[0].to(device), sample[1].to(device)

            if patch_size is not None and patch_size > 1:
                B, C, T = x.shape
                x = x.view(B, C, T // patch_size, patch_size)

            coords = input_coords
            if coords is not None and coords.dim() == 2:
                coords = coords.unsqueeze(0).expand(x.size(0), -1, -1)

            logits = model(x, input_coords=coords, input_chans=input_chans)

            if is_regression:
                preds_all.append(logits.squeeze(-1).float().cpu().numpy())
                labels_all.append(y.float().cpu().numpy())
            else:
                preds_all.append(torch.argmax(logits, dim=1).cpu().numpy())
                probs_all.append(torch.softmax(logits, dim=1).cpu().numpy())
                labels_all.append(y.cpu().numpy())

    preds = np.concatenate(preds_all)
    labels = np.concatenate(labels_all)
    probs = None if is_regression else np.concatenate(probs_all)
    return labels, preds, probs


def evaluate(model, dataloader, patch_size=None, input_chans=None,
             input_coords=None, is_regression=False):
    """Score one split in a single process."""
    labels, preds, probs = _run(
        model, dataloader, patch_size, input_chans, input_coords, is_regression
    )
    if is_regression:
        return _regression_metrics(labels, preds)
    return _classification_metrics(labels, preds, probs)


def evaluate_distributed(model, dataloader, patch_size=None, input_chans=None,
                         input_coords=None, is_regression=False):
    """Score one split, gathering predictions across ranks before reducing."""
    labels, preds, probs = _run(
        model, dataloader, patch_size, input_chans, input_coords, is_regression
    )

    world_size = dist.get_world_size()
    gathered = [None] * world_size
    dist.all_gather_object(gathered, (labels, preds, probs))

    labels = np.concatenate([g[0] for g in gathered])
    preds = np.concatenate([g[1] for g in gathered])
    if is_regression:
        return _regression_metrics(labels, preds)
    probs = np.concatenate([g[2] for g in gathered])
    return _classification_metrics(labels, preds, probs)
