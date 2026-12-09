"""Downstream datasets: one pickled trial per file."""

import os
import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from chord.conf.config import get_downstream


def _unpack(sample, path):
    """Return ``(signal, label)`` from either sample spelling."""
    if "X" in sample:
        x, y = sample["X"], sample["y"]
    elif "signal" in sample:
        x = sample["signal"]
        y = int(np.asarray(sample["label"]).reshape(-1)[0]) - 1
    else:
        raise KeyError(
            f"sample {path} has neither an 'X' nor a 'signal' key; got "
            f"{sorted(sample)}"
        )
    if isinstance(y, (list, tuple, np.ndarray)):
        y = np.asarray(y).reshape(-1)[0]
    return np.asarray(x), y


def _read_sample(path):
    try:
        with open(path, "rb") as f:
            sample = pickle.load(f)
    except Exception as exc:
        raise RuntimeError(f"could not read sample '{path}': {exc}") from exc
    return _unpack(sample, path)


class DownstreamDataset(Dataset):
    """Yields ``(x, y)``: ``x`` float32 ``(C, T)``, ``y`` int64 or float32."""

    def __init__(self, file_paths, norm="zscore",
                 clip_amp=15.0, scale=100.0):
        if norm not in ("zscore", "scale", "none"):
            raise ValueError(f"unknown normalization '{norm}'")
        self.file_paths = list(file_paths)
        self.norm = norm
        self.clip_amp = clip_amp or 0.0
        self.scale = scale

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, index):
        path = self.file_paths[index]
        x, y = _read_sample(path)
        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]

        if not np.isfinite(x).all():
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

        if self.norm == "zscore":
            mean = x.mean(axis=-1, keepdims=True)
            std = np.maximum(x.std(axis=-1, keepdims=True), 1e-12)
            x = (x - mean) / std
            if self.clip_amp > 0:
                x = np.clip(x, -self.clip_amp, self.clip_amp)
        elif self.norm == "scale":
            x = x / self.scale

        x = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        if isinstance(y, (float, np.floating)):
            y = torch.tensor(float(y), dtype=torch.float32)
        else:
            y = torch.tensor(int(y), dtype=torch.long)
        return x, y


def _list_pickles(dirs):
    """List the ``.pkl`` files of one or more split directories."""
    files = []
    for directory in dirs:
        if not os.path.isdir(directory):
            continue
        with os.scandir(directory) as it:
            for entry in it:
                if entry.is_file() and entry.name.endswith(".pkl"):
                    files.append(entry.path)
    files.sort()
    return files


def load_downstream(name, data_root=None, norm="zscore",
                    clip_amp=15.0, scale=100.0):
    """Build the ``(train, val, test)`` datasets of a downstream task."""
    spec = get_downstream(name, data_root=data_root)
    root = Path(spec["path"])
    train_dir, val_dir, test_dir = (root / s for s in ("train", "val", "test"))

    train_files = _list_pickles([train_dir])
    val_files = _list_pickles([val_dir])
    test_files = _list_pickles([test_dir])

    for split, files in (("train", train_files), ("val", val_files),
                         ("test", test_files)):
        if not files:
            raise FileNotFoundError(
                f"dataset '{name}' has no .pkl files for its {split} split "
                f"under '{root}'"
            )

    kwargs = dict(norm=norm, clip_amp=clip_amp, scale=scale)
    return (DownstreamDataset(train_files, **kwargs),
            DownstreamDataset(val_files, **kwargs),
            DownstreamDataset(test_files, **kwargs))
