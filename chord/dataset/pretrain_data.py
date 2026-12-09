"""Pretraining data: fixed-length windows over the HDF5 corpora."""

import ast
import bisect
import json
import logging
import os
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from chord.conf.config import PRETRAIN_CORPORA, get_pretrain_corpus
from chord.dataset.channel_resolver import has_position, resolve_channels

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")


def _decode_channel_order(raw):
    """Read the ``chOrder`` attribute, which corpora store in several shapes."""
    if isinstance(raw, np.ndarray):
        raw = raw.tolist()
    if isinstance(raw, (bytes, str)):
        try:
            raw = ast.literal_eval(
                raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else raw
            )
        except (ValueError, SyntaxError):
            return []
    if isinstance(raw, dict):
        raw = list(raw.keys())
    if not isinstance(raw, (list, tuple)):
        return []
    return [
        n.decode("utf-8", errors="ignore") if isinstance(n, bytes) else str(n)
        for n in raw
    ]


class PretrainDataset(Dataset):
    """Yields ``(x, ch_names)``: ``x`` float32 ``(C, T)``, labels of its rows.

    Args:
        corpora: corpus subdirectory names; defaults to every pretraining
            corpus.
        data_root: dataset root, overriding ``CHORD_DATA_ROOT``.
        window_size: window length in time steps.
        stride: step between window starts; defaults to non-overlapping.
        norm: ``"zscore"`` per channel, ``"scale"`` to divide by ``scale``, or
            ``"none"``.
        clip_amp: bound on the standardized amplitude, in standard deviations.
            Only used by ``"zscore"``; set to 0 to leave outliers alone.
        scale: divisor of the ``"scale"`` mode, in the unit of the stored
            signal, chosen to bring typical amplitudes near unity.
    """

    def __init__(self, corpora=None, data_root=None, window_size=6000,
                 stride=None, norm="zscore", clip_amp=15.0, scale=100.0):
        if norm not in ("zscore", "scale", "none"):
            raise ValueError(f"unknown normalization '{norm}'")
        self.corpora = list(corpora) if corpora is not None else list(PRETRAIN_CORPORA)
        self.window_size = window_size
        self.stride = stride if stride is not None else window_size
        self.norm = norm
        self.clip_amp = clip_amp or 0.0
        self.scale = scale

        self.subjects = []
        self.window_starts = []
        self.total_len = 0
        self._handles = {}

        self._build_index(data_root)

    # ------------------------------------------------------------------ #
    # Index
    # ------------------------------------------------------------------ #
    def _add_subject(self, path, subject, n_steps, ch_names):
        if n_steps < self.window_size:
            return
        keep_idx = [i for i, name in enumerate(ch_names) if has_position(name)]
        if not keep_idx:
            return
        n_windows = (n_steps - self.window_size) // self.stride + 1
        if n_windows <= 0:
            return
        self.subjects.append({
            "path": str(path),
            "subject": subject,
            "keep_idx": keep_idx,
            "ch_names": [ch_names[i] for i in keep_idx],
            "start": self.total_len,
        })
        self.window_starts.append(self.total_len)
        self.total_len += n_windows

    def _build_index(self, data_root):
        for corpus in self.corpora:
            path = get_pretrain_corpus(corpus, data_root=data_root)
            index_path = Path(path).parent / "metadata.json"
            if index_path.exists():
                with open(index_path) as f:
                    entries = json.load(f)
                for entry in entries:
                    self._add_subject(
                        path, entry["subject"], entry["samples"],
                        _decode_channel_order(entry["chOrder"]),
                    )
                continue

            with h5py.File(str(path), "r", locking=False) as f:
                for subject in f.keys():
                    dset = f[subject]["eeg"]
                    self._add_subject(
                        path, subject, dset.shape[1],
                        _decode_channel_order(dset.attrs.get("chOrder", [])),
                    )

        if self.total_len == 0:
            raise RuntimeError(
                f"no usable windows in corpora {self.corpora}: every recording is "
                f"shorter than window_size={self.window_size} or carries no "
                "channel with a known scalp position"
            )
        logging.info("pretraining index ready")

    def __len__(self):
        return self.total_len

    # ------------------------------------------------------------------ #
    # Reading
    # ------------------------------------------------------------------ #
    def _handle(self, path):
        if path not in self._handles:
            self._handles[path] = h5py.File(
                path, "r", rdcc_nbytes=100 * 1024 * 1024, locking=False
            )
        return self._handles[path]

    def __getitem__(self, index):
        pos = bisect.bisect_right(self.window_starts, index) - 1
        subject = self.subjects[pos]
        start = (index - subject["start"]) * self.stride
        stop = start + self.window_size

        dset = self._handle(subject["path"])[subject["subject"]]["eeg"]
        if len(subject["keep_idx"]) == dset.shape[0]:
            x = dset[:, start:stop]
        else:
            x = dset[subject["keep_idx"], start:stop]
        x = np.asarray(x, dtype=np.float32)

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
        return x, list(subject["ch_names"])

    def close(self):
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()


@lru_cache(maxsize=512)
def _resolve_cached(ch_names):
    return resolve_channels(ch_names)


def collate_pretrain(batch, max_channels=64):
    """Pad the channel axis of a batch to a common width."""
    widest = max(x.shape[0] for x, _ in batch)
    if widest > max_channels:
        raise ValueError(
            f"a recording carries {widest} channels, above max_channels="
            f"{max_channels}; raise the cap or exclude the corpus"
        )

    batch_size = len(batch)
    n_steps = batch[0][0].shape[1]
    x_out = torch.zeros(batch_size, widest, n_steps)
    coords = torch.zeros(batch_size, widest, 3)
    chan_idx = torch.full((batch_size, widest), -1, dtype=torch.long)
    mask = torch.zeros(batch_size, widest, dtype=torch.bool)

    for i, (x, ch_names) in enumerate(batch):
        n_ch = x.shape[0]
        sample_coords, sample_idx = _resolve_cached(tuple(ch_names))
        x_out[i, :n_ch] = x
        coords[i, :n_ch] = torch.from_numpy(sample_coords)
        chan_idx[i, :n_ch] = torch.from_numpy(sample_idx)
        mask[i, :n_ch] = True

    return x_out, coords, chan_idx, mask
