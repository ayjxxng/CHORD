"""Preprocess BCIC2020 Track 3 (five-class imagined speech).

Takes the last 3 seconds of each trial and resamples 256 Hz to 200 Hz, keeping the
official per-participant partition released with the competition.

Layout
    <raw_root>/Trainingset/Data_Sample01.mat ... Data_Sample15.mat
    <raw_root>/Validationset/Data_Sample01.mat ... Data_Sample15.mat
    <raw_root>/Testset/Data_Sample01.mat ... Data_Sample15.mat
    <raw_root>/Track3_Answer_Sheet_Test.xlsx
    <out_root>/{train,val,test}/{participant}_{label}_{trial}.pkl
        -> {"X": (64, 600), "y": 0..4}

References
    Jeong et al. (2022). 2020 International brain-computer interface competition:
        A review. Frontiers in Human Neuroscience 16:898300.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from conf.config import out_dir, raw_dir  # noqa: E402
import argparse
import os
import pickle
from typing import Tuple

import h5py
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy import signal

ANSWER_SHEET = "Track3_Answer_Sheet_Test.xlsx"


def process_mat_scipy(mat_path: str, epo_key: str) -> Tuple[np.ndarray, np.ndarray]:
    """Old-style scipy .mat (Trainingset / Validationset).

    Returns:
      eeg: (n_trials, 64, 600) float64 — last 3 s, resampled 256 → 200 Hz
      labels: (n_trials,) int 0-4
    """
    mat = sio.loadmat(mat_path)
    epo = mat[epo_key][0, 0]
    x_raw = np.asarray(epo["x"]).astype(np.float64)  # (time=795, ch=64, n)
    y_raw = np.asarray(epo["y"])                     # (5, n) one-hot
    x = np.transpose(x_raw, (2, 1, 0))[:, :, -768:]   # (n, 64, 768)
    x = signal.resample(x, 600, axis=2)               # FFT resample
    labels = np.argmax(y_raw, axis=0)
    return x, labels


def process_mat_h5(mat_path: str) -> np.ndarray:
    """HDF5-style .mat (Test set). Shape on disk: (50, 64, 795).

    Returns:
      eeg: (50, 64, 600) float64 — last 3 s, resampled 256 → 200 Hz.
      (Labels come from Answer Sheet xlsx, not the .mat file.)
    """
    with h5py.File(mat_path, "r") as f:
        x = np.asarray(f["epo_test"]["x"]).astype(np.float64)  # (50, 64, 795)
    x = x[:, :, -768:]               # (50, 64, 768)
    x = signal.resample(x, 600, axis=2)
    return x


def load_test_labels(ans_sheet) -> np.ndarray:
    """Read Answer Sheet xlsx, return (15, 50) int labels (0-4 mapped from 1-5).

    xlsx layout (0-indexed pandas rows):
      row 0 — blank padding row
      row 1 — subject names ("Data_Sample01"…)
      row 2 — column headers ("Trial #", "True Label", repeated 15x)
      rows 3–52 — 50 data rows
      (so 53 rows total)

    For subject N (1-15), columns are:
      Trial# col = 2*N - 1
      Label  col = 2*N
    """
    df = pd.read_excel(ans_sheet, sheet_name="Track3", header=None)
    out = np.zeros((15, 50), dtype=np.int64)
    for n in range(1, 16):
        label_col = 2 * n
        labels_str = df.iloc[3:53, label_col].astype(int).values  # 1-5
        assert labels_str.shape == (50,), f"sub{n}: got {labels_str.shape}"
        out[n - 1] = labels_str - 1  # 1-5 → 0-4 (match epo.y argmax)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw_root", default=None,
                    help="competition release, laid out as above "
                         "(default: CHORD_RAW_ROOT/BCIC2020_3)")
    ap.add_argument("--out_root", default=None,
                    help="destination (default: CHORD_DATA_ROOT/BCIC2020_3)")
    args = ap.parse_args()
    raw = raw_dir("BCIC2020_3", args.raw_root)
    out = str(out_dir("BCIC2020_3", args.out_root))

    for s in ("train", "val", "test"):
        os.makedirs(os.path.join(out, s), exist_ok=True)

    test_labels_all = load_test_labels(raw / ANSWER_SHEET)
    for sub in range(1, 16):
        # Trainingset → train
        eeg, labels = process_mat_scipy(
            str(raw / "Trainingset" / f"Data_Sample{sub:02d}.mat"), "epo_train"
        )
        for k in range(eeg.shape[0]):
            fname = f"{sub}_{int(labels[k])}_{k}.pkl"
            with open(os.path.join(out, "train", fname), "wb") as f:
                pickle.dump({"X": eeg[k], "y": int(labels[k])}, f)

        # Validationset → val
        eeg, labels = process_mat_scipy(
            str(raw / "Validationset" / f"Data_Sample{sub:02d}.mat"), "epo_validation"
        )
        for k in range(eeg.shape[0]):
            fname = f"{sub}_{int(labels[k])}_{k}.pkl"
            with open(os.path.join(out, "val", fname), "wb") as f:
                pickle.dump({"X": eeg[k], "y": int(labels[k])}, f)

        # Testset → test (h5py + xlsx labels)
        eeg = process_mat_h5(str(raw / "Testset" / f"Data_Sample{sub:02d}.mat"))
        labels = test_labels_all[sub - 1]
        assert eeg.shape[0] == 50 and labels.shape[0] == 50
        for k in range(50):
            fname = f"{sub}_{int(labels[k])}_{k}.pkl"
            with open(os.path.join(out, "test", fname), "wb") as f:
                pickle.dump({"X": eeg[k], "y": int(labels[k])}, f)

    print(f"Completed: {out}")


if __name__ == "__main__":
    main()
