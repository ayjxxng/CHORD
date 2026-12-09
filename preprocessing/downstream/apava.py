"""Preprocess APAVA (Alzheimer's disease vs. healthy elderly).

Rebuilds the 5-second trials from the Medformer release, which is the distribution the
published baselines use, and writes a subject-disjoint 15/4/4 split.

Layout
    <raw_root>/Feature/feature_NN.npy, <raw_root>/Label/label.npy
    <out_root>/{train,val,test}/S{subject}_{label}_{trial}.pkl
        -> {"X": (16, 1000) float32, "y": 0|1}

References
    Escudero et al. (2006). Analysis of electroencephalograms in Alzheimer's disease
        patients with multiscale entropy. Physiological Measurement 27(11):1091.
    Wang et al. (2024). Medformer: A Multi-Granularity Patching Transformer for
        Medical Time-Series Classification. NeurIPS 2024.        [distribution, subject IDs]
    Broustail et al. (2026). LuMamba: Latent Unified Mamba for Electrode
        Topology-Invariant and Efficient EEG Modeling. arXiv:2603.19100.
                                                         [15/4/4 split, 5 s windows]
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from conf.config import out_dir, raw_dir  # noqa: E402

import argparse
import pickle
import numpy as np
from scipy import signal

TARGET_SFREQ = 200
TRIAL_SEC = 5
SAMPLES_PER_TRIAL = 9          # nine half-overlapping 1 s windows per 5 s trial
VAL_SUBJ = {15, 16, 19, 20}
TEST_SUBJ = {1, 2, 17, 18}


def rebuild_trials(feat: np.ndarray, subject: int) -> np.ndarray:
    """(9*k, 256, 16) half-overlapping 1 s windows -> (k, 1280, 16) 5 s trials."""
    n, w, c = feat.shape
    if n % SAMPLES_PER_TRIAL:
        raise ValueError(f"subject {subject}: {n} samples is not a multiple of "
                         f"{SAMPLES_PER_TRIAL}")
    if not np.allclose(feat[0, w // 2:], feat[1, :w // 2]):
        raise ValueError(f"subject {subject}: windows are not half-overlapping, "
                         "so the 5 s trial cannot be reassembled this way")
    k = n // SAMPLES_PER_TRIAL
    blocks = feat.reshape(k, SAMPLES_PER_TRIAL, w, c)
    return np.concatenate([blocks[:, i] for i in (0, 2, 4, 6, 8)], axis=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw_root", default=None,
                    help="Medformer release with Feature/ and Label/ "
                         "(default: CHORD_RAW_ROOT/APAVA)")
    ap.add_argument("--out_root", default=None,
                    help="split output (default: CHORD_DATA_ROOT/APAVA)")
    ap.add_argument("--dry_run", action="store_true",
                    help="build the trials without writing them")
    args = ap.parse_args()
    src = raw_dir("APAVA", args.raw_root)
    out_root = out_dir("APAVA", args.out_root)

    labels = np.load(src / "Label" / "label.npy")        # (23, 2) = [label, subject]
    label_of = {int(sid): int(lab) for lab, sid in labels}

    n_pts = TRIAL_SEC * TARGET_SFREQ                           # 1000
    for s in ("train", "val", "test"):
        (out_root / s).mkdir(parents=True, exist_ok=True)

    for sid in sorted(label_of):
        f = src / "Feature" / f"feature_{sid:02d}.npy"
        feat = np.load(f)                                      # (9k, 256, 16)
        trials = rebuild_trials(feat, sid)                     # (k, 1280, 16)
        # 1280 points at 256 Hz -> 1000 points at 200 Hz
        trials = signal.resample(trials, n_pts, axis=1).astype(np.float32)
        trials = trials.transpose(0, 2, 1)                      # (k, 16, 1000)

        split = "val" if sid in VAL_SUBJ else "test" if sid in TEST_SUBJ else "train"
        y = label_of[sid]
        for i, x in enumerate(trials):
            if not args.dry_run:
                with open(out_root / split / f"S{sid:02d}_{y}_{i}.pkl", "wb") as fh:
                    pickle.dump({"X": x, "y": y}, fh)

    print(f"Completed: {out_root}")


if __name__ == "__main__":
    main()
