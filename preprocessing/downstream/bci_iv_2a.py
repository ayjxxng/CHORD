"""Preprocess BCI Competition IV Dataset 2a (four-class motor imagery).

Each trial is anchored on its trial-start event (768); the cue (769-772 in training
sessions, 783 in evaluation sessions) follows exactly 2 s later. The 22 EEG channels are
re-referenced to their common average, band-passed with a causal 5th-order Butterworth
filter (0.3-50 Hz) over trial start + [0, 6] s, and trial start + [2, 6] s
(= cue + [0, 4] s) is kept and resampled from 1000 samples at 250 Hz to 800 samples at
200 Hz, as in CBraMod. Both sessions of participants 1-5, 6-7 and 8-9 form the training,
validation and test sets.

Layout
    <raw_root>/A01T.gdf, <raw_root>/A01E.gdf, ...
    <raw_root>/true_labels/A01E.mat, ...     (labels of the evaluation sessions)
    <out_root>/{train,val,test}/A01T-0.pkl -> {"X": (22, 800) float32, "y": 0..3}

References
    Tangermann et al. (2012). Review of the BCI Competition IV.
        Frontiers in Neuroscience 6:55.
    Wang et al. (2025). CBraMod: A Criss-Cross Brain Foundation Model for EEG
        Decoding. ICLR 2025.                                [interval and split]
    Zhou et al. (2025). CSBrain: A Cross-scale Spatiotemporal Brain Foundation
        Model for EEG Decoding. NeurIPS 2025.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from conf.config import out_dir, raw_dir  # noqa: E402

import argparse
import pickle
from pathlib import Path

import mne
import numpy as np
import scipy.io
from scipy.signal import butter, lfilter, resample


CLASSES = {
    769: 0,  # left hand
    770: 1,  # right hand
    771: 2,  # feet
    772: 3,  # tongue
}

TRIAL_START = "768"
EVAL_CUE = "783"

SPLITS = {
    "train": [1, 2, 3, 4, 5],
    "val": [6, 7],
    "test": [8, 9],
}


def butter_bandpass(lowcut: float, highcut: float, fs: float, order: int = 5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    return butter(order, [low, high], btype="band")


def event_desc_by_code(event_id: dict[str, int]) -> dict[int, str]:
    return {code: desc for desc, code in event_id.items()}


def labels_for_file(raw_root: Path, stem: str, event_descs: list[str]) -> list[int]:
    """Return zero-based labels for T or E sessions."""
    if stem.endswith("T"):
        labels = []
        for desc in event_descs:
            code = int(desc)
            labels.append(CLASSES[code])
        return labels

    mat_path = raw_root / "true_labels" / f"{stem}.mat"
    mat = scipy.io.loadmat(mat_path)
    # true_labels/*.mat stores classlabel as 1..4, one per evaluation cue.
    return (mat["classlabel"].reshape(-1).astype(int) - 1).tolist()


def process_file(raw_root: Path, filename: str, dest: Path, lowcut: float, highcut: float) -> int:
    stem = Path(filename).stem
    raw = mne.io.read_raw_gdf(raw_root / filename, preload=True, verbose="ERROR")
    raw.pick_types(eeg=True, verbose="ERROR")

    fs = float(raw.info["sfreq"])
    if int(round(fs)) != 250:
        raise ValueError(f"{filename}: expected 250 Hz, got {fs}")

    raw_data = raw.get_data(units="uV")[:22]
    events, event_id = mne.events_from_annotations(raw, verbose="ERROR")
    desc_by_code = event_desc_by_code(event_id)

    trial_starts: list[int] = []
    cue_events: list[int] = []
    cue_descs: list[str] = []
    for sample_idx, _, code in events:
        desc = desc_by_code.get(int(code))
        if desc == TRIAL_START:
            trial_starts.append(int(sample_idx))
        if stem.endswith("T"):
            if desc is not None and desc.isdigit() and int(desc) in CLASSES:
                cue_events.append(int(sample_idx))
                cue_descs.append(desc)
        else:
            if desc == EVAL_CUE:
                cue_events.append(int(sample_idx))
                cue_descs.append(desc)

    labels = labels_for_file(raw_root, stem, cue_descs)
    if len(trial_starts) != len(cue_events) or len(cue_events) != len(labels):
        raise ValueError(
            f"{filename}: {len(trial_starts)} trial starts, {len(cue_events)} cues, "
            f"{len(labels)} labels"
        )

    # Every cue sits exactly 2 s after its trial start.
    expected_offset = int(round(2.0 * fs))
    offsets = np.asarray(cue_events) - np.asarray(trial_starts)
    if not np.all(offsets == expected_offset):
        bad = np.flatnonzero(offsets != expected_offset)[:5].tolist()
        raise ValueError(
            f"{filename}: cue is not {expected_offset} samples after trial start "
            f"at trial indices {bad}"
        )

    b, a = butter_bandpass(lowcut, highcut, fs)
    n_written = 0
    crop_start = int(2 * fs)
    crop_stop = int(6 * fs)
    for idx, (start_idx, label) in enumerate(zip(trial_starts, labels)):
        sample = raw_data[:, start_idx : start_idx + crop_stop]
        if sample.shape[-1] < crop_stop:
            raise ValueError(
                f"{filename} trial {idx}: {sample.shape[-1]} samples after trial start, "
                f"{crop_stop} needed"
            )

        # Common average reference, filter from trial start,
        # then keep trial start + [2, 6] s.
        sample = sample - np.mean(sample, axis=0, keepdims=True)
        sample = lfilter(b, a, sample, axis=-1)
        sample = sample[:, crop_start:crop_stop]
        sample = resample(sample, 800, axis=-1).astype(np.float32)

        out_path = dest / f"{stem}-{idx}.pkl"
        with out_path.open("wb") as f:
            pickle.dump({"X": sample, "y": int(label)}, f, protocol=pickle.HIGHEST_PROTOCOL)
        n_written += 1

    return n_written


def main() -> None:
    parser = argparse.ArgumentParser(description="BCICIV-2a preprocessing")
    parser.add_argument(
        "--raw_root",
        type=Path,
        default=None,
        help="directory holding A01T.gdf ... and true_labels/ "
             "(default: CHORD_RAW_ROOT/BCICIV_2a)",
    )
    parser.add_argument(
        "--out_root",
        type=Path,
        default=None,
        help="destination for the splits (default: CHORD_DATA_ROOT/BCICIV_2a)",
    )
    parser.add_argument("--lowcut", type=float, default=0.3)
    parser.add_argument("--highcut", type=float, default=50.0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    raw_root = raw_dir("BCICIV_2a", args.raw_root)
    out_root = out_dir("BCICIV_2a", args.out_root)

    if out_root.exists() and any(out_root.rglob("*.pkl")) and not args.overwrite:
        raise SystemExit(f"{out_root} already contains pkl files; pass --overwrite to replace")

    for split in SPLITS:
        split_dir = out_root / split
        split_dir.mkdir(parents=True, exist_ok=True)
        if args.overwrite:
            for old_file in split_dir.glob("*.pkl"):
                old_file.unlink()

    totals = {}
    for split, subjects in SPLITS.items():
        dest = out_root / split
        total = 0
        for subj in subjects:
            for session in ("T", "E"):
                fname = f"A{subj:02d}{session}.gdf"
                total += process_file(raw_root, fname, dest, args.lowcut, args.highcut)
        totals[split] = total

    print("[BCICIV_2a] trials " + " / ".join(f"{s} {n}" for s, n in totals.items()))
    print(f"Completed: {out_root}")


if __name__ == "__main__":
    main()
