"""Preprocess the Siena Scalp EEG Database into 10-second seizure / non-seizure windows.

Follows the AdaBrain-Bench protocol (whose segmentation, labels and seizure table are
shared with CSBrain):

  channels  the 29 shared across participants, in ``CHANNELS_29`` order
  signal    0.1-75 Hz band-pass, 50 Hz notch, resampled to 200 Hz, in volts
  seizures  read from ``SEIZURE_RECORDS``, the table used by that protocol; offsets
            are counted from the listed registration start, a clock hour earlier
            than the registration start belongs to the next day, and a record
            applies to the recording whose file name it matches exactly
  windows   non-overlapping 10-second windows from the start of each recording; a
            window is labelled 1 when a seizure onset or offset lies strictly
            inside it, and 0 otherwise. Each seizure is then cut again from one
            second before its onset to one second after its offset with a 5-second
            stride, and every full 10-second window of that pass is appended with
            label 1
  split     participants numbered above 14 (PN16, PN17) form the test set. For
            every other participant, the windows of each class are shuffled and the
            first 80 % (``int``) go to training, the rest to validation. One
            ``random.Random(42)`` generator is drawn from across participants in
            sorted order, and within a participant the classes are taken in the
            order in which they first occur

Layout
    <raw_root>/PN00/PN00-1.edf, ...
    <out_root>/{train,val,test}/PN00-1_0.pkl -> {"X": (29, 2000) float32 V, "y": 0|1}
        numbered per recording, regular windows first, then the seizure pass

References
    Detti et al. (2020). EEG Synchronization Analysis for Seizure Prediction:
        A Study on Data of Noninvasive Recordings. Processes 8(7):846.
    Goldberger et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet.
        Circulation 101(23):e215-e220.
    Wu et al. (2025). AdaBrain-Bench: Benchmarking Brain Foundation Models for
        Brain-Computer Interface Applications. arXiv:2507.09882.  [protocol and split]
    Zhou et al. (2025). CSBrain: A Cross-scale Spatiotemporal Brain Foundation
        Model for EEG Decoding. NeurIPS 2025.                  [segmentation, table]
"""
# The seizure table follows AdaBrain-Bench (https://github.com/Jamine-W/AdaBrain-Bench),
# MIT License (THIRD_PARTY_LICENSES/AdaBrain-Bench-MIT.txt).
import argparse
import random
import sys
from collections import Counter
from pathlib import Path

import mne
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conf.config import out_dir, raw_dir, write_split          # noqa: E402

CHANNELS_29 = ['FP1', 'F3', 'C3', 'P3', 'O1', 'F7', 'T3', 'T5', 'FC1', 'FC5',
               'CP1', 'CP5', 'F9', 'FZ', 'CZ', 'PZ', 'FP2', 'F4', 'C4', 'P4',
               'O2', 'F8', 'T4', 'T6', 'FC2', 'FC6', 'CP2', 'CP6', 'F10']
TARGET_SFREQ = 200
WINDOW_SEC = 10
SEIZURE_STRIDE_SEC = 5
TEST_ABOVE = 14            # participants PNxx with xx > 14 are held out
TRAIN_FRACTION = 0.8
SEED = 42

# Seizure table of the AdaBrain-Bench / CSBrain protocol, entries as published.
SEIZURE_RECORDS = [
    # PN00
    {'file': 'PN00-1.edf', 'reg_start': '19.39.33', 'start_time': '19.58.36', 'end_time': '19.59.46'},
    {'file': 'PN00-2.edf', 'reg_start': '02.18.17', 'start_time': '02.38.37', 'end_time': '02.39.31'},
    {'file': 'PN00-4.edf', 'reg_start': '20.51.43', 'start_time': '21.08.29', 'end_time': '21.09.43'},
    {'file': 'PN00-5.edf', 'reg_start': '22.22.04', 'start_time': '22.37.08', 'end_time': '22.38.15'},
    # PN01
    {'file': 'PN01-1.edf', 'reg_start': '19.00.44', 'start_time': '21.51.02', 'end_time': '21.51.56'},
    {'file': 'PN01-1.edf', 'reg_start': '19.00.44', 'start_time': '07.53.17', 'end_time': '07.54.31'},
    # PN03
    {'file': 'PN03-1.edf', 'reg_start': '22.44.37', 'start_time': '09.29.10', 'end_time': '09.31.01'},
    {'file': 'PN03-2.edf', 'reg_start': '21.31.04', 'start_time': '07.13.05', 'end_time': '07.15.18'},
    # PN05
    {'file': 'PN05-2.edf', 'reg_start': '06.46.02', 'start_time': '08.45.25', 'end_time': '08.46.00'},
    {'file': 'PN05-3.edf', 'reg_start': '06.01.23', 'start_time': '07.55.19', 'end_time': '07.55.49'},
    {'file': 'PN05-4.edf', 'reg_start': '06.38.35', 'start_time': '07.38.43', 'end_time': '07.39.22'},
    # PN06
    {'file': 'PNO6-1.edf', 'reg_start': '04.21.22', 'start_time': '05.54.25', 'end_time': '05.55.29'},
    {'file': 'PNO6-2.edf', 'reg_start': '21.11.29', 'start_time': '23.39.09', 'end_time': '23.40.18'},
    {'file': 'PN06-3.edf', 'reg_start': '06.25.51', 'start_time': '08.10.26', 'end_time': '08.11.08'},
    {'file': 'PNO6-4.edf', 'reg_start': '11.16.09', 'start_time': '12.55.08', 'end_time': '12.56.11'},
    {'file': 'PN06-5.edf', 'reg_start': '13.24.41', 'start_time': '14.44.24', 'end_time': '14.45.08'},
    # PN07
    {'file': 'PN07-1.edf', 'reg_start': '23.18.10', 'start_time': '05.25.49', 'end_time': '05.26.51'},
    # PN09
    {'file': 'PN09-1.edf', 'reg_start': '14.08.54', 'start_time': '16.09.43', 'end_time': '16.11.03'},
    {'file': 'PN09-2.edf', 'reg_start': '15.02.09', 'start_time': '17.00.56', 'end_time': '17.01.55'},
    {'file': 'PN09-3.edf', 'reg_start': '14.20.23', 'start_time': '16.20.44', 'end_time': '16.21.48'},
    # PN10
    {'file': 'PN10-1.edf', 'reg_start': '05.40.05', 'start_time': '07.45.50', 'end_time': '07.46.59'},
    {'file': 'PN10-2.edf', 'reg_start': '09.30.15', 'start_time': '11.40.13', 'end_time': '11.41.04'},
    {'file': 'PN10-3.edf', 'reg_start': '13.33.18', 'start_time': '15.43.53', 'end_time': '15.45.02'},
    {'file': 'PN10-4.5.6.edf', 'reg_start': '12.11.21', 'start_time': '12.49.50', 'end_time': '12.49.55'},
    {'file': 'PN10-4.5.6.edf', 'reg_start': '12.11.21', 'start_time': '14.00.25', 'end_time': '14.00.44'},
    {'file': 'PN10-4.5.6.edf', 'reg_start': '12.11.21', 'start_time': '15.18.26', 'end_time': '15.19.23'},
    {'file': 'PN10-7.8.9.edf', 'reg_start': '16.49.25', 'start_time': '17.35.13', 'end_time': '17.36.01'},
    {'file': 'PN10-7.8.9.edf', 'reg_start': '16.49.25', 'start_time': '18.20.24', 'end_time': '18.20.42'},
    {'file': 'PN10-7.8.9.edf', 'reg_start': '16.49.25', 'start_time': '20.24.48', 'end_time': '20.25.03'},
    {'file': 'PN10-10.edf', 'reg_start': '08.45.22', 'start_time': '10.58.19', 'end_time': '10.58.33'},
    # PN11
    {'file': 'PN11-1.edf', 'reg_start': '11.31.25', 'start_time': '13.37.19', 'end_time': '13.38.14'},
    # PN12
    {'file': 'PN12-1.2.edf', 'reg_start': '15.51.31', 'start_time': '16.13.23', 'end_time': '16.14.26'},
    {'file': 'PN12-1.2.edf', 'reg_start': '15.51.31', 'start_time': '18.31.01', 'end_time': '18.32.09'},
    {'file': 'PN12-3.edf', 'reg_start': '08.42.35', 'start_time': '08.55.27', 'end_time': '08.57.03'},
    {'file': 'PN12-4.edf', 'reg_start': '15.59.19', 'start_time': '18.42.51', 'end_time': '18.43.54'},
    # PN13
    {'file': 'PN13-1.edf', 'reg_start': '08.24.28', 'start_time': '10.22.10', 'end_time': '10.22.58'},
    {'file': 'PN13-2.edf', 'reg_start': '06.55.02', 'start_time': '08.55.51', 'end_time': '08.56.56'},
    {'file': 'PN13-3.edf', 'reg_start': '12.00.01', 'start_time': '14.05.54', 'end_time': '14.08.25'},
    # PN14
    {'file': 'PN14-1.edf', 'reg_start': '11.44.58', 'start_time': '13.46.00', 'end_time': '13.46.27'},
    {'file': 'PN14-2.edf', 'reg_start': '15.50.13', 'start_time': '17.54.52', 'end_time': '17.55.04'},
    {'file': 'PN14-3.edf', 'reg_start': '16.17.45', 'start_time': '21.10.05', 'end_time': '21.10.46'},
    {'file': 'PN14-4.edf', 'reg_start': '14.18.30', 'start_time': '15.49.33', 'end_time': '15.50.56'},
    # PN16
    {'file': 'PN16-1.edf', 'reg_start': '20.45.21', 'start_time': '22.45.05', 'end_time': '22.47.08'},
    {'file': 'PN16-2.edf', 'reg_start': '00.53.55', 'start_time': '03.16.49', 'end_time': '03.18.36'},
    # PN17
    {'file': 'PN17-1.edf', 'reg_start': '20.14.28', 'start_time': '22.34.48', 'end_time': '22.35.58'},
    {'file': 'PN17-2.edf', 'reg_start': '13.52.18', 'start_time': '16.01.09', 'end_time': '16.02.32'},
]


def seizure_offsets(edf_name):
    """``[(onset_s, offset_s), ...]`` of one recording, from ``SEIZURE_RECORDS``."""
    def delta(t, ref):
        h, m, s = (int(v) for v in t.replace(":", ".").split("."))
        rh, rm, rs = (int(v) for v in ref.replace(":", ".").split("."))
        if h < rh:
            h += 24
        return (h - rh) * 3600 + (m - rm) * 60 + (s - rs)

    return [(delta(r["start_time"], r["reg_start"]), delta(r["end_time"], r["reg_start"]))
            for r in SEIZURE_RECORDS if r["file"] == edf_name]


def segment_plan(n_samples, offsets):
    """``[(start_sample, label), ...]``: regular windows, then the seizure pass."""
    fs, width = TARGET_SFREQ, WINDOW_SEC * TARGET_SFREQ
    spans = [(lo * fs, hi * fs) for lo, hi in offsets]
    plan = []
    for i in range(0, n_samples - width + 1, width):
        label = int(any(i < a < i + width or i < b < i + width for a, b in spans))
        plan.append((i, label))
    for a, b in spans:
        for i in range(max(0, a - fs), min(n_samples, b + fs), SEIZURE_STRIDE_SEC * fs):
            if i + width <= n_samples:
                plan.append((i, 1))
    return plan


def pick_channels(raw):
    """The 29 shared channels in canonical order, or None when one is missing."""
    available = {}
    for name in raw.ch_names:
        key = name.upper().replace("EEG", "").replace(" ", "").strip()
        available.setdefault(key, name)
    picks = [available.get(target) for target in CHANNELS_29]
    return None if any(p is None for p in picks) else picks


def load_recording(edf):
    """``(29, T)`` float32 volts at 200 Hz, or None when a channel is missing."""
    raw = mne.io.read_raw_edf(edf, preload=True, verbose="ERROR")
    picks = pick_channels(raw)
    if picks is None:
        return None
    raw.pick(picks)
    raw.reorder_channels(picks)
    raw.filter(l_freq=0.1, h_freq=75.0, verbose="ERROR")
    raw.notch_filter(50.0, verbose="ERROR")
    raw.resample(TARGET_SFREQ, verbose="ERROR")
    return raw.get_data().astype(np.float32)


def windows_of(edf):
    """``[(name, x, label), ...]`` for one recording, or None when skipped."""
    data = load_recording(edf)
    if data is None:
        return None
    width = WINDOW_SEC * TARGET_SFREQ
    plan = segment_plan(data.shape[1], seizure_offsets(edf.name))
    return [(f"{edf.stem}_{n}", data[:, i:i + width], label)
            for n, (i, label) in enumerate(plan)]


def split_participant(segments, rng):
    """``{"train": [...], "val": [...]}`` for one non-test participant."""
    by_label = {}
    for seg in segments:                       # first-occurrence order of classes
        by_label.setdefault(seg[2], []).append(seg)
    out = {"train": [], "val": []}
    for group in by_label.values():
        rng.shuffle(group)
        cut = int(len(group) * TRAIN_FRACTION)
        out["train"].extend(group[:cut])
        out["val"].extend(group[cut:])
    return out


def is_test(subject):
    return int(subject[2:]) > TEST_ABOVE


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw_root", default=None,
                    help="directory holding PN00/ ... (default: CHORD_RAW_ROOT/Siena)")
    ap.add_argument("--out_root", default=None,
                    help="destination for the splits (default: CHORD_DATA_ROOT/Siena)")
    args = ap.parse_args()

    src = raw_dir("Siena", args.raw_root)
    dst = out_dir("Siena", args.out_root)
    subjects = sorted((p for p in src.glob("PN*") if p.is_dir()),
                      key=lambda p: p.name.upper())
    if not subjects:
        raise SystemExit(f"no PNxx directories under {src}")

    rng = random.Random(SEED)
    counts = Counter()
    for subj_dir in subjects:
        subj = subj_dir.name.upper()
        segments = []
        for edf in sorted(subj_dir.glob("*.edf")):
            got = windows_of(edf)
            if got is None:
                counts["skipped_files"] += 1
                print(f"[{subj}] {edf.name}: one of the 29 channels is missing, skipped")
                continue
            segments.extend(got)

        splits = ({"test": segments} if is_test(subj)
                  else split_participant(segments, rng))
        for split, items in splits.items():
            for name, x, y in items:
                write_split(dst, split, name, {"X": x, "y": int(y)})
                counts[split] += 1
                counts[f"{split}_seizure"] += int(y)

    for split in ("train", "val", "test"):
        print(f"[Siena] {split:5s} {counts[split]:6d} windows, "
              f"{counts[f'{split}_seizure']} labelled seizure")
    print(f"Completed: {dst}")


if __name__ == "__main__":
    main()
