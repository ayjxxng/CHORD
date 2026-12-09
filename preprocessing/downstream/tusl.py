"""Preprocess TUSL (three-class slowing-event classification).

Each annotated event becomes one 10-second window at 200 Hz. The corpus ships
one annotation file per event, ``<recording>_00.tse``, ``<recording>_01.tse``,
..., each marking a 10-second segment; the window starts at the annotated onset.
Only the ``01_tcp_ar`` recordings are read. Labels are bckg 0, seiz 1, slow 2.

Signals are band-passed at 0.3-75 Hz and notch-filtered at 60 Hz at the
recording's own sampling rate, then resampled to 200 Hz and stored in
microvolts as float32. A recording must carry the 23 referential channels in
``CHANNEL_ORDER`` or it is skipped.

Montage (``--montage``)
    bipolar   16 TCP ("double banana") derivations computed from the 23
              channels, written to ``--out_root`` (default
              ``CHORD_DATA_ROOT/TUSL``), which is the layout the model reads.
    unipolar  the 23 referential channels, written to ``--unipolar_root``
              (default ``CHORD_DATA_ROOT/TUSL_unipolar``).
    both      both of the above from one pass over the recordings.

Split
    The corpus defines no partition. Participants are shuffled and divided into
    training, validation and test participants in the 60/20/20 proportions of
    CSBrain.

Output
    ``<root>/{train,val,test}/<annotation file stem>.pkl`` holding
    ``{"X": (C, 2000) float32, "y": int}``.

References
    Obeid & Picone (2016). The Temple University Hospital EEG Data Corpus.
        Frontiers in Neuroscience 10:196.
    von Weltin et al. (2017). Electroencephalographic Slowing: A Source of Error
        in Automatic Seizure Detection. IEEE SPMB.
    Zhou et al. (2025). CSBrain: A Cross-scale Spatiotemporal Brain Foundation
        Model for EEG Decoding. NeurIPS 2025.            [event windows, labels, split proportions]
"""
# Adapted from LaBraM (https://github.com/935963004/LaBraM), MIT License
# (THIRD_PARTY_LICENSES/LaBraM-MIT.txt), which builds on BIOT
# (https://github.com/ycq091044/BIOT), MIT License (THIRD_PARTY_LICENSES/BIOT-MIT.txt).
import argparse
import pickle
import random
import re
import sys
from collections import Counter
from pathlib import Path

import mne
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conf.config import OUT_ROOT, out_dir, raw_dir  # noqa: E402

MONTAGE_DIR = '01_tcp_ar'
TARGET_SFREQ = 200
WINDOW_SEC = 10
SPLIT_SEED = 42
TRAIN_FRAC, VAL_FRAC = 0.6, 0.2

LABELS = {'bckg': 0, 'seiz': 1, 'slow': 2}

DROP_CHANNELS = [
    'PHOTIC-REF', 'IBI', 'BURSTS', 'SUPPR', 'EEG ROC-REF', 'EEG LOC-REF',
    'EEG EKG1-REF', 'EMG-REF', 'EEG C3P-REF', 'EEG C4P-REF', 'EEG SP1-REF',
    'EEG SP2-REF', 'EEG LUC-REF', 'EEG RLC-REF', 'EEG RESP1-REF',
    'EEG RESP2-REF', 'EEG EKG-REF', 'RESP ABDOMEN-REF', 'ECG EKG-REF',
    'PULSE RATE', 'EEG PG2-REF', 'EEG PG1-REF',
] + [f'EEG {i}-REF' for i in range(20, 129)]

CHANNEL_ORDER = [
    'EEG FP1-REF', 'EEG FP2-REF', 'EEG F3-REF', 'EEG F4-REF', 'EEG C3-REF',
    'EEG C4-REF', 'EEG P3-REF', 'EEG P4-REF', 'EEG O1-REF', 'EEG O2-REF',
    'EEG F7-REF', 'EEG F8-REF', 'EEG T3-REF', 'EEG T4-REF', 'EEG T5-REF',
    'EEG T6-REF', 'EEG A1-REF', 'EEG A2-REF', 'EEG FZ-REF', 'EEG CZ-REF',
    'EEG PZ-REF', 'EEG T1-REF', 'EEG T2-REF',
]

# TCP pairs as (anode, cathode): left temporal, right temporal, left
# parasagittal, right parasagittal chains.
TCP_PAIRS = [
    ('EEG FP1-REF', 'EEG F7-REF'), ('EEG F7-REF', 'EEG T3-REF'),
    ('EEG T3-REF', 'EEG T5-REF'), ('EEG T5-REF', 'EEG O1-REF'),
    ('EEG FP2-REF', 'EEG F8-REF'), ('EEG F8-REF', 'EEG T4-REF'),
    ('EEG T4-REF', 'EEG T6-REF'), ('EEG T6-REF', 'EEG O2-REF'),
    ('EEG FP1-REF', 'EEG F3-REF'), ('EEG F3-REF', 'EEG C3-REF'),
    ('EEG C3-REF', 'EEG P3-REF'), ('EEG P3-REF', 'EEG O1-REF'),
    ('EEG FP2-REF', 'EEG F4-REF'), ('EEG F4-REF', 'EEG C4-REF'),
    ('EEG C4-REF', 'EEG P4-REF'), ('EEG P4-REF', 'EEG O2-REF'),
]
ANODE_IDX = [CHANNEL_ORDER.index(a) for a, _ in TCP_PAIRS]
CATHODE_IDX = [CHANNEL_ORDER.index(c) for _, c in TCP_PAIRS]

_TSE = re.compile(r'^([\d.]+)\s+([\d.]+)\s+(\w+)\s')


def edf_root(raw):
    """Directory holding the participant folders: ``<raw>/edf`` if present, else ``<raw>``."""
    return raw / 'edf' if (raw / 'edf').is_dir() else raw


def read_event(tse_path):
    """``(start_s, stop_s, label)`` from an event ``.tse`` file, or None."""
    for line in tse_path.read_text(errors='ignore').splitlines():
        m = _TSE.match(line)
        if m and m.group(3) in LABELS:
            return float(m.group(1)), float(m.group(2)), m.group(3)
    return None


def events_of(recording):
    """Per-event annotation files of one recording, in file-number order."""
    return sorted(recording.parent.glob(f'{recording.stem}_[0-9][0-9].tse'))


def assign_splits(subjects):
    """Sorted participants, shuffled with ``SPLIT_SEED`` and cut 6:2:2."""
    subs = sorted(subjects)
    random.Random(SPLIT_SEED).shuffle(subs)
    n_train = int(len(subs) * TRAIN_FRAC)
    n_val = int(len(subs) * VAL_FRAC)
    assign = {s: 'train' for s in subs[:n_train]}
    assign.update({s: 'val' for s in subs[n_train:n_train + n_val]})
    assign.update({s: 'test' for s in subs[n_train + n_val:]})
    return assign


def load_recording(edf_path):
    """Filtered 200 Hz recording in ``CHANNEL_ORDER``, or ``(None, reason)``."""
    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose='ERROR')
    raw.drop_channels([c for c in DROP_CHANNELS if c in raw.ch_names])
    if raw.ch_names != CHANNEL_ORDER:
        if sorted(raw.ch_names) != sorted(CHANNEL_ORDER):
            return None, (f'{len(raw.ch_names)} channels, not the '
                          f'{len(CHANNEL_ORDER)} standard ones')
        raw.reorder_channels(CHANNEL_ORDER)
    raw.filter(l_freq=0.3, h_freq=75.0, verbose='ERROR')
    raw.notch_filter(60.0, verbose='ERROR')          # US power line
    raw.resample(TARGET_SFREQ, verbose='ERROR')
    return raw, None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw_root", default=None,
                    help="TUSL release: the corpus root holding edf/, or edf/ itself, "
                         "with one folder per participant (default: CHORD_RAW_ROOT/TUSL)")
    ap.add_argument("--out_root", default=None,
                    help="destination of the bipolar splits (default: CHORD_DATA_ROOT/TUSL)")
    ap.add_argument("--unipolar_root", default=None,
                    help="destination of the unipolar splits "
                         "(default: CHORD_DATA_ROOT/TUSL_unipolar)")
    ap.add_argument("--montage", default="bipolar", choices=["bipolar", "unipolar", "both"])
    ap.add_argument("--dry_run", action="store_true",
                    help="report the split and the event counts without writing")
    args = ap.parse_args()

    root = edf_root(raw_dir("TUSL", args.raw_root))
    montages = ['unipolar', 'bipolar'] if args.montage == 'both' else [args.montage]
    out_roots = {'bipolar': out_dir("TUSL", args.out_root),
                 'unipolar': (Path(args.unipolar_root) if args.unipolar_root
                              else OUT_ROOT / "TUSL_unipolar")}

    recordings = sorted(root.glob(f'*/*/{MONTAGE_DIR}/*.edf'))
    if not recordings:
        raise SystemExit(f'no {MONTAGE_DIR} recordings under {root}')
    depth = len(root.parts)
    subjects = {p.parts[depth] for p in recordings}
    assign = assign_splits(subjects)
    print(f'[TUSL] {len(subjects)} participants, {len(recordings)} recordings ({MONTAGE_DIR})')
    for split in ('train', 'val', 'test'):
        members = sorted(s for s, v in assign.items() if v == split)
        print(f'[TUSL] {split:5s} {len(members):2d} participants')

    if not args.dry_run:
        for montage in montages:
            for split in ('train', 'val', 'test'):
                (out_roots[montage] / split).mkdir(parents=True, exist_ok=True)

    width = WINDOW_SEC * TARGET_SFREQ
    counts = Counter()
    skipped = []
    for edf in tqdm(recordings):
        events = events_of(edf)
        counts['listed'] += len(events)
        if not events:
            continue
        split = assign[edf.parts[depth]]

        raw, why = load_recording(edf)
        if raw is None:
            skipped.append((edf.name, len(events), why))
            continue
        data = raw.get_data(units='uV').astype(np.float32)
        signals = {'unipolar': data, 'bipolar': data[ANODE_IDX] - data[CATHODE_IDX]}

        for tse in events:
            ev = read_event(tse)
            if ev is None:
                skipped.append((tse.name, 1, 'no parsable event line'))
                continue
            start, _stop, label = ev
            lo = int(round(start * TARGET_SFREQ))
            if data[:, lo:lo + width].shape[1] != width:
                skipped.append((tse.name, 1, 'event runs past the end of the recording'))
                continue
            if not args.dry_run:
                for montage in montages:
                    sample = {'X': signals[montage][:, lo:lo + width], 'y': LABELS[label]}
                    with open(out_roots[montage] / split / f'{tse.stem}.pkl', 'wb') as fh:
                        pickle.dump(sample, fh)
            counts[split] += 1
            counts[f'{split}_{label}'] += 1

    print(f"[TUSL] {counts['listed']} annotated events")
    for split in ('train', 'val', 'test'):
        by_label = ' '.join(f'{k} {counts[f"{split}_{k}"]}' for k in LABELS)
        print(f'[TUSL] {split:5s} {counts[split]:4d} windows ({by_label})')
    for name, n, why in skipped:
        print(f'[TUSL] skipped {name} ({n} events): {why}')
    if args.dry_run:
        print('[TUSL] dry run, nothing written')
    else:
        for montage in montages:
            print(f'[TUSL] {montage} -> {out_roots[montage]}')


if __name__ == "__main__":
    main()
