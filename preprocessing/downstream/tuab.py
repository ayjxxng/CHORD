"""Preprocess TUAB (binary abnormality detection).

Each recording is cut into non-overlapping 10-second windows at 200 Hz; a
trailing remainder shorter than a window is dropped. The label is 1 for
recordings in the ``abnormal`` folders and 0 for those in the ``normal`` folders.

Signals are band-passed at 0.3-75 Hz and notch-filtered at 60 Hz at the
recording's own sampling rate, then resampled to 200 Hz and stored in
microvolts as float32. Only the ``01_tcp_ar`` recordings are read.

Montage (``--montage``)
    bipolar   16 TCP ("double banana") derivations, written to ``--out_root``
              (default ``CHORD_DATA_ROOT/TUAB``), which is the layout the model
              reads. A recording needs only the 16 electrodes the pairs use.
    unipolar  the 23 referential channels in ``CHANNEL_ORDER``, written to
              ``--unipolar_root`` (default ``CHORD_DATA_ROOT/TUAB_unipolar``).
              A recording must carry exactly these 23 channels or it is skipped.
    both      both of the above from one pass over the recordings.

Split (as in CBraMod)
    Participant IDs in ``train/abnormal`` and ``train/normal`` are sorted
    separately; the first 80 % of each folder form the training split and the
    rest the validation split. The released evaluation set is the test split.

Output
    ``<root>/{train,val,test}/<recording>_<window index>.pkl`` holding
    ``{"X": (C, 2000) float32, "y": int}``.

References
    Obeid & Picone (2016). The Temple University Hospital EEG Data Corpus.
        Frontiers in Neuroscience 10:196.
    Wang et al. (2025). CBraMod: A Criss-Cross Brain Foundation Model for EEG
        Decoding. ICLR 2025.             [0.3-75 Hz + 60 Hz notch, 200 Hz, split]
"""
# Adapted from LaBraM (https://github.com/935963004/LaBraM), MIT License
# (THIRD_PARTY_LICENSES/LaBraM-MIT.txt), which builds on BIOT
# (https://github.com/ycq091044/BIOT), MIT License (THIRD_PARTY_LICENSES/BIOT-MIT.txt).
import argparse
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import mne
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conf.config import OUT_ROOT, out_dir, raw_dir  # noqa: E402

TARGET_SFREQ = 200
WINDOW = 2000                       # 10 s at 200 Hz
TRAIN_FRAC = 0.8
CHANNEL_STD = '01_tcp_ar'
LABEL_DIRS = (('abnormal', 1), ('normal', 0))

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
TCP_SOURCES = sorted({c for pair in TCP_PAIRS for c in pair})


def edf_root(raw):
    """Directory holding ``train/`` and ``eval/``: ``<raw>/edf`` if present, else ``<raw>``."""
    return raw / 'edf' if (raw / 'edf').is_dir() else raw


def participants(folder):
    """Sorted participant IDs of the recordings in one release folder."""
    return sorted({f.split('_')[0] for f in os.listdir(folder) if f.endswith('.edf')})


def assign_splits(root):
    """``{(label_dir, participant): split}``: per label folder, first 80 % train, rest val."""
    assign, counts = {}, {}
    for label_dir, _ in LABEL_DIRS:
        subs = participants(root / 'train' / label_dir / CHANNEL_STD)
        cut = int(len(subs) * TRAIN_FRAC)
        assign.update({(label_dir, s): 'train' for s in subs[:cut]})
        assign.update({(label_dir, s): 'val' for s in subs[cut:]})
        counts[label_dir] = (len(subs), cut, len(subs) - cut)
    return assign, counts


def load_recording(edf_path):
    """Filtered 200 Hz recording, or ``(None, reason)``."""
    try:
        raw = mne.io.read_raw_edf(edf_path, preload=True, verbose='ERROR')
    except Exception as exc:
        return None, f'unreadable: {type(exc).__name__}: {exc}'

    raw.drop_channels([c for c in DROP_CHANNELS if c in raw.ch_names])
    if not set(TCP_SOURCES).issubset(raw.ch_names):
        missing = sorted(set(TCP_SOURCES) - set(raw.ch_names))
        return None, f'TCP electrodes missing: {missing}'

    raw.filter(l_freq=0.3, h_freq=75.0, verbose='ERROR')
    raw.notch_filter(60.0, verbose='ERROR')          # US power line
    raw.resample(TARGET_SFREQ, verbose='ERROR')
    return raw, None


def process_one(job):
    edf_path, split, label, out_roots, montages = job
    edf_path = Path(edf_path)

    raw, why = load_recording(edf_path)
    if raw is None:
        return {'file': edf_path.name, 'skip': why}

    names = raw.ch_names
    data = raw.get_data(units='uV').astype(np.float32)

    signals = {}
    uni_skip = None
    if 'unipolar' in montages:
        if sorted(names) == sorted(CHANNEL_ORDER):
            signals['unipolar'] = data[[names.index(c) for c in CHANNEL_ORDER]]
        else:
            missing = sorted(set(CHANNEL_ORDER) - set(names))
            extra = sorted(set(names) - set(CHANNEL_ORDER))
            uni_skip = f'not the 23 standard channels (missing {missing}, extra {extra})'
    if 'bipolar' in montages:
        signals['bipolar'] = np.stack([data[names.index(a)] - data[names.index(b)]
                                       for a, b in TCP_PAIRS])

    written = {'unipolar': 0, 'bipolar': 0}
    for montage, sig in signals.items():
        dest = Path(out_roots[montage]) / split
        for i in range(sig.shape[1] // WINDOW):
            with open(dest / f'{edf_path.stem}_{i}.pkl', 'wb') as fh:
                pickle.dump({'X': sig[:, i * WINDOW:(i + 1) * WINDOW], 'y': label}, fh)
            written[montage] += 1

    return {'file': edf_path.name, 'skip': None, 'uni_skip': uni_skip,
            'n_windows': data.shape[1] // WINDOW, **written}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw_root", default=None,
                    help="TUAB release: the corpus root holding edf/, or edf/ itself, "
                         "with train/ and eval/ (default: CHORD_RAW_ROOT/TUAB)")
    ap.add_argument("--out_root", default=None,
                    help="destination of the bipolar splits (default: CHORD_DATA_ROOT/TUAB)")
    ap.add_argument("--unipolar_root", default=None,
                    help="destination of the unipolar splits "
                         "(default: CHORD_DATA_ROOT/TUAB_unipolar)")
    ap.add_argument("--montage", default="bipolar", choices=["bipolar", "unipolar", "both"])
    ap.add_argument("--n_jobs", type=int, default=1, help="recordings processed in parallel")
    ap.add_argument("--dry_run", action="store_true",
                    help="report the split without writing")
    args = ap.parse_args()

    root = edf_root(raw_dir("TUAB", args.raw_root))
    for sub in ('train', 'eval'):
        for label_dir, _ in LABEL_DIRS:
            if not (root / sub / label_dir / CHANNEL_STD).is_dir():
                raise SystemExit(f"expected {root / sub / label_dir / CHANNEL_STD} "
                                 f"in the TUAB release")

    montages = ['unipolar', 'bipolar'] if args.montage == 'both' else [args.montage]
    out_roots = {'bipolar': out_dir("TUAB", args.out_root),
                 'unipolar': (Path(args.unipolar_root) if args.unipolar_root
                              else OUT_ROOT / "TUAB_unipolar")}

    assign, counts = assign_splits(root)
    for label_dir, (n, n_tr, n_va) in counts.items():
        print(f"[TUAB] train/{label_dir}: {n} participants -> train {n_tr} / val {n_va}")

    roots = {k: str(v) for k, v in out_roots.items()}
    jobs = []
    for label_dir, label in LABEL_DIRS:
        for edf in sorted((root / 'train' / label_dir / CHANNEL_STD).glob('*.edf')):
            split = assign[(label_dir, edf.name.split('_')[0])]
            jobs.append((str(edf), split, label, roots, montages))
    n_trainval = len(jobs)
    for label_dir, label in LABEL_DIRS:
        for edf in sorted((root / 'eval' / label_dir / CHANNEL_STD).glob('*.edf')):
            jobs.append((str(edf), 'test', label, roots, montages))
    print(f"[TUAB] {n_trainval} train/val recordings + {len(jobs) - n_trainval} eval")

    if args.dry_run:
        print("[TUAB] dry run, nothing written")
        return

    for montage in montages:
        for split in ('train', 'val', 'test'):
            (out_roots[montage] / split).mkdir(parents=True, exist_ok=True)

    with Pool(processes=args.n_jobs) as pool:
        results = list(tqdm(pool.imap(process_one, jobs), total=len(jobs)))

    for montage in montages:
        n = sum(r.get(montage, 0) for r in results)
        per_split = ' / '.join(
            f"{s} {len(os.listdir(out_roots[montage] / s))}" for s in ('train', 'val', 'test'))
        print(f"[TUAB] {montage}: {n} windows ({per_split}) -> {out_roots[montage]}")
    for r in results:
        if r['skip']:
            print(f"[TUAB] skipped {r['file']}: {r['skip']}")
        elif 'unipolar' in montages and r.get('uni_skip'):
            print(f"[TUAB] unipolar skipped {r['file']} ({r['n_windows']} windows): "
                  f"{r['uni_skip']}")


if __name__ == "__main__":
    main()
