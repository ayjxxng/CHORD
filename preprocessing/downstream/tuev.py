"""Preprocess TUEV (six-class clinical event classification).

Each annotated event becomes one 5-second window at 200 Hz: the 1-second event
plus 2 seconds of context on either side. Events are read from the ``.rec`` file
beside each recording, one ``channel,start,stop,label`` line per event. As in
BIOT, LaBraM and CBraMod, the recording is concatenated with itself three times
and windows are cut from the middle copy, so the context of an event near either
edge of the recording wraps around to the other end.

Signals are band-passed at 0.3-75 Hz and notch-filtered at 60 Hz at the
recording's own sampling rate, then resampled to 200 Hz and stored in
microvolts as float32.

Montage (``--montage``)
    bipolar   16 TCP ("double banana") derivations, written to ``--out_root``
              (default ``CHORD_DATA_ROOT/TUEV``), which is the layout the model
              reads. A recording needs only the 16 electrodes the pairs use.
    unipolar  the 23 referential channels in ``CHANNEL_ORDER``, written to
              ``--unipolar_root`` (default ``CHORD_DATA_ROOT/TUEV_unipolar``).
              A recording must carry exactly these 23 channels or it is skipped.
    both      both of the above from one pass over the recordings.

Split (as in CBraMod)
    The participant folders of the released training set are sorted; the first
    80 % form the training split and the rest the validation split. The released
    evaluation set is the test split.

Output
    ``<root>/{train,val,test}/<recording>-<event index>.pkl`` holding
    ``{"signal": (C, 1000) float32, "offending_channel": (1,), "label": (1,)}``.
    Labels are 1-6 (spsw, gped, pled, eyem, artf, bckg); the loader subtracts
    one. ``offending_channel`` is kept for format compatibility and set to 0.

References
    Obeid & Picone (2016). The Temple University Hospital EEG Data Corpus.
        Frontiers in Neuroscience 10:196.
    Yang et al. (2023). BIOT: Biosignal Transformer for Cross-data Learning in the Wild.
        NeurIPS 2023.                                    [16-channel TCP montage, windows]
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
CONTEXT_SEC = 2                     # per side, around the 1-second event
TRAIN_FRAC = 0.8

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


def assign_splits(root):
    """Sorted participant folders of the training release: first 80 % train, rest val."""
    participants = sorted(p.name for p in (root / 'train').iterdir() if p.is_dir())
    cut = int(len(participants) * TRAIN_FRAC)
    assign = {p: 'train' for p in participants[:cut]}
    assign.update({p: 'val' for p in participants[cut:]})
    return assign, participants


def read_events(rec_path):
    """``(start_s, stop_s, label)`` per line of a ``.rec`` file."""
    out = []
    for line in rec_path.read_text(errors='ignore').splitlines():
        parts = line.strip().split(',')
        if len(parts) < 4:
            continue
        out.append((float(parts[1]), float(parts[2]), int(float(parts[3]))))
    return out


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


def build_events(signals, events, width):
    """Yield ``(window, label)`` per event, wrapping at the recording's edges."""
    offset = signals.shape[1]
    tripled = np.concatenate([signals, signals, signals], axis=1)
    pad = CONTEXT_SEC * TARGET_SFREQ

    for start_s, _stop_s, label in events:
        start = int(start_s * TARGET_SFREQ)
        lo = offset + start - pad
        window = tripled[:, lo:lo + width]
        if window.shape[1] != width:                 # recording shorter than a window
            continue
        yield window, label


def process_one(job):
    edf_path, split, out_roots, montages = job
    edf_path = Path(edf_path)
    rec_path = edf_path.with_suffix('.rec')
    if not rec_path.exists():
        return {'file': edf_path.name, 'skip': 'no .rec file', 'events': 0}

    events = read_events(rec_path)
    raw, why = load_recording(edf_path)
    if raw is None:
        return {'file': edf_path.name, 'skip': why, 'events': len(events)}

    names = raw.ch_names
    data = raw.get_data(units='uV').astype(np.float32)
    width = (2 * CONTEXT_SEC + 1) * TARGET_SFREQ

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
        for idx, (window, label) in enumerate(build_events(sig, events, width)):
            sample = {'signal': window,
                      'offending_channel': np.array([0.0]),
                      'label': np.array([float(label)])}
            with open(dest / f'{edf_path.stem}-{idx}.pkl', 'wb') as fh:
                pickle.dump(sample, fh)
            written[montage] += 1

    return {'file': edf_path.name, 'skip': None, 'events': len(events),
            'uni_skip': uni_skip, **written}


def main():
    ap = argparse.ArgumentParser(
        description="Build TUEV six-class event windows and its train/val/test splits.")
    ap.add_argument("--raw_root", default=None,
                    help="TUEV release: the corpus root holding edf/, or edf/ itself, "
                         "with train/ and eval/ (default: CHORD_RAW_ROOT/TUEV)")
    ap.add_argument("--out_root", default=None,
                    help="destination of the bipolar splits (default: CHORD_DATA_ROOT/TUEV)")
    ap.add_argument("--unipolar_root", default=None,
                    help="destination of the unipolar splits "
                         "(default: CHORD_DATA_ROOT/TUEV_unipolar)")
    ap.add_argument("--montage", default="bipolar", choices=["bipolar", "unipolar", "both"])
    ap.add_argument("--n_jobs", type=int, default=1, help="recordings processed in parallel")
    ap.add_argument("--dry_run", action="store_true",
                    help="report the split and the event counts without writing")
    args = ap.parse_args()

    root = edf_root(raw_dir("TUEV", args.raw_root))
    for sub in ('train', 'eval'):
        if not (root / sub).is_dir():
            raise SystemExit(f"expected {root / sub} in the TUEV release")

    montages = ['unipolar', 'bipolar'] if args.montage == 'both' else [args.montage]
    out_roots = {'bipolar': out_dir("TUEV", args.out_root),
                 'unipolar': (Path(args.unipolar_root) if args.unipolar_root
                              else OUT_ROOT / "TUEV_unipolar")}

    assign, participants = assign_splits(root)
    n_train = sum(v == 'train' for v in assign.values())
    print(f"[TUEV] {len(participants)} training-release participants -> "
          f"train {n_train} / val {len(participants) - n_train}; eval release -> test")

    roots = {k: str(v) for k, v in out_roots.items()}
    jobs = [(str(edf), assign[edf.parent.name], roots, montages)
            for edf in sorted((root / 'train').glob('*/*.edf'))]
    n_trainval = len(jobs)
    jobs += [(str(edf), 'test', roots, montages)
             for edf in sorted((root / 'eval').glob('*/*.edf'))]
    print(f"[TUEV] {n_trainval} train/val recordings + {len(jobs) - n_trainval} eval")

    if args.dry_run:
        total = sum(len(read_events(Path(j[0]).with_suffix('.rec'))) for j in jobs)
        print(f"[TUEV] {total} annotated events; dry run, nothing written")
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
        print(f"[TUEV] {montage}: {n} windows ({per_split}) -> {out_roots[montage]}")
    for r in results:
        if r['skip']:
            print(f"[TUEV] skipped {r['file']} ({r['events']} events): {r['skip']}")
        elif 'unipolar' in montages and r.get('uni_skip'):
            print(f"[TUEV] unipolar skipped {r['file']} ({r['events']} events): "
                  f"{r['uni_skip']}")


if __name__ == "__main__":
    main()
