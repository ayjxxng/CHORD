"""Preprocess SEED-V (five-class emotion recognition).

One-second windows at 200 Hz, with each session partitioned into its first, middle and
final five trials for training, validation and testing.

Each recording drops M1, M2, VEO and HEO, keeping the 62 EEG channels in CHANNELS order.
A recording that lacks one of these channels gets it by spherical-spline interpolation
from the others (standard 10-20 positions; CB1/CB2 are placed at PO9/PO10), so every
window has 62 channels. Recordings are then resampled to 200 Hz, band-passed at
0.3-75 Hz and cut per trial into non-overlapping 1-second windows (in µV). Where a
session is released both as ``<subject>_<session>_<date>.cnt`` and as
``..._repaired.cnt``, the repaired file is used.

Layout
    <raw_root>/EEG_raw/1_1_20180804.cnt, ...    (or the .cnt files directly in <raw_root>)
    <out_root>/{train,val,test}/1_1_0_0.pkl -> {"X": (62, 200) float32, "y": 0..4}
    (file name: subject_session_trial_window)

References
    Liu et al. (2022). Comparing recognition performance and robustness of multimodal
        deep learning models for multimodal emotion recognition.
        IEEE Trans. Cognitive and Developmental Systems 14(2):715-729.
    Wang et al. (2025). CBraMod: A Criss-Cross Brain Foundation Model for EEG
        Decoding. ICLR 2025.                    [5:5:5 trial split, 1 s]
    Zhou et al. (2025). CSBrain: A Cross-scale Spatiotemporal Brain Foundation
        Model for EEG Decoding. NeurIPS 2025.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from conf.config import out_dir, raw_dir  # noqa: E402

import argparse
import pickle
import numpy as np
import mne
from pathlib import Path

USELESS_CH = ['M1', 'M2', 'VEO', 'HEO']
WINDOW_SIZE = 200  # 1 s at 200 Hz

# Output channel order; matches chord/conf/config.py DOWNSTREAM['SEED_V']['ch_names'].
CHANNELS = [
    'FP1', 'FPZ', 'FP2', 'AF3', 'AF4', 'F7', 'F5', 'F3', 'F1',
    'FZ', 'F2', 'F4', 'F6', 'F8', 'FT7', 'FC5', 'FC3', 'FC1',
    'FCZ', 'FC2', 'FC4', 'FC6', 'FT8', 'T7', 'C5', 'C3', 'C1',
    'CZ', 'C2', 'C4', 'C6', 'T8', 'TP7', 'CP5', 'CP3', 'CP1',
    'CPZ', 'CP2', 'CP4', 'CP6', 'TP8', 'P7', 'P5', 'P3', 'P1',
    'PZ', 'P2', 'P4', 'P6', 'P8', 'PO7', 'PO5', 'PO3', 'POZ',
    'PO4', 'PO6', 'PO8', 'CB1', 'O1', 'OZ', 'O2', 'CB2',
]

# Names under which CB1/CB2 are looked up in the standard 10-20 montage.
POSITION_ALIASES = {'CB1': 'PO9', 'CB2': 'PO10'}

TRIALS_OF_SESSIONS = {
    '1': {
        'start': [30, 132, 287, 555, 773, 982, 1271, 1628, 1730, 2025, 2227, 2435, 2667, 2932, 3204],
        'end':   [102, 228, 524, 742, 920, 1240, 1568, 1697, 1994, 2166, 2401, 2607, 2901, 3172, 3359],
    },
    '2': {
        'start': [30, 299, 548, 646, 836, 1000, 1091, 1392, 1657, 1809, 1966, 2186, 2333, 2490, 2741],
        'end':   [267, 488, 614, 773, 967, 1059, 1331, 1622, 1777, 1908, 2153, 2302, 2428, 2709, 2817],
    },
    '3': {
        'start': [30, 353, 478, 674, 825, 908, 1200, 1346, 1451, 1711, 2055, 2307, 2457, 2726, 2888],
        'end':   [321, 418, 643, 764, 877, 1147, 1284, 1418, 1679, 1996, 2275, 2425, 2664, 2857, 3066],
    },
}

LABELS_OF_SESSIONS = {
    '1': [4, 1, 3, 2, 0, 4, 1, 3, 2, 0, 4, 1, 3, 2, 0],
    '2': [2, 1, 3, 0, 4, 4, 0, 3, 2, 1, 3, 4, 1, 2, 0],
    '3': [2, 1, 3, 0, 4, 4, 0, 3, 2, 1, 3, 4, 1, 2, 0],
}

TRIAL_SPLIT = {
    'train': range(0, 5),
    'val':   range(5, 10),
    'test':  range(10, 15),
}


def parse_cnt_info(path: Path):
    parts = path.stem.split('_')
    if len(parts) < 2:
        return None
    try:
        subj = int(parts[0])
        session = parts[1]
        if session not in ('1', '2', '3'):
            return None
        return subj, session
    except ValueError:
        return None


def should_skip(path: Path, repaired_set: set) -> bool:
    if '_repaired' in path.stem:
        return False
    info = parse_cnt_info(path)
    if info is None:
        return True
    subj, session = info
    return (subj, session) in repaired_set


def trial_to_split(trial_idx: int) -> str:
    for sp, rng in TRIAL_SPLIT.items():
        if trial_idx in rng:
            return sp
    raise ValueError(f'trial {trial_idx} not in any split')


def interpolate_missing(raw, missing):
    """Add the ``missing`` channels to ``raw`` by spherical-spline interpolation.

    The channels are appended as zeros, marked bad and interpolated from the
    remaining channels using standard 10-20 positions. Operates in place.
    """
    fill = mne.io.RawArray(
        np.zeros((len(missing), raw.n_times)),
        mne.create_info(list(missing), sfreq=raw.info['sfreq'], ch_types=['eeg'] * len(missing)),
        verbose=False,
    )
    raw.add_channels([fill], force_update_info=True)
    raw.info['bads'] = list(missing)

    aliases = {k: v for k, v in POSITION_ALIASES.items() if k in raw.ch_names}
    raw.rename_channels(aliases)
    montage = mne.channels.make_standard_montage('standard_1020')
    raw.set_montage(montage, match_case=False, on_missing='warn', verbose=False)
    raw.interpolate_bads(reset_bads=True, verbose=False)
    raw.rename_channels({v: k for k, v in aliases.items()})
    return raw


def load_recording(cnt_path: Path) -> np.ndarray:
    """Raw .cnt -> (62, n_times) float32 µV at 200 Hz in CHANNELS order."""
    raw = mne.io.read_raw_cnt(str(cnt_path), preload=True, verbose=False)
    to_drop = [ch for ch in USELESS_CH if ch in raw.ch_names]
    if to_drop:
        raw.drop_channels(to_drop)
    extra = [ch for ch in raw.ch_names if ch not in CHANNELS]
    if extra:
        raise ValueError(f'unexpected channels {extra}')
    missing = [ch for ch in CHANNELS if ch not in raw.ch_names]
    if missing:
        interpolate_missing(raw, missing)
    raw.resample(200, verbose=False)
    raw.filter(l_freq=0.3, h_freq=75, verbose=False)
    raw.reorder_channels(CHANNELS)
    return raw.get_data(units='uV').astype(np.float32)


def process_file(cnt_path: Path, out: Path, counts: dict) -> None:
    info = parse_cnt_info(cnt_path)
    if info is None:
        return
    subj, session = info

    try:
        data = load_recording(cnt_path)
    except Exception as e:
        print(f'  ERROR loading {cnt_path.name}: {e}')
        return

    ts = TRIALS_OF_SESSIONS[session]
    labels = LABELS_OF_SESSIONS[session]

    for trial_idx in range(15):
        start_samp = ts['start'][trial_idx] * 200
        end_samp   = ts['end'][trial_idx] * 200
        if end_samp > data.shape[1]:
            print(f'    WARNING: trial {trial_idx} end={end_samp} > {data.shape[1]}, clipping')
            end_samp = data.shape[1]
        trial_data = data[:, start_samp:end_samp]
        label = labels[trial_idx]
        sp = trial_to_split(trial_idx)

        n_windows = trial_data.shape[1] // WINDOW_SIZE
        for w in range(n_windows):
            seg = trial_data[:, w * WINDOW_SIZE:(w + 1) * WINDOW_SIZE]
            out_name = f'{subj}_{session}_{trial_idx}_{w}.pkl'
            dst = out / sp / out_name
            dst.parent.mkdir(parents=True, exist_ok=True)
            with open(dst, 'wb') as f:
                pickle.dump({'X': seg, 'y': label}, f)
            counts[sp] += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--raw_root', default=None,
                    help='directory holding EEG_raw/*.cnt (default: CHORD_RAW_ROOT/SEED_V)')
    ap.add_argument('--out_root', default=None,
                    help='destination for the splits (default: CHORD_DATA_ROOT/SEED_V)')
    args = ap.parse_args()

    root = raw_dir('SEED_V', args.raw_root)
    src = root / 'EEG_raw' if (root / 'EEG_raw').is_dir() else root
    out = out_dir('SEED_V', args.out_root)

    all_files = sorted(src.glob('*.cnt'))
    if not all_files:
        raise SystemExit(f'no .cnt recordings under {src}')
    repaired_set = set()
    for f in all_files:
        if '_repaired' in f.stem:
            info = parse_cnt_info(f)
            if info:
                repaired_set.add(info)
    counts = {'train': 0, 'val': 0, 'test': 0}
    for cnt_path in all_files:
        if should_skip(cnt_path, repaired_set):
            continue
        process_file(cnt_path, out, counts)

    print('[SEED_V] windows ' + ' / '.join(f'{s} {n}' for s, n in counts.items()))
    print(f'Completed: {out}')


if __name__ == '__main__':
    main()
