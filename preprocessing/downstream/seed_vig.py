"""Preprocess SEED-VIG (continuous vigilance estimation).

Seventeen channels at 200 Hz cut into non-overlapping 8-second windows, one per PERCLOS
label; the signal is stored as released, without filtering, as in CBraMod. The target is
the PERCLOS vigilance index. The 23 recordings are ordered by file name, and the first
15 / the next 4 / the last 4 form the training, validation and test sets, as in
CBraMod.

Layout
    <raw_root>/Raw_Data/<recording>.mat         EEG.data (1416000, 17) at 200 Hz
    <raw_root>/perclos_labels/<recording>.mat   perclos (885, 1)
    <out_root>/{train,val,test}/S01_0000.pkl -> {"X": (17, 1600) float32, "y": float}
        (S01 ... S23: position of the recording in file-name order)

References
    Zheng & Lu (2017). A multimodal approach to estimating vigilance using EEG and
        forehead EOG. Journal of Neural Engineering 14(2):026017.
    Wang et al. (2025). CBraMod: A Criss-Cross Brain Foundation Model for EEG
        Decoding. ICLR 2025.                    [no filtering, 15/4/4 split]
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from conf.config import out_dir, raw_dir  # noqa: E402

import argparse
import pickle
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import scipy.io

SFREQ   = 200
WIN_LEN = 1600   # 8 s × 200 Hz

# PERCLOS thresholds (Zheng & Lu, 2017)
AWAKE_THR  = 0.35
DROWSY_THR = 0.70


def perclos_to_class(p: float) -> int:
    if p < AWAKE_THR:
        return 0   # awake
    elif p < DROWSY_THR:
        return 1   # tired
    else:
        return 2   # drowsy


# Positions of the recordings in file-name order, as in CBraMod.
SPLITS = {'train': range(0, 15), 'val': range(15, 19), 'test': range(19, 23)}


def process_subject(args):
    name, number, src_eeg, src_lbl, dst_dir, task = args
    eeg_path = Path(src_eeg) / name
    lbl_path = Path(src_lbl) / name

    d    = scipy.io.loadmat(str(eeg_path))
    data = d['EEG'][0, 0]['data'].astype(np.float64).T   # (17, 1416000)
    pc   = scipy.io.loadmat(str(lbl_path))['perclos'].flatten()   # (885,)

    # The signal is used as released (no filtering).
    data = data.astype(np.float32)

    saved = 0
    for win_idx, p_val in enumerate(pc):
        seg = data[:, win_idx * WIN_LEN:(win_idx + 1) * WIN_LEN]
        if seg.shape[1] < WIN_LEN:
            continue   # skip trailing incomplete window
        y = float(p_val) if task == 'regression' else perclos_to_class(float(p_val))
        dst_path = Path(dst_dir) / f'S{number:02d}_{win_idx:04d}.pkl'
        with open(dst_path, 'wb') as f:
            pickle.dump({'X': seg, 'y': y}, f)
        saved += 1

    return saved


def main(raw_root: Path, out: Path, task: str, workers: int):
    src_eeg = raw_root / 'Raw_Data'
    src_lbl = raw_root / 'perclos_labels'

    recordings = sorted(f.name for f in src_eeg.glob('*.mat'))
    if len(recordings) != 23:
        raise SystemExit(f'expected 23 .mat recordings under {src_eeg}, '
                         f'found {len(recordings)}')

    split_map = {name: sp for sp, positions in SPLITS.items()
                 for name in (recordings[i] for i in positions)}
    # Pre-create output dirs
    for sp in ('train', 'val', 'test'):
        (out / sp).mkdir(parents=True, exist_ok=True)

    jobs = [(name, i + 1, src_eeg, src_lbl, out / split_map[name], task)
            for i, name in enumerate(recordings)]

    counts = {'train': 0, 'val': 0, 'test': 0}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(process_subject, j): j for j in jobs}
        for fut in as_completed(futs):
            n = fut.result()
            sp = split_map[futs[fut][0]]
            counts[sp] += n

    print('[SEED_VIG] windows ' + ' / '.join(f'{s} {n}' for s, n in counts.items()))
    print(f'Completed: {out}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--raw_root', type=Path, default=None,
                   help='directory holding Raw_Data/ and perclos_labels/ '
                        '(default: CHORD_RAW_ROOT/SEED_VIG)')
    p.add_argument('--out_root', type=Path, default=None,
                   help='destination for the splits (default: CHORD_DATA_ROOT/SEED_VIG)')
    p.add_argument('--task', choices=['regression', 'classify'],
                   default='regression',
                   help='regression: y=PERCLOS float; classify: y=3-class int')
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    main(raw_dir('SEED_VIG', args.raw_root), out_dir('SEED_VIG', args.out_root),
         args.task, args.workers)
