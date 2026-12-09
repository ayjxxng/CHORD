"""Preprocess Mumtaz2016 (major depressive disorder screening).

Nineteen channels at 200 Hz in 5-second windows. Each eyes-closed (EC) and eyes-open
(EO) recording is resampled from 256 Hz to 200 Hz, band-passed at 0.3-75 Hz,
notch-filtered at 50 Hz and cut into non-overlapping 5-second windows (in µV).
Task recordings are excluded. Label 0 = healthy, 1 = MDD.

Split (``--split_mode``)
    subject (default)  Participants are ordered as their file names sort. The first 20
                       healthy and 21 MDD participants form the training set, the next
                       4 and 5 the validation set, and the rest the test set.
    cbramod            The file-index cut of the CBraMod reference implementation:
                       healthy files [:40] / [40:48] / [48:], MDD files [:42] / [42:52]
                       / [52:].

Layout
    <raw_root>/H/H S1 EC.edf, <raw_root>/MDD/MDD S1 EO.edf, ...
    <out_root>/{train,val,test}/H1_EC_0_0.pkl -> {"X": (19, 1000) float32, "y": 0|1}
    (file name: participant_condition_label_window)

References
    Mumtaz et al. (2017). A wavelet-based technique to predict treatment outcome for
        major depressive disorder. PLoS ONE 12(2):e0171409.
    Wang et al. (2025). CBraMod: A Criss-Cross Brain Foundation Model for EEG
        Decoding. ICLR 2025.                     [recipe and split proportions]
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from conf.config import out_dir, raw_dir  # noqa: E402

import argparse
import os
import pickle
import re
from pathlib import Path

import mne
import numpy as np

# Channel order matches chord/conf/config.py DOWNSTREAM['Mumtaz2016']['ch_names'].
# EDF names carry the "EEG <name>-LE" wrapper.
CFG_CH_NAMES = ['Fp1', 'F3', 'C3', 'P3', 'O1', 'F7', 'T3', 'T5', 'Fz',
                'Fp2', 'F4', 'C4', 'P4', 'O2', 'F8', 'T4', 'T6', 'Cz', 'Pz']
EDF_CH = [f'EEG {n}-LE' for n in CFG_CH_NAMES]

TARGET_FS = 200
L_FREQ, H_FREQ = 0.3, 75.0
NOTCH = 50.0
WIN = 5 * TARGET_FS  # 1000 samples (5 s)

# Participants per split for --split_mode subject; the remainder goes to test.
SUBJECT_CUTS = {'H': (20, 4), 'MDD': (21, 5)}


def subj_id(fname):
    """'H S10 EC.edf' -> 'H10';  'MDD S1  EO.edf' -> 'MDD1'."""
    m = re.match(r'(MDD|H)\s+S(\d+)', fname)
    return f'{m.group(1)}{m.group(2)}'


def cond(fname):
    return 'EC' if 'EC' in fname else 'EO'


def iter_eceo(root):
    """Return deterministically sorted EC/EO recordings, excluding task files."""
    files = []
    for grp in ('H', 'MDD'):
        d = os.path.join(root, grp)
        for f in os.listdir(d):
            if not f.endswith('.edf') or 'TASK' in f:
                continue
            files.append((f, os.path.join(d, f)))
    files_H = sorted([x for x in files if 'MDD' not in x[0]], key=lambda x: x[0])
    files_MDD = sorted([x for x in files if 'MDD' in x[0]], key=lambda x: x[0])
    return files_H, files_MDD


def process_file(fullpath):
    """Raw EDF -> (n_win, 19, 1000) µV array in CFG_CH_NAMES order. None if unusable."""
    raw = mne.io.read_raw_edf(fullpath, preload=True, verbose='ERROR')
    missing = [c for c in EDF_CH if c not in raw.ch_names]
    if missing:
        print(f'  [SKIP] {os.path.basename(fullpath)}: missing channels {missing}')
        return None
    raw.pick_channels(EDF_CH, ordered=True)   # enforce cfg order
    raw.resample(TARGET_FS)
    raw.filter(l_freq=L_FREQ, h_freq=H_FREQ, verbose='ERROR')
    raw.notch_filter(NOTCH, verbose='ERROR')
    data = raw.get_data(units='uV')            # (19, N) µV
    n_win = data.shape[1] // WIN
    if n_win == 0:
        return None
    data = data[:, :n_win * WIN].reshape(19, n_win, WIN).transpose(1, 0, 2)
    return data  # (n_win, 19, 1000)


def dump_split(split_files, split_name, out_root):
    out_dir = Path(out_root) / split_name
    out_dir.mkdir(parents=True, exist_ok=True)
    n_seg = 0
    for fname, fullpath in split_files:
        y = 1 if 'MDD' in fname else 0
        arr = process_file(fullpath)
        if arr is None:
            continue
        sid, cnd = subj_id(fname), cond(fname)
        for i, win in enumerate(arr):
            with open(out_dir / f'{sid}_{cnd}_{y}_{i}.pkl', 'wb') as fout:
                pickle.dump({'X': win.astype(np.float32), 'y': int(y)}, fout)
            n_seg += 1
    return n_seg


def subject_split_files(files_H, files_MDD):
    """Assign whole participants to train/val/test.

    Participants are taken in the order their file names sort and cut at
    SUBJECT_CUTS; every recording follows its participant.
    """
    def ordered_subjects(files):
        seen = []
        for fname, _ in files:
            sid = subj_id(fname)
            if sid not in seen:
                seen.append(sid)
        return seen

    def take(files, n_train, n_val):
        subjects = ordered_subjects(files)
        tr = set(subjects[:n_train])
        va = set(subjects[n_train:n_train + n_val])
        out = {'train': [], 'val': [], 'test': []}
        for item in files:
            sid = subj_id(item[0])
            out['train' if sid in tr else 'val' if sid in va else 'test'].append(item)
        return out

    h = take(files_H, *SUBJECT_CUTS['H'])
    m = take(files_MDD, *SUBJECT_CUTS['MDD'])
    return {k: h[k] + m[k] for k in ('train', 'val', 'test')}


def cbramod_split_files(files_H, files_MDD):
    """File-index cut of the CBraMod reference implementation."""
    return {
        'train': files_H[:40] + files_MDD[:42],
        'val':   files_H[40:48] + files_MDD[42:52],
        'test':  files_H[48:] + files_MDD[52:],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--raw_root', '--root', dest='root', default=None,
                    help='directory holding H/ and MDD/ '
                         '(default: CHORD_RAW_ROOT/Mumtaz2016)')
    ap.add_argument('--out_root', '--out', dest='out', default=None,
                    help='destination for the splits (default: CHORD_DATA_ROOT/Mumtaz2016)')
    ap.add_argument('--split_mode', default='subject', choices=['subject', 'cbramod'],
                    help='subject (default): participant-level cut; '
                         'cbramod: file-index cut of the CBraMod reference code')
    args = ap.parse_args()

    root = raw_dir('Mumtaz2016', args.root)
    out = out_dir('Mumtaz2016', args.out)

    files_H, files_MDD = iter_eceo(root)
    if args.split_mode == 'cbramod':
        split = cbramod_split_files(files_H, files_MDD)
    else:
        split = subject_split_files(files_H, files_MDD)

    for name in ('train', 'val', 'test'):
        dump_split(split[name], name, out)
    print(f'Completed: {out}')


if __name__ == '__main__':
    main()
