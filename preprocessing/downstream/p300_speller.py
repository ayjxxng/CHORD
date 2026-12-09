"""Preprocess the P300 speller corpus (binary target / non-target).

Eight healthy participants copy-spelled seven five-letter words on a 6x6 matrix with ten
intensification sequences per character. Each ``.mat`` file holds one participant, with
``X`` (samples x 8 channels) and ``flash`` carrying one row per intensification (onset
sample, duration, stimulus class, target flag). One-second epochs are taken from each
flash onset, resampled to 200 samples, and labelled from the target flag (1:5 class
ratio by construction); the final, incomplete character of each participant is dropped.
The corpus ships no benchmark partition, so participants 1-5 / 6 / 7-8 form training,
validation and test.

Layout
    <raw_root>/P300S01.mat ... P300S08.mat
    <interim_root>/{participant}_{epoch}.pkl
    <out_root>/{train,val,test}/*.pkl -> {"X": (8, 200), "y": 0|1}

References
    Ramele, Villar & Santos (2018). EEG Waveform Analysis of P300 ERP with Applications
        to Brain Computer Interfaces. Brain Sciences 8(11):199.
    Ramele, Villar & Santos (2017). P300-dataset. RRID:SCR_015977.
"""
# Adapted from LaBraM (https://github.com/935963004/LaBraM), MIT License
# (THIRD_PARTY_LICENSES/LaBraM-MIT.txt), which builds on BIOT
# (https://github.com/ycq091044/BIOT), MIT License (THIRD_PARTY_LICENSES/BIOT-MIT.txt).
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from conf.config import INTERIM_ROOT, out_dir, raw_dir  # noqa: E402

import argparse
import numpy as np
import os
import pickle
import re
import shutil
from pathlib import Path
from multiprocessing import Pool
import scipy.io
from scipy.signal import resample

start = 0
stop = 1
fs = 250

def readMat(fileName):
    sample = scipy.io.loadmat(fileName)

    useful_data = sample['data'].copy()
    X = useful_data['X'][0,0]
    flash = useful_data['flash'][0,0]

    start_samples = int(start * fs)
    stop_samples = int(stop * fs)

    X_samples = np.zeros((len(flash) - 120, int(stop_samples - start_samples), 8))

    for i in range(len(flash) - 120):
        event = flash[i][0]
        X_samples[i, :, :] = X[event + start_samples:event + stop_samples:]
    label = [i[3] - 1 for i in flash]

    LIMIT = 4080  # the last trial is incomplete
    y = np.array(label[:LIMIT])
    X_samples = np.transpose(X_samples, (0, 2, 1))

    X_samples = np.moveaxis(X_samples, -1, 0)
    X_samples = resample(X_samples, 200)
    X_samples = np.moveaxis(X_samples, 0, -1)

    return X_samples, y


def split_and_dump(params):
    root, sub, save = params
    sub_path = os.path.join(root, sub)

    sub_name = sub.split('.')[0]

    filtered_data, filtered_label = readMat(sub_path)

    for i in range(len(filtered_data)):
        dump_path = os.path.join(
            save, sub_name + "_" + str(i) + ".pkl"
        )
        pickle.dump(
            {"X": filtered_data[i], "y": filtered_label[i]},
            open(dump_path, "wb"),
        )


SPLIT_MAP = {}
for i in range(1, 6):    # S01-S05 → train
    SPLIT_MAP[f'P300S{i:02d}'] = 'train'
SPLIT_MAP['P300S06'] = 'val'
for i in range(7, 9):   # S07-S08 → test
    SPLIT_MAP[f'P300S{i:02d}'] = 'test'


def split(source, destination):
    files = sorted(source.glob('*.pkl'))
    counts = {'train': 0, 'val': 0, 'test': 0}

    for f in files:
        m = re.match(r'(P300S\d+)_', f.name)
        if not m:
            continue
        subj = m.group(1)
        sp = SPLIT_MAP.get(subj)
        if sp is None:
            continue
        dst = destination / sp / f.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst)
        counts[sp] += 1

    print('[P300_Speller] epochs ' + ' / '.join(f'{s} {n}' for s, n in counts.items()))
    print(f'Completed: {destination}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw_root", default=None,
                    help="corpus as downloaded (default: CHORD_RAW_ROOT/P300_Speller)")
    ap.add_argument("--interim_root", default=None,
                    help="staging directory before the participant split")
    ap.add_argument("--out_root", default=None,
                    help="split output (default: CHORD_DATA_ROOT/P300_Speller)")
    args = ap.parse_args()
    root = raw_dir("P300_Speller", args.raw_root)
    save = (Path(args.interim_root) if args.interim_root
            else INTERIM_ROOT / "P300_Speller" / "1s")
    save.mkdir(parents=True, exist_ok=True)

    subjects = sorted(os.listdir(root))
    with Pool(processes=8) as pool:
        pool.map(split_and_dump, [[str(root), s, str(save)] for s in subjects])
    split(save, out_dir("P300_Speller", args.out_root))


if __name__ == "__main__":
    main()
