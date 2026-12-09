"""Preprocess the mental-arithmetic workload corpus (binary).

Nineteen 10-20 channels, band-passed 1-75 Hz with a 50 Hz notch, resampled to 200 Hz,
mean-removed per channel and scaled to millivolts, then cut into non-overlapping
4-second windows. Label 0 is the last 60 seconds of the resting recording
(``SubjectNN_1.edf``); label 1 is the arithmetic-task recording (``SubjectNN_2.edf``).

Layout
    <raw_root>/Subject00_1.edf, <raw_root>/Subject00_2.edf, ...
    <interim_root>/{participant}_{label}_{window}.pkl
        -> {"X": (19, 800) float32 mV, "y": 0|1}

Participants are then ordered by name, permuted with NumPy's ``default_rng(42)`` and
split into the first 25 / the next 5 / the remaining 6 for training, validation and
test; all windows of a participant stay in one split, written to
``<out_root>/{train,val,test}/``.

References
    Zyma et al. (2019). Electroencephalograms during Mental Arithmetic Task Performance.
        Data 4(1):14.
    Goldberger et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet.
        Circulation 101(23):e215-e220.
"""
# Adapted from LaBraM (https://github.com/935963004/LaBraM), MIT License
# (THIRD_PARTY_LICENSES/LaBraM-MIT.txt), which builds on BIOT
# (https://github.com/ycq091044/BIOT), MIT License (THIRD_PARTY_LICENSES/BIOT-MIT.txt).
import argparse
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from conf.config import INTERIM_ROOT, out_dir, raw_dir  # noqa: E402
from conf.splits import split_by_participant  # noqa: E402

import mne
import numpy as np
import os
import pickle
from pathlib import Path
from multiprocessing import Pool

channels = ['EEG Fp1', 'EEG Fp2', 'EEG F3', 'EEG F4', 'EEG F7', 'EEG F8', 'EEG T3', 'EEG T4', 'EEG C3', 'EEG C4',
            'EEG T5', 'EEG T6', 'EEG P3', 'EEG P4', 'EEG O1', 'EEG O2', 'EEG Fz', 'EEG Cz', 'EEG Pz']


def readEDF(fileName):
    sample = mne.io.read_raw_edf(fileName, preload=True, verbose='ERROR')

    sample.pick_channels(channels, ordered=True)
    eeg_channels = mne.pick_types(sample.info, eeg=True, exclude='bads')

    # Band-pass 1-75 Hz, then remove the 50 Hz line component.
    sample.filter(l_freq=1.0, h_freq=75.0, picks=eeg_channels, verbose='ERROR')
    sample.notch_filter(freqs=50.0, picks=eeg_channels, verbose='ERROR')
    new_sampling_rate = 200
    sample.resample(new_sampling_rate, npad="auto", verbose='ERROR')
    sample = sample.apply_function(lambda x: x - x.mean(), picks=eeg_channels)

    filtered_data, _ = sample[eeg_channels]

    return filtered_data * 1e3          # volts -> millivolts

def split_and_dump(params):
    root, file_name, save = params

    if file_name.split('.')[-1] == 'edf':
        sub_name = file_name.split('_')[0]
        label = int(file_name.split('_')[1].split('.')[0]) - 1   # 0 rest, 1 task
        sub_path = os.path.join(root, file_name)

        sub_edf = readEDF(sub_path)
        if label == 0:
            sub_edf = sub_edf[:, -60*200:]

        for i in range(sub_edf.shape[-1] // 800):
            if (i+1) * 800 <= sub_edf.shape[-1]:
                dump_path = os.path.join(
                    save, sub_name + "_" + str(label) + "_" + str(i) + ".pkl"
                )
                with open(dump_path, "wb") as fh:
                    pickle.dump(
                        {"X": sub_edf[:, i * 800: (i + 1) * 800].astype(np.float32),
                         "y": label},
                        fh,
                    )



def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw_root", default=None,
                    help="corpus as downloaded (default: CHORD_RAW_ROOT/Workload)")
    ap.add_argument("--interim_root", default=None,
                    help="staging directory before the subject split")
    ap.add_argument("--out_root", default=None,
                    help="split output (default: CHORD_DATA_ROOT/Workload)")
    ap.add_argument("--n_jobs", type=int, default=8)
    args = ap.parse_args()
    root = raw_dir("Workload", args.raw_root)
    save = Path(args.interim_root) if args.interim_root else INTERIM_ROOT / "Workload"
    save.mkdir(parents=True, exist_ok=True)

    train_subjects = sorted(f for f in os.listdir(root)
                            if f.startswith("Subject") and f.endswith(".edf"))
    if not train_subjects:
        raise SystemExit(f"no SubjectNN_{{1,2}}.edf under {root}")

    parameters = []
    for sub in train_subjects:
        parameters.append([str(root), sub, str(save)])

    # split and dump in parallel
    with Pool(processes=args.n_jobs) as pool:
        pool.map(split_and_dump, parameters)
    split_by_participant("Workload", save, out_dir("Workload", args.out_root),
                         order=str, cut=(25, 5), seed=42)

if __name__ == "__main__":
    main()
