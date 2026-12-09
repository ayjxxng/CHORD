"""Preprocess DREAMER (binary valence).

The stimulus recordings contain 14 EEG channels sampled at 128 Hz. For each
participant and film clip, the final three minutes are band-pass filtered at
0.1-50 Hz, resampled to 200 Hz and cut into non-overlapping three-second windows,
labelled 1 when the valence rating exceeds three. Participants 1-16 / 17-19 /
20-23 form training, validation and test; the corpus ships no benchmark partition.

Layout
    <raw_root>/DREAMER.mat
    <interim_root>/{participant}_PATIENTS_{clip}_VIDEOS_{window}_{v}_{a}_{d}_.pkl
    <out_root>/{train,val,test}/*.pkl -> {"X": (14, 600) float32, "y": 0|1}

References
    Katsigiannis & Ramzan (2018). DREAMER: A Database for Emotion Recognition Through
        EEG and ECG Signals from Wireless Low-cost Off-the-Shelf Devices.
        IEEE Journal of Biomedical and Health Informatics 22(1):98-107.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from conf.config import INTERIM_ROOT, out_dir, raw_dir  # noqa: E402

import argparse
import pickle
import re
from pathlib import Path

import numpy as np
import scipy.io
from mne.filter import filter_data
from scipy import signal


CHANNELS = [
    "AF3", "F7", "F3", "FC5", "T7", "P7", "O1",
    "O2", "P8", "T8", "FC6", "F4", "F8", "AF4",
]
PARTICIPANTS = 23
CLIPS = 18
SOURCE_SFREQ = 128
TARGET_SFREQ = 200
WINDOW_SEC = 3
MAX_SEC = 180
RATING_THRESHOLD = 3

_FIELDS = {
    "Age": 0, "Gender": 1, "EEG": 2, "ECG": 3,
    "Valence": 4, "Arousal": 5, "Dominance": 6,
}
_STIMULUS = 1


def _rating(mat, participant, name, clip):
    return mat["DREAMER"]["Data"][0, 0][0][participant][0][0][
        _FIELDS[name]
    ][clip]


def _stimulus_eeg(mat, participant):
    return mat["DREAMER"]["Data"][0, 0][0][participant][0][0][
        _FIELDS["EEG"]
    ][0][0][_STIMULUS]


def process_participant(mat, participant, dest):
    eeg = _stimulus_eeg(mat, participant)
    written = 0

    for clip in range(CLIPS):
        labels = np.asarray([
            float(np.asarray(_rating(mat, participant, name, clip)).squeeze())
            > RATING_THRESHOLD
            for name in ("Valence", "Arousal", "Dominance")
        ], dtype=np.int64)

        x = np.asarray(eeg[clip][0], dtype=np.float64).T
        if x.shape[0] != len(CHANNELS):
            raise ValueError(
                f"participant {participant} clip {clip}: expected "
                f"{len(CHANNELS)} channels, found {x.shape[0]}"
            )
        if x.shape[1] > MAX_SEC * SOURCE_SFREQ:
            x = x[:, -MAX_SEC * SOURCE_SFREQ:]

        seconds = x.shape[1] // SOURCE_SFREQ
        x = x[:, :seconds * SOURCE_SFREQ]
        x = filter_data(
            x, sfreq=SOURCE_SFREQ, l_freq=0.1, h_freq=50.0,
            filter_length="auto", verbose=False,
        )
        x = signal.resample(x, TARGET_SFREQ * seconds, axis=-1)

        width = WINDOW_SEC * TARGET_SFREQ
        for window in range(x.shape[1] // width):
            name = (
                f"{participant}_PATIENTS_{clip}_VIDEOS_{window}_"
                f"{labels[0]}_{labels[1]}_{labels[2]}_.pkl"
            )
            with open(dest / name, "wb") as handle:
                pickle.dump({
                    "X": x[:, window * width:(window + 1) * width].astype(np.float32),
                    "y": labels,
                }, handle, protocol=pickle.HIGHEST_PROTOCOL)
            written += 1
    return written



SPLIT_MAP = {}
for i in range(0, 16):   # 0-15 → train (16 subjects)
    SPLIT_MAP[i] = 'train'
for i in range(16, 19):  # 16-18 → val (3 subjects)
    SPLIT_MAP[i] = 'val'
for i in range(19, 23):  # 19-22 → test (4 subjects)
    SPLIT_MAP[i] = 'test'


def split(source, destination):
    files = sorted(source.glob('*.pkl'))
    if not files:
        raise SystemExit(f"no windowed DREAMER files under {source}")
    counts = {'train': 0, 'val': 0, 'test': 0}

    for f in files:
        m = re.match(r'(\d+)_PATIENTS', f.name)
        if not m:
            continue

        subj = int(m.group(1))
        sp = SPLIT_MAP.get(subj)
        if sp is None:
            continue

        with open(f, 'rb') as handle:
            data = pickle.load(handle)
        out_data = {
            'X': data['X'],           # (14, 600) float32
            'y': int(data['y'][0]),   # valence: 0 or 1
        }

        dst = destination / sp / f.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        with open(dst, 'wb') as fout:
            pickle.dump(out_data, fout)
        counts[sp] += 1

    print('[DREAMER] windows ' + ' / '.join(f'{s} {n}' for s, n in counts.items()))
    print(f'Completed: {destination}')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--raw_root", default=None,
        help="directory holding DREAMER.mat (default: CHORD_RAW_ROOT/DREAMER)",
    )
    parser.add_argument(
        "--interim_root", default=None,
        help="window staging directory (default: CHORD_INTERIM_ROOT/DREAMER)",
    )
    parser.add_argument(
        "--out_root", default=None,
        help="split output (default: CHORD_DATA_ROOT/DREAMER)",
    )
    args = parser.parse_args()

    source = raw_dir("DREAMER", args.raw_root) / "DREAMER.mat"
    interim = (
        Path(args.interim_root) if args.interim_root
        else INTERIM_ROOT / "DREAMER"
    )
    if not source.is_file():
        raise SystemExit(f"{source} not found")
    interim.mkdir(parents=True, exist_ok=True)

    mat = scipy.io.loadmat(str(source))
    for participant in range(PARTICIPANTS):
        process_participant(mat, participant, interim)
    split(interim, out_dir("DREAMER", args.out_root))


if __name__ == "__main__":
    main()
