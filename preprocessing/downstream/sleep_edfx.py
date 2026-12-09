"""Preprocess Sleep-EDF Expanded (five-class sleep staging).

From each sleep-cassette recording, the Fpz-Cz and Pz-Oz derivations are read at
100 Hz and cut into the scored 30-second epochs; wake epochs are kept for up to 30
minutes before the first and after the last scored sleep epoch. Stages N3 and N4 are
merged, and each epoch is resampled to 200 Hz, band-passed at 0.1-75 Hz and notch
filtered at 50 Hz. The split is strictly by participant (70 / 15 / 15 %, seed 42):
the corpus stores two nights per participant, so splitting by recording would place
the same person on both sides of the split.

Layout
    <raw_root>/sleep-cassette/SC4ssN*-PSG.edf, SC4ssN*-Hypnogram.edf
    <interim_root>/cassette-{record}-{epoch}.pkl
    <out_root>/{train,val,test}/{record}_{epoch}.pkl
        -> {"X": (2, 6000) float32 uV, "y": W 0, N1 1, N2 2, N3/N4 3, R 4}

References
    Kemp et al. (2000). Analysis of a sleep-dependent neuronal feedback loop:
        the slow-wave microcontinuity of the EEG. IEEE Trans. Biomedical Engineering
        47(9):1185-1194.
    Goldberger et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet.
        Circulation 101(23):e215-e220.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from conf.config import INTERIM_ROOT, out_dir, raw_dir  # noqa: E402

import argparse
import pickle
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import mne
import numpy as np


CHANNELS = ["EEG Fpz-Cz", "EEG Pz-Oz"]
SFREQ = 100
EPOCH_SEC = 30
WIDTH = EPOCH_SEC * SFREQ
WAKE_CONTEXT_EPOCHS = 60
VALID_STAGES = {"W", "1", "2", "3", "4", "R"}
SLEEP_STAGES = {"1", "2", "3", "4", "R"}


def stage_token(description):
    prefix = "sleep stage "
    description = str(description).strip()
    if description.lower().startswith(prefix):
        return description[len(prefix):].strip().upper()
    return None


def pair_recordings(cassette_dir):
    """Match each PSG file with the hypnogram of the same recording."""
    hypnograms = {path.name[:6]: path for path in cassette_dir.glob("*-Hypnogram.edf")}
    pairs = []
    for psg in sorted(cassette_dir.glob("*-PSG.edf")):
        record = psg.name[:6]
        if record in hypnograms:
            pairs.append((record, psg, hypnograms[record]))
    return pairs


def scored_epochs(annotations):
    """Expand scored intervals and retain bounded wake context."""
    epochs = {}
    for onset, duration, description in zip(
        annotations.onset, annotations.duration, annotations.description
    ):
        token = stage_token(description)
        if token not in VALID_STAGES:
            continue
        first = int(round(float(onset) / EPOCH_SEC))
        count = int(round(float(duration) / EPOCH_SEC))
        for offset in range(count):
            epochs[first + offset] = token

    sleep = [index for index, token in epochs.items() if token in SLEEP_STAGES]
    if not sleep:
        return []
    lower = min(sleep) - WAKE_CONTEXT_EPOCHS
    upper = max(sleep) + WAKE_CONTEXT_EPOCHS
    return sorted(
        (index, token) for index, token in epochs.items()
        if lower <= index <= upper
    )


def process_recording(record, psg_path, hypnogram_path, destination):
    raw = mne.io.read_raw_edf(psg_path, preload=True, verbose="ERROR")
    missing = [channel for channel in CHANNELS if channel not in raw.ch_names]
    if missing:
        raise ValueError(f"{record}: missing channels {missing}")
    raw.pick(CHANNELS)
    raw.reorder_channels(CHANNELS)
    if int(round(raw.info["sfreq"])) != SFREQ:
        raw.resample(SFREQ, verbose="ERROR")
    data = raw.get_data(units="uV")

    epochs = scored_epochs(mne.read_annotations(hypnogram_path))
    written = 0
    for index, token in epochs:
        start = index * WIDTH
        if start < 0 or start + WIDTH > data.shape[1]:
            continue
        name = f"cassette-{record}-{index}.pkl"
        with open(destination / name, "wb") as handle:
            pickle.dump({
                "X": data[:, start:start + WIDTH].astype("float32"),
                "y": token,
            }, handle, protocol=pickle.HIGHEST_PROTOCOL)
        written += 1
    return written


LABEL_MAP = {'W': 0, '1': 1, '2': 2, '3': 3, '4': 3, 'R': 4}


def subject_split(subjects, ratios=(0.70, 0.15, 0.15), seed=42):
    rng = np.random.default_rng(seed)
    subjects = list(subjects)
    rng.shuffle(subjects)
    n = len(subjects)
    n_train = max(1, int(n * ratios[0]))
    n_val   = max(1, int(n * ratios[1]))
    train = subjects[:n_train]
    val   = subjects[n_train:n_train + n_val]
    test  = subjects[n_train + n_val:]
    if not test:
        test = [val.pop()]
    return train, val, test


def process_file(args):
    src_path, dst_path = args
    with open(src_path, 'rb') as f:
        d = pickle.load(f)
    if d['y'] not in LABEL_MAP:
        return None   # skip movement / unknown labels
    label = LABEL_MAP[d['y']]
    X = d['X'].astype(np.float64)   # (2, 3000) @ 100 Hz

    # 100 Hz → 200 Hz (×2), bandpass 0.1-75 Hz, notch 50 Hz
    X = mne.filter.resample(X, up=2, verbose=False)                        # (2, 6000)
    X = mne.filter.filter_data(X, sfreq=200, l_freq=0.1, h_freq=75.0,
                                verbose=False)
    X = mne.filter.notch_filter(X, Fs=200, freqs=50,
                                 filter_length='auto', verbose=False)
    X = X.astype(np.float32)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with open(dst_path, 'wb') as f:
        pickle.dump({'X': X, 'y': label}, f)
    return dst_path.parent.name   # split name


def split(source: Path, out: Path, workers: int):

    pkl_files = sorted(source.glob('cassette-SC*-*.pkl'))
    if not pkl_files:
        raise SystemExit(f'no scored Sleep-EDFx epochs under {source}')
    # Keep both nights of each participant in the same split.
    by_recording = defaultdict(list)
    rec_subject = {}
    for f in pkl_files:
        m = re.match(r'cassette-(SC4(\d{2})\d)-(\d+)\.pkl', f.name)
        if m:
            rec = m.group(1)
            by_recording[rec].append((f, m.group(3)))
            rec_subject[rec] = 'SC4' + m.group(2)

    subjects = sorted(set(rec_subject.values()))
    train_s, val_s, test_s = subject_split(subjects)
    split_map = {s: sp for sp, slist in
                 [('train', train_s), ('val', val_s), ('test', test_s)]
                 for s in slist}

    jobs = []
    for rec, file_list in by_recording.items():
        sp = split_map[rec_subject[rec]]
        for src_path, epoch_id in file_list:
            dst_path = out / sp / f'{rec}_{int(epoch_id):06d}.pkl'
            jobs.append((src_path, dst_path))

    counts = {'train': 0, 'val': 0, 'test': 0, 'skipped': 0}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(process_file, j): j for j in jobs}
        for fut in as_completed(futs):
            result = fut.result()
            if result is None:
                counts['skipped'] += 1
            else:
                counts[result] += 1

    print('[SleepEDFx] epochs ' + ' / '.join(f'{s} {n}' for s, n in counts.items()))
    print(f'Completed: {out}')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--raw_root", default=None,
        help="directory holding sleep-cassette/ "
             "(default: CHORD_RAW_ROOT/SleepEDFx)",
    )
    parser.add_argument(
        "--interim_root", default=None,
        help="epoch staging directory (default: CHORD_INTERIM_ROOT/SleepEDFx)",
    )
    parser.add_argument(
        "--out_root", default=None,
        help="split output (default: CHORD_DATA_ROOT/SleepEDFx)",
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    source = raw_dir("SleepEDFx", args.raw_root)
    cassette = source / "sleep-cassette" if (source / "sleep-cassette").is_dir() else source
    interim = (
        Path(args.interim_root) if args.interim_root
        else INTERIM_ROOT / "SleepEDFx"
    )
    interim.mkdir(parents=True, exist_ok=True)

    pairs = pair_recordings(cassette)
    if not pairs:
        raise SystemExit(f"no PSG/Hypnogram pairs under {cassette}")
    for record, psg, hypnogram in pairs:
        process_recording(record, psg, hypnogram, interim)
    split(interim, out_dir("SleepEDFx", args.out_root), args.workers)


if __name__ == "__main__":
    main()
