"""Preprocess HMC (five-class sleep staging).

Keeps the four EEG derivations (F4-M1, C4-M1, O2-M1, C3-M2), band-passes them at
0.1-75 Hz with a 50 Hz notch, resamples from 256 Hz to 200 Hz and reads the signal in
microvolts.

Each ``SNxxx_sleepscoring.txt`` lists the scored epochs with an onset and a duration.
The five sleep stages are kept and every epoch is cut as 30 seconds from its own onset;
other annotations (lights off, arousals, ...) are ignored, and an epoch that runs past
the end of the recording is skipped. Labels follow CSBrain:

    Sleep stage W -> 0    N1 -> 1    N2 -> 2    N3 -> 3    R -> 4

Layout
    <raw_root>/SN001.edf, <raw_root>/SN001_sleepscoring.txt, ...
    <interim_root>/{recording}_{epoch}.pkl -> {"X": (4, 6000) float32 uV, "y": 0..4}
        where {epoch} is the 1-based position of the epoch among the scored stages.

Participants are then ordered by name and split into the first 100 / the next 25 /
the remaining 26 for training, validation and test, as in CSBrain; all epochs of a
participant stay in one split, written to ``<out_root>/{train,val,test}/``.

References
    Alvarez-Estevez & Rijsman (2021). Inter-database validation of a deep learning
        approach for automatic sleep scoring. PLoS ONE 16(8):e0256111.
    Goldberger et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet.
        Circulation 101(23):e215-e220.
    Zhou et al. (2025). CSBrain: A Cross-scale Spatiotemporal Brain Foundation
        Model for EEG Decoding. NeurIPS 2025.  [filters, labels, epochs, partition]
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

import math
import pickle
from multiprocessing import Pool
from pathlib import Path

import mne
import numpy as np

channels = ['EEG F4-M1', 'EEG C4-M1', 'EEG O2-M1', 'EEG C3-M2']
TARGET_SFREQ = 200
EPOCH_SEC = 30
WINDOW = EPOCH_SEC * TARGET_SFREQ

STAGES = {
    'Sleep stage W': 0,
    'Sleep stage N1': 1,
    'Sleep stage N2': 2,
    'Sleep stage N3': 3,
    'Sleep stage R': 4,
}


def read_annotations(path):
    """``(onset_s, label)`` for every scored sleep-stage epoch of one recording.

    The file is comma separated with the header
    ``Date, Time, Recording onset, Duration, Annotation, Linked channel``.
    """
    out = []
    for line in Path(path).read_text(errors='ignore').splitlines()[1:]:
        parts = [p.strip() for p in line.split(',')]
        if len(parts) < 5:
            continue
        try:
            onset, _duration = float(parts[2]), float(parts[3])
        except ValueError:
            continue
        label = STAGES.get(parts[4])
        if label is not None:
            out.append((onset, label))
    return out


def readEDF(fileName):
    """The four EEG derivations, filtered and resampled, in microvolts."""
    sample = mne.io.read_raw_edf(fileName, preload=True, verbose='ERROR')
    missing = [c for c in channels if c not in sample.ch_names]
    if missing:
        return None
    sample.pick(channels)
    sample.reorder_channels(channels)

    # Band-pass 0.1-75 Hz, then remove the 50 Hz line component.
    sample.filter(l_freq=0.1, h_freq=75.0, verbose='ERROR')
    sample.notch_filter(freqs=50.0, verbose='ERROR')
    sample.resample(TARGET_SFREQ, verbose='ERROR')
    return sample.get_data(units='uV').astype(np.float32)


def split_and_dump(params):
    edf_path, save = Path(params[0]), Path(params[1])
    ann = edf_path.with_name(f'{edf_path.stem}_sleepscoring.txt')
    if not ann.exists():
        return edf_path.name, 0, 'no annotation file'

    events = read_annotations(ann)
    data = readEDF(edf_path)
    if data is None:
        return edf_path.name, 0, 'EEG channels missing'

    written = 0
    for idx, (onset, label) in enumerate(events, start=1):
        lo = math.ceil(onset * TARGET_SFREQ)
        seg = data[:, lo:lo + WINDOW]
        if seg.shape[1] != WINDOW:
            continue
        with open(save / f'{edf_path.stem}_{idx}.pkl', 'wb') as fh:
            pickle.dump({'X': seg, 'y': label}, fh)
        written += 1
    return edf_path.name, written, None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw_root", default=None,
                    help="corpus as downloaded (default: CHORD_RAW_ROOT/HMC)")
    ap.add_argument("--interim_root", default=None,
                    help="staging directory before the subject split")
    ap.add_argument("--out_root", default=None,
                    help="split output (default: CHORD_DATA_ROOT/HMC)")
    ap.add_argument("--n_jobs", type=int, default=8)
    args = ap.parse_args()
    root = raw_dir("HMC", args.raw_root)
    if (root / "recordings").is_dir():
        root = root / "recordings"
    save = Path(args.interim_root) if args.interim_root else INTERIM_ROOT / "HMC"
    save.mkdir(parents=True, exist_ok=True)

    edfs = sorted(p for p in root.glob('SN*.edf') if 'sleepscoring' not in p.name)
    if not edfs:
        raise SystemExit(f"no SNxxx.edf under {root}")

    parameters = [(str(p), str(save)) for p in edfs]
    with Pool(processes=args.n_jobs) as pool:
        results = pool.map(split_and_dump, parameters)

    for name, _, reason in results:
        if reason:
            print(f"[HMC] skipped {name}: {reason}")
    print(f"[HMC] {sum(n for _, n, _ in results)} epochs from {len(edfs)} recordings")
    split_by_participant("HMC", save, out_dir("HMC", args.out_root),
                         order=str, cut=(100, 25), seed=None)


if __name__ == "__main__":
    main()
