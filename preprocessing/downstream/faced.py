"""Preprocess FACED (nine-class emotion recognition).

Reads the ``Processed_data`` release, one ``subNNN.pkl`` per participant holding an
array of shape ``(28 clips, 32 channels, 7500)`` at 250 Hz. Each recording is
resampled to 200 Hz with ``mne.filter.resample`` and every 30-second clip is cut into
three non-overlapping 10-second windows. No further filtering is applied.

Of the 32 rows, the last two are the horizontal electrooculography channels HEOR and
HEOL; they are dropped and the 30 scalp channels are kept, in the order listed in
``SCALP_CHANNELS``. Signals stay in microvolts and are stored as float32.

Layout
    <raw_root>/sub000.pkl ... sub122.pkl
    <interim_root>/{participant}_{label}_{clip}_{window}.pkl
        -> {"X": (30, 2000) float32, "y": 0..8}

Participants are then ordered by index, and the first 80 / the next 20 / the
remaining 23 form training, validation and test, as in CBraMod; all windows of a participant stay in
one split, written to ``<out_root>/{train,val,test}/``.

References
    Chen et al. (2023). A large finer-grained affective computing EEG dataset.
        Scientific Data 10:740.
    Wang et al. (2025). CBraMod: A Criss-Cross Brain Foundation Model for EEG
        Decoding. ICLR 2025.                                [partition]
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

import os
import pickle
from multiprocessing import Pool
from pathlib import Path

import mne
import numpy as np

RECORDED_CHANNELS = [
    'Fp1', 'Fp2', 'Fz', 'F3', 'F4', 'F7', 'F8', 'FC1', 'FC2', 'FC5', 'FC6',
    'Cz', 'C3', 'C4', 'T7', 'T8', 'CP1', 'CP2', 'CP5', 'CP6', 'Pz', 'P3', 'P4',
    'P7', 'P8', 'PO3', 'PO4', 'Oz', 'O1', 'O2', 'HEOR', 'HEOL',
]
SCALP_CHANNELS = RECORDED_CHANNELS[:30]
TARGET_SFREQ = 200
WINDOW = 10 * TARGET_SFREQ

# Emotion category of each of the 28 clips, in presentation order.
nine_LABEL = [0,0,0,1,1,1,2,2,2,3,3,3,4,4,4,4,5,5,5,6,6,6,7,7,7,8,8,8]


def split_and_dump(parameters):
    root, file, dump_folder = parameters
    file_path = os.path.join(root, file)
    with open(file_path, "rb") as fh:
        x = pickle.load(fh)
    assert x.ndim == 3 and x.shape[:2] == (len(nine_LABEL), len(RECORDED_CHANNELS)), (
        f"{file_path}: expected (28, 32, T), found {x.shape}")

    participant = int(file.split(".")[0].split("sub")[-1])
    x = mne.filter.resample(x, down=1.25)          # 250 Hz -> 200 Hz
    x = x[:, :len(SCALP_CHANNELS)]                 # drop HEOR, HEOL

    for clip in range(x.shape[0]):
        label = nine_LABEL[clip]
        for k in range(x.shape[-1] // WINDOW):
            dump_path = os.path.join(
                dump_folder, f"{participant}_{label}_{clip}_{k}.pkl")
            window = x[clip, :, k * WINDOW:(k + 1) * WINDOW].astype(np.float32)
            with open(dump_path, "wb") as fh:
                pickle.dump({"X": window, "y": label}, fh)
    return file


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw_root", default=None,
                    help="directory of subNNN.pkl (default: CHORD_RAW_ROOT/FACED)")
    ap.add_argument("--interim_root", default=None,
                    help="staging directory before the subject split")
    ap.add_argument("--out_root", default=None,
                    help="split output (default: CHORD_DATA_ROOT/FACED)")
    ap.add_argument("--n_jobs", type=int, default=8)
    args = ap.parse_args()
    root = raw_dir("FACED", args.raw_root)
    for candidate in (root / "Processed_data", root / "FACED" / "Processed_data",
                      root / "FACED"):
        if candidate.is_dir():
            root = candidate
            break
    save = Path(args.interim_root) if args.interim_root else INTERIM_ROOT / "FACED"
    save.mkdir(parents=True, exist_ok=True)

    files = sorted(f for f in os.listdir(root)
                   if f.startswith("sub") and f.endswith(".pkl"))
    if not files:
        raise SystemExit(f"no subNNN.pkl files under {root}")

    parameters = [(str(root), f, str(save)) for f in files]
    with Pool(processes=args.n_jobs) as pool:
        pool.map(split_and_dump, parameters)
    split_by_participant("FACED", save, out_dir("FACED", args.out_root),
                         order=int, cut=(80, 20), seed=None)


if __name__ == "__main__":
    main()
