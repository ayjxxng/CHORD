"""Preprocess CHB-MIT into 10-second seizure / non-seizure windows.

Follows the BIOT / CBraMod CHB-MIT protocol (``process1.py``, ``process2.py`` and the
CBraMod loader):

* cases and files: the per-case file ranges of the reference ``process1.py``; cases
  12, 13 and 17 are not used;
* channels: the 16 bipolar derivations below, in this order; a derivation missing
  from a recording is filled with zeros;
* windows: non-overlapping 10-second windows at the native 256 Hz. A window is
  labelled seizure when an annotated seizure onset or offset falls inside it. For
  every seizure, extra seizure windows start every 5 s from 1 s before the onset to
  1 s after the offset;
* each window is resampled from 2,560 to 2,000 samples (200 Hz);
* split by case: chb01-chb20 train, chb21-chb22 validation, chb23-chb24 test.

Layout
    <raw_root>/chb01/chb01_01.edf, <raw_root>/chb01/chb01-summary.txt, ...
    <out_root>/{train,val,test}/chb01_03-768000.pkl            regular window
    <out_root>/{train,val,test}/chb01_03-s-0-add-766719.pkl    extra seizure window
        -> {"X": (16, 2000) float32 in microvolts, "y": 0|1}
    The number after the last "-" is the window start in 256 Hz samples.

References
    Shoeb (2009). Application of Machine Learning to Epileptic Seizure Onset Detection
        and Treatment. PhD thesis, MIT.
    Goldberger et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet.
        Circulation 101(23):e215-e220.
    Yang et al. (2023). BIOT: Biosignal Transformer for Cross-data Learning in the
        Wild. NeurIPS.                         [process1.py / process2.py]
    Wang et al. (2025). CBraMod: A Criss-Cross Brain Foundation Model for EEG
        Decoding. ICLR 2025.               [200 Hz resampling, split]
"""
# Adapted from BIOT (https://github.com/ycq091044/BIOT), MIT License
# (THIRD_PARTY_LICENSES/BIOT-MIT.txt).
import argparse
import sys
from pathlib import Path

import mne
import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conf.config import out_dir, raw_dir, write_split          # noqa: E402

BIPOLAR_16 = ['FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP2-F8', 'F8-T8', 'T8-P8',
              'P8-O2', 'FP1-F3', 'F3-C3', 'C3-P3', 'P3-O1', 'FP2-F4', 'F4-C4',
              'C4-P4', 'P4-O2']
SRC_SFREQ = 256
WINDOW = 10 * SRC_SFREQ            # 2,560 samples
TARGET_LEN = 2000                  # 10 s at 200 Hz
VAL_CASES = {"21", "22"}
TEST_CASES = {"23", "24"}

# (case, reference file, first file, last file) from the reference process1.py.
# Every existing recording numbered first..last is used, plus the reference file.
CASE_FILES = [
    ("01", 1, 2, 46), ("02", 1, 2, 35), ("03", 1, 2, 38), ("04", 7, 1, 43),
    ("05", 1, 2, 39), ("06", 1, 2, 24), ("07", 1, 2, 19), ("08", 2, 3, 29),
    ("09", 2, 1, 19), ("10", 1, 2, 89), ("11", 1, 2, 99), ("14", 1, 2, 42),
    ("15", 2, 1, 63), ("16", 1, 2, 19), ("18", 2, 1, 36), ("19", 2, 1, 30),
    ("20", 1, 2, 68), ("21", 1, 2, 33), ("22", 1, 2, 77), ("23", 6, 7, 20),
    ("24", 1, 3, 21),
]


def read_seizures(summary_path, edf_name):
    """Seizure (onset, offset) sample indices at 256 Hz, as the reference computes them."""
    lines = Path(summary_path).read_text(errors="ignore").splitlines()
    times = []
    for i, line in enumerate(lines):
        tok = line.split()
        if len(tok) == 3 and tok[2] == edf_name:
            j = i + 1
            while not lines[j].split() or lines[j].split()[0] != "Number":
                j += 1
            n_seizures = int(lines[j].split()[-1])
            j += 1
            for _ in range(n_seizures):
                while True:
                    tok = lines[j].split()
                    j += 1
                    if tok and tok[0] == "Seizure" and "Start" in tok:
                        start = int(tok[-2]) * SRC_SFREQ - 1
                        end = int(lines[j].split()[-2]) * SRC_SFREQ - 1
                        times.append((start, end))
                        break
            break
    return times


def edf_labels(path):
    """Channel labels exactly as written in the EDF header."""
    with open(path, "rb") as fh:
        head = fh.read(256)
        n = int(head[252:256].decode().strip())
        raw = fh.read(16 * n).decode("ascii", errors="ignore")
    return [raw[16 * k:16 * (k + 1)].strip() for k in range(n)]


def read_bipolar(path):
    """(16, n) microvolts in BIPOLAR_16 order; the first channel with each label is used."""
    labels = edf_labels(path)
    raw = mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
    rows = []
    for name in BIPOLAR_16:
        rows.append(labels.index(name) if name in labels else None)
    picks = sorted({r for r in rows if r is not None})
    data = raw.get_data(picks=picks) * 1e6
    out = np.zeros((len(BIPOLAR_16), raw.n_times), dtype=np.float64)
    for k, r in enumerate(rows):
        if r is not None:
            out[k] = data[picks.index(r)]
    return out


def to_200hz(segment):
    return signal.resample(segment, TARGET_LEN, axis=1).astype(np.float32)


def split_of(case):
    if case in TEST_CASES:
        return "test"
    return "val" if case in VAL_CASES else "train"


def process_case(src, dst, case, ref, first, last, counts):
    case_dir = src / f"chb{case}"
    summary = case_dir / f"chb{case}-summary.txt"
    if not summary.exists():
        raise SystemExit(f"[chb{case}] summary file missing; cannot label seizures")
    split = split_of(case)
    numbers = sorted({ref, *range(first, last + 1)})

    for num in numbers:
        edf = case_dir / f"chb{case}_{num:02d}.edf"
        if not edf.exists():
            continue
        x = read_bipolar(edf)
        seizures = read_seizures(summary, edf.name)
        n = x.shape[1]

        for i in range(0, n, WINDOW):
            if i + WINDOW > n:
                break
            label = int(any(i < s < i + WINDOW or i < e < i + WINDOW
                            for s, e in seizures))
            write_split(dst, split, f"{edf.stem}-{i}",
                        {"X": to_200hz(x[:, i:i + WINDOW]), "y": label})
            counts[split] += 1
            counts["seizure"] += label

        for idx, (s, e) in enumerate(seizures):
            for i in range(max(0, s - SRC_SFREQ), min(e + SRC_SFREQ, n), WINDOW // 2):
                if i + WINDOW > n:
                    break
                write_split(dst, split, f"{edf.stem}-s-{idx}-add-{i}",
                            {"X": to_200hz(x[:, i:i + WINDOW]), "y": 1})
                counts[split] += 1
                counts["seizure"] += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw_root", default=None,
                    help="directory holding chb01/ ... chb24/ "
                         "(default: CHORD_RAW_ROOT/CHB_MIT)")
    ap.add_argument("--out_root", default=None,
                    help="destination for the splits (default: CHORD_DATA_ROOT/CHB_MIT)")
    ap.add_argument("--cases", nargs="*", default=None,
                    help="process only these case numbers, e.g. 01 21 (default: all)")
    args = ap.parse_args()

    src = raw_dir("CHB_MIT", args.raw_root)
    dst = out_dir("CHB_MIT", args.out_root)
    wanted = set(args.cases) if args.cases else None

    counts = {"train": 0, "val": 0, "test": 0, "seizure": 0}
    for case, ref, first, last in CASE_FILES:
        if wanted is not None and case not in wanted:
            continue
        if not (src / f"chb{case}").is_dir():
            raise SystemExit(f"chb{case}/ not found under {src}")
        process_case(src, dst, case, ref, first, last, counts)

    print(f"Completed: {dst}  {counts}")


if __name__ == "__main__":
    main()
