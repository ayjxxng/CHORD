"""Paths and channel names shared by the preprocessing scripts.

The shared path defaults are:

    CHORD_RAW_ROOT      (default ``data_raw``)      corpora as downloaded
    CHORD_INTERIM_ROOT  (default ``data_interim``)  windows staged before a split
    CHORD_DATA_ROOT     (default ``data``)          windowed splits, read by the model

Outputs use the same dataset keys as the model under ``CHORD_DATA_ROOT``.

``standard_1020`` is the list of scalp electrode names (10-10 and 10-05 positions,
with older aliases) used to decide which channels of a
recording are scalp EEG; anything outside it is dropped.
"""
import os
from pathlib import Path

RAW_ROOT = Path(os.environ.get("CHORD_RAW_ROOT", "data_raw"))
OUT_ROOT = Path(os.environ.get("CHORD_DATA_ROOT", "data"))
INTERIM_ROOT = Path(os.environ.get("CHORD_INTERIM_ROOT", "data_interim"))

# Keys mirror chord/conf/config.py (DOWNSTREAM and PRETRAIN_CORPORA).
DOWNSTREAM_KEYS = [
    "APAVA", "BCIC2020_3", "BCICIV_2a", "CHB_MIT", "DREAMER", "FACED", "HMC",
    "Mumtaz2016", "P300_Speller", "SEED_V", "SEED_VIG", "Siena", "SleepEDFx",
    "TUAB", "TUEV", "TUSL", "Workload",
]
PRETRAIN_KEYS = [
    "TUEG", "BCICIV_1", "EEGMI", "SEED_IV", "SEED_VII", "SEED_GER", "MASS",
    "Inria", "RawEEG",
]

cfg = {
    key: {
        "raw_path": str(RAW_ROOT / key),
        "interim_path": str(INTERIM_ROOT / key),
        "path": str(OUT_ROOT / key),
    }
    for key in DOWNSTREAM_KEYS + PRETRAIN_KEYS
}


def raw_dir(key, override=None):
    """Directory holding the corpus as downloaded."""
    return Path(override) if override else Path(cfg[key]["raw_path"])


def out_dir(key, override=None):
    """Directory the model reads the splits back from."""
    return Path(override) if override else Path(cfg[key]["path"])


def write_split(out_root, split, name, obj):
    """Write one windowed sample as ``<out_root>/<split>/<name>.pkl``."""
    import pickle
    d = Path(out_root) / split
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"{name}.pkl", "wb") as fh:
        pickle.dump(obj, fh)


standard_1020 = ['FP1', 'FPZ', 'FP2', 'AF9', 'AF7', 'AF5', 'AF3', 'AF1', 'AFZ', 'AF2', 'AF4', 'AF6', 'AF8', 'AF10', 'F9', 'F7', 'F5', 'F3', 'F1', 'FZ', 'F2', 'F4', 'F6', 'F8', 'F10', 'FT9', 'FT7', 'FC5', 'FC3', 'FC1', 'FCZ', 'FC2', 'FC4', 'FC6', 'FT8', 'FT10', 'T9', 'T7', 'C5', 'C3', 'C1', 'CZ', 'C2', 'C4', 'C6', 'T8', 'T10', 'TP9', 'TP7', 'CP5', 'CP3', 'CP1', 'CPZ', 'CP2', 'CP4', 'CP6', 'TP8', 'TP10', 'P9', 'P7', 'P5', 'P3', 'P1', 'PZ', 'P2', 'P4', 'P6', 'P8', 'P10', 'PO9', 'PO7', 'PO5', 'PO3', 'PO1', 'POZ', 'PO2', 'PO4', 'PO6', 'PO8', 'PO10', 'O1', 'OZ', 'O2', 'O9', 'CB1', 'CB2', 'IZ', 'O10', 'T3', 'T5', 'T4', 'T6', 'M1', 'M2', 'A1', 'A2', 'CFC1', 'CFC2', 'CFC3', 'CFC4', 'CFC5', 'CFC6', 'CFC7', 'CFC8', 'CCP1', 'CCP2', 'CCP3', 'CCP4', 'CCP5', 'CCP6', 'CCP7', 'CCP8', 'T1', 'T2']
