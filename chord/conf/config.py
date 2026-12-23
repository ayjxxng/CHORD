"""Filesystem roots and the dataset registry."""

import os
from pathlib import Path

DATA_ROOT = Path(os.environ.get("CHORD_DATA_ROOT", "data"))
OUTPUT_ROOT = Path(os.environ.get("CHORD_OUTPUT_ROOT", "outputs"))

# Pretraining corpora, given as subdirectory names under the data root. Every
# corpus is stored referentially (no montage conversion at preprocessing time);
# the differences in reference electrode are what the coordinate-conditioned
# channel unification is meant to absorb.
PRETRAIN_CORPORA = [
    "TUEG",
    "BCICIV_1",
    "EEGMI",
    "SEED_IV",
    "SEED_VII",
    "SEED_GER",
    "MASS",
    "Inria",
    "RawEEG",
]

# Bipolar "double banana" montage shared by the three clinical corpora, in the
# usual reading order (left temporal, right temporal, left parasagittal, right
# parasagittal).
_TCP_BIPOLAR_16 = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
]

DOWNSTREAM = {
    "TUEV": {
        "subdir": "TUEV",
        "num_classes": 6,
        "is_regression": False,
        "head": "temporal",
        "ch_names": list(_TCP_BIPOLAR_16),
    },
    "TUAB": {
        "subdir": "TUAB",
        "num_classes": 2,
        "is_regression": False,
        "head": "temporal",
        "ch_names": list(_TCP_BIPOLAR_16),
    },
    "TUSL": {
        "subdir": "TUSL",
        "num_classes": 3,
        "is_regression": False,
        "head": "temporal",
        "ch_names": list(_TCP_BIPOLAR_16),
    },
    "CHB_MIT": {
        "subdir": "CHB_MIT",
        "num_classes": 2,
        "is_regression": False,
        "head": "temporal",
        "mixup_alpha": 0.2,
        # 16 bipolar derivations, in the order written by the preprocessing script.
        "ch_names": [
            "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
            "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
            "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
            "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
        ],
    },
    "Siena": {
        "subdir": "Siena",
        "num_classes": 2,
        "is_regression": False,
        "head": "temporal",
        # Channels common to every patient in the release.
        "ch_names": [
            "FP1", "F3", "C3", "P3", "O1", "F7", "T3", "T5", "FC1",
            "FC5", "CP1", "CP5", "F9", "FZ", "CZ", "PZ", "FP2", "F4",
            "C4", "P4", "O2", "F8", "T4", "T6", "FC2", "FC6", "CP2",
            "CP6", "F10",
        ],
    },
    "HMC": {
        "subdir": "HMC",
        "num_classes": 5,
        "is_regression": False,
        "head": "temporal",
        # Recorded against the contralateral mastoid; the active electrode
        # carries the position.
        "ch_names": ["F4-M1", "C4-M1", "O2-M1", "C3-M2"],
    },
    "SleepEDFx": {
        "subdir": "SleepEDFx",
        "num_classes": 5,
        "is_regression": False,
        "head": "temporal",
        "ch_names": ["FPZ-CZ", "PZ-OZ"],
    },
    "FACED": {
        "subdir": "FACED",
        "num_classes": 9,
        "is_regression": False,
        "head": "concat",
        "mixup_alpha": 0.2,
        # The recording also carries two horizontal-EOG electrodes. They sit off
        # the scalp, have no standard position, and are excluded here.
        "ch_names": [
            "FP1", "FP2", "FZ", "F3", "F4", "F7", "F8", "FC1", "FC2",
            "FC5", "FC6", "CZ", "C3", "C4", "T7", "T8", "CP1", "CP2",
            "CP5", "CP6", "PZ", "P3", "P4", "P7", "P8", "PO3", "PO4",
            "OZ", "O1", "O2",
        ],
    },
    "SEED_V": {
        "subdir": "SEED_V",
        "num_classes": 5,
        "is_regression": False,
        "head": "concat",
        "mixup_alpha": 0.2,
        "ch_names": [
            "FP1", "FPZ", "FP2", "AF3", "AF4", "F7", "F5", "F3", "F1",
            "FZ", "F2", "F4", "F6", "F8", "FT7", "FC5", "FC3", "FC1",
            "FCZ", "FC2", "FC4", "FC6", "FT8", "T7", "C5", "C3", "C1",
            "CZ", "C2", "C4", "C6", "T8", "TP7", "CP5", "CP3", "CP1",
            "CPZ", "CP2", "CP4", "CP6", "TP8", "P7", "P5", "P3", "P1",
            "PZ", "P2", "P4", "P6", "P8", "PO7", "PO5", "PO3", "POZ",
            "PO4", "PO6", "PO8", "CB1", "O1", "OZ", "O2", "CB2",
        ],
    },
    "DREAMER": {
        "subdir": "DREAMER",
        "num_classes": 2,
        "is_regression": False,
        "head": "temporal",
        "ch_names": [
            "AF3", "F7", "F3", "FC5", "T7", "P7", "O1",
            "O2", "P8", "T8", "FC6", "F4", "F8", "AF4",
        ],
    },
    "Mumtaz2016": {
        "subdir": "Mumtaz2016",
        "num_classes": 2,
        "is_regression": False,
        "head": "temporal",
        "ch_names": [
            "FP1", "F3", "C3", "P3", "O1", "F7", "T3", "T5",
            "FZ", "FP2", "F4", "C4", "P4", "O2", "F8", "T4", "T6", "CZ", "PZ",
        ],
    },
    "SEED_VIG": {
        "subdir": "SEED_VIG",
        # Continuous eye-closure target rather than a class label.
        "num_classes": 1,
        "is_regression": True,
        "head": "concat",
        "ch_names": [
            "FT7", "FT8", "T7", "T8", "TP7", "TP8", "CP1", "CP2",
            "P1", "PZ", "P2", "PO3", "POZ", "PO4", "O1", "OZ", "O2",
        ],
    },
    "APAVA": {
        "subdir": "APAVA",
        "num_classes": 2,
        "is_regression": False,
        "head": "temporal",
        "ch_names": [
            "C3", "C4", "F3", "F4", "F7", "F8", "FP1", "FP2",
            "O1", "O2", "P3", "P4", "T3", "T4", "T5", "T6",
        ],
    },
    "Workload": {
        "subdir": "Workload",
        "num_classes": 2,
        "is_regression": False,
        "head": "temporal",
        "ch_names": [
            "FP1", "FP2", "F3", "F4", "F7", "F8", "T3", "T4",
            "C3", "C4", "T5", "T6", "P3", "P4", "O1", "O2", "FZ", "CZ", "PZ",
        ],
    },
    "BCICIV_2a": {
        "subdir": "BCICIV_2a",
        "num_classes": 4,
        "is_regression": False,
        "head": "concat",
        "mixup_alpha": 0.6,
        "ch_names": [
            "FZ", "FC3", "FC1", "FCZ", "FC2", "FC4", "C5", "C3", "C1",
            "CZ", "C2", "C4", "C6", "CP3", "CP1", "CPZ", "CP2", "CP4",
            "P1", "PZ", "P2", "POZ",
        ],
    },
    "BCIC2020_3": {
        "subdir": "BCIC2020_3",
        "num_classes": 5,
        "is_regression": False,
        "head": "temporal",
        "ch_names": [
            "FP1", "FP2", "F7", "F3", "FZ", "F4", "F8", "FC5", "FC1",
            "FC2", "FC6", "T7", "C3", "CZ", "C4", "T8", "TP9", "CP5",
            "CP1", "CP2", "CP6", "TP10", "P7", "P3", "PZ", "P4", "P8",
            "PO9", "O1", "OZ", "O2", "PO10", "AF7", "AF3", "AF4", "AF8",
            "F5", "F1", "F2", "F6", "FT9", "FT7", "FC3", "FC4", "FT8",
            "FT10", "C5", "C1", "C2", "C6", "TP7", "CP3", "CPZ", "CP4",
            "TP8", "P5", "P1", "P2", "P6", "PO7", "PO3", "POZ", "PO4", "PO8",
        ],
    },
    "P300_Speller": {
        "subdir": "P300_Speller",
        "num_classes": 2,
        "is_regression": False,
        "head": "temporal",
        "ch_names": ["FZ", "CZ", "P3", "PZ", "P4", "PO7", "PO8", "OZ"],
    },
}

_ROOT_HINT = (
    "Set the CHORD_DATA_ROOT environment variable to the directory holding the "
    "datasets, or pass --data_root."
)


def resolve_data_root(override=None):
    """Return the dataset root as an absolute path.

    ``override`` (a ``--data_root`` argument) wins over ``CHORD_DATA_ROOT``.
    """
    root = Path(override) if override else DATA_ROOT
    return root.expanduser().resolve()


def get_downstream(name, data_root=None):
    """Return the spec of a downstream dataset with its ``path`` resolved.

    The returned dict is a copy, so callers may annotate it freely.
    """
    if name not in DOWNSTREAM:
        raise KeyError(
            f"unknown downstream dataset '{name}'; available: "
            f"{sorted(DOWNSTREAM)}"
        )
    spec = dict(DOWNSTREAM[name])
    root = resolve_data_root(data_root)
    path = root / spec["subdir"]
    if not path.is_dir():
        raise FileNotFoundError(
            f"dataset '{name}' expects its splits under '{path}', which does "
            f"not exist. {_ROOT_HINT}"
        )
    spec["path"] = path
    return spec


def get_pretrain_corpus(name, data_root=None):
    """Return the HDF5 file of a pretraining corpus."""
    root = resolve_data_root(data_root)
    path = root / name / "dataset.hdf5"
    if not path.is_file():
        raise FileNotFoundError(
            f"pretraining corpus '{name}' expects '{path}', which does not "
            f"exist. {_ROOT_HINT}"
        )
    return path
