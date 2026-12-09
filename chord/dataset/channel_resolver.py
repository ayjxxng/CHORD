"""Turn recording-channel names into coordinates and vocabulary indices."""

from functools import lru_cache

import numpy as np

from chord.conf.channels import CHANNEL_NAME_TO_IDX, POSITION_PROXIES

CHANNEL_PREFIX = "EEG "
REFERENCE_SUFFIXES = ("-REF", "-LER", "-LE")
MASTOID = frozenset({"A1", "A2", "M1", "M2"})
NON_EEG = frozenset({"HEOL", "HEOR", "VEOL", "VEOR", "VEO", "HEO"})
NAME_ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
# Older CFC/CCP labels (e.g. BCI Competition IV dataset 1) and the 10-5 electrodes
# they correspond to.
LEGACY_NAMES = {
    "CFC1": "FCC1", "CFC2": "FCC2", "CFC3": "FCC3",
    "CFC4": "FCC4", "CFC5": "FCC5", "CFC6": "FCC6",
    "CFC7": "FTT7", "CFC8": "FTT8",
    "CCP7": "TTP7", "CCP8": "TTP8",
}
MONTAGE = "standard_1005"


@lru_cache(maxsize=1)
def standard_positions():
    """Electrode name -> ``(x, y, z)`` in metres, from the standard montage."""
    import mne

    montage = mne.channels.make_standard_montage(MONTAGE)
    return {
        name.upper(): tuple(float(v) for v in pos)
        for name, pos in montage.get_positions()["ch_pos"].items()
        if pos is not None and np.all(np.isfinite(pos))
    }


def normalize_channel_name(name):
    """Reduce a recorded channel label to its bare (current 10-5) electrode name."""
    if isinstance(name, bytes):
        name = name.decode("utf-8", errors="ignore")
    clean = str(name).strip().upper()
    if clean.startswith(CHANNEL_PREFIX):
        clean = clean[len(CHANNEL_PREFIX):].strip()
    for suffix in REFERENCE_SUFFIXES:
        if clean.endswith(suffix):
            clean = clean[: -len(suffix)]
            break
    clean = clean.strip().rstrip(".")
    return LEGACY_NAMES.get(clean, clean)


def _endpoint_position(name, positions):
    name = NAME_ALIASES.get(name, name)
    if name in positions:
        return positions[name]
    proxy = POSITION_PROXIES.get(name)
    if proxy is not None:
        return positions.get(NAME_ALIASES.get(proxy, proxy))
    return None


def resolve_channel(name, positions=None):
    """Resolve one channel label."""
    if positions is None:
        positions = standard_positions()
    name = normalize_channel_name(name)

    if name in NON_EEG:
        return None, None, "non_eeg"

    coord = _endpoint_position(name, positions)
    if coord is not None:
        return coord, 1.0, None

    if "-" not in name:
        return None, None, "unknown_channel"
    left, _, right = name.partition("-")
    left, right = left.strip(), right.strip()
    if not left or not right:
        return None, None, "unknown_channel"

    left_is_ref, right_is_ref = left in MASTOID, right in MASTOID
    if left_is_ref and right_is_ref:
        return None, None, "reference_pair"

    left_coord = _endpoint_position(left, positions)
    right_coord = _endpoint_position(right, positions)
    if left_coord is None or right_coord is None:
        return None, None, "unknown_endpoint"

    if left_is_ref:
        return right_coord, -1.0, None
    if right_is_ref:
        return left_coord, 1.0, None
    return tuple((a + b) / 2.0 for a, b in zip(left_coord, right_coord)), 1.0, None


def has_position(name):
    """Whether a recorded channel label resolves to a scalp position."""
    coord, _, _ = resolve_channel(name)
    return coord is not None


def resolve_channels(ch_names):
    """Map channel names to coordinates and name-vocabulary indices.

    Args:
        ch_names: recording-channel labels, in the row order of the signal.

    Returns:
        ``(coords, chan_idx)`` with ``coords`` of shape ``(C, 3)`` float32 in
        metres and ``chan_idx`` of shape ``(C,)`` int64. An index of ``-1``
        marks a channel absent from the name vocabulary; the decoder zeroes the
        name term for those and queries by coordinate alone.

    Raises:
        ValueError: if any name has no scalp position. Dropping it silently
            would change the channel count without the caller noticing.
    """
    positions = standard_positions()
    coords = np.zeros((len(ch_names), 3), dtype=np.float32)
    chan_idx = np.full(len(ch_names), -1, dtype=np.int64)
    unresolved = []

    for i, raw in enumerate(ch_names):
        coord, _, reason = resolve_channel(raw, positions)
        if coord is None:
            unresolved.append(f"{raw} ({reason})")
            continue
        coords[i] = coord
        chan_idx[i] = CHANNEL_NAME_TO_IDX.get(normalize_channel_name(raw), -1)

    if unresolved:
        raise ValueError(
            f"no scalp position for channel(s) {unresolved}. Add the name to "
            "POSITION_PROXIES in chord/conf/channels.py with the neighbour whose "
            "position it should borrow, or drop it from the dataset's ch_names."
        )
    return coords, chan_idx

