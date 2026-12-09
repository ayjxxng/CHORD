"""Participant-disjoint splits for corpora windowed into a staging directory.

Each window file name starts with its participant identifier, followed by an
underscore (e.g. ``12_3_4_0.pkl`` -> participant ``12``). Participants are ordered,
optionally permuted, and cut at fixed positions; every window of a participant goes
to the same split.
"""
import shutil
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test")


def participant_of(path):
    """Participant identifier: the file name up to its first underscore."""
    name = Path(path).name
    head, sep, _ = name.partition("_")
    if not sep or not head:
        raise SystemExit(f"cannot read a participant identifier from {name}")
    return head


def assign_participants(key, participants, order, cut, seed=None):
    """Map each participant to ``train``, ``val`` or ``test``.

    ``order`` is the sort key (``int`` or ``str``), ``cut`` the numbers of training
    and validation participants, and ``seed`` an optional NumPy ``default_rng`` seed
    that permutes the ordered participants. The remaining participants form the test
    split.
    """
    ordered = sorted(set(participants), key=order)
    if seed is not None:
        ordered = list(ordered)
        np.random.default_rng(seed).shuffle(ordered)
    n_train, n_val = cut
    if len(ordered) < n_train + n_val + 1:
        raise SystemExit(
            f"[{key}] found {len(ordered)} participants; the split needs at "
            f"least {n_train + n_val + 1}"
        )
    return {
        p: ("train" if i < n_train else "val" if i < n_train + n_val else "test")
        for i, p in enumerate(ordered)
    }


def split_by_participant(key, src_dir, dst_dir, order, cut, seed=None):
    """Copy ``src_dir/*.pkl`` into ``dst_dir/{train,val,test}/``."""
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    files = sorted(src_dir.glob("*.pkl"))
    if not files:
        raise SystemExit(f"[{key}] no .pkl files under {src_dir}")

    assign = assign_participants(
        key, [participant_of(f) for f in files], order, cut, seed)

    counts = dict.fromkeys(SPLITS, 0)
    for split in SPLITS:
        (dst_dir / split).mkdir(parents=True, exist_ok=True)
    for f in files:
        split = assign[participant_of(f)]
        shutil.copy2(f, dst_dir / split / f.name)
        counts[split] += 1

    n_part = {s: sum(v == s for v in assign.values()) for s in SPLITS}
    print(f"[{key}] participants " +
          " / ".join(f"{s} {n_part[s]}" for s in SPLITS) +
          "; windows " + " / ".join(f"{s} {counts[s]}" for s in SPLITS))
    print(f"Completed: {dst_dir}")
