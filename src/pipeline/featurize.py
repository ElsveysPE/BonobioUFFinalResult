"""Feature construction with the window count pinned.

`common.features.ires_lowdim_matrix` is the measured default (499 columns: 29
3'-anchored 20/10 dinucleotide windows plus a 35-column composition core). This
module adds exactly one thing: it passes `n_windows` explicitly instead of
letting the function derive it from the shortest sequence in the batch, and it
asserts the resulting width. Nothing else is changed, so any score measured on
`models.build_features` transfers.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from common import features as _f  # noqa: E402
from src.pipeline import config  # noqa: E402


def build(seqs) -> np.ndarray:
    """(n, 499) float64 feature matrix, width pinned by config.N_WINDOWS."""
    short = [i for i, s in enumerate(seqs) if len(s) < config.MIN_LEN]
    if short:
        # Pad on the 5' side: the windows are 3'-anchored, so padding the far end
        # leaves every window that the sequence can actually fill untouched and
        # the rest filled with a constant the model has never seen as signal.
        # task_spec.md section 1 says this cannot happen; it is handled loudly
        # rather than left to produce a narrower matrix.
        print(f"  WARNING: {len(short)} sequence(s) shorter than {config.MIN_LEN} nt, "
              f"shortest {min(len(seqs[i]) for i in short)} nt. task_spec.md section 1 "
              f"declares 300 <= |s| <= 1000, so this is off-spec input. 5'-padding "
              f"with A to keep the 3'-anchored window grid aligned; rows affected: "
              f"{short[:10]}{' ...' if len(short) > 10 else ''}")
        seqs = [s if len(s) >= config.MIN_LEN else "A" * (config.MIN_LEN - len(s)) + s
                for s in seqs]

    X = np.hstack([
        _f.anchored_window_kmers(seqs, k=2, n_windows=config.N_WINDOWS,
                                 window=config.WINDOW, step=config.STEP),
        _f.ires_core_matrix(seqs),
    ]).astype(np.float64)

    if X.shape[1] != config.EXPECTED_WIDTH:
        raise ValueError(
            f"feature matrix has {X.shape[1]} columns, expected "
            f"{config.EXPECTED_WIDTH}. The column layout is frozen with the saved "
            f"model, so a width change means the model cannot be applied, not that "
            f"the expectation should be relaxed.")
    if not np.isfinite(X).all():
        bad = np.flatnonzero(~np.isfinite(X).all(axis=0))
        raise ValueError(f"non-finite feature columns {bad.tolist()}")
    return X


def layout():
    """Column names matching `build`, for slicing by name rather than position."""
    return _f.ires_lowdim_layout(n_windows=config.N_WINDOWS,
                                 window=config.WINDOW, step=config.STEP)
