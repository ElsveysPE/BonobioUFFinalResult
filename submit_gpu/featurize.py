"""Fixed-width, length-safe, N-safe sequence featuriser for Sunday inference.

Unlike `common.features.ires_lowdim_matrix` (whose anchored-window count shrinks if
a test sequence is < 300 nt and appends 29 coverage columns if any 'N' is present),
this featuriser has a STRICTLY INVARIANT column width for ANY input sequences
(including N=0, short sequences < 300 nt, sequences > 1000 nt, lowercase, U/T, or 'N').
Zero ViennaRNA dependency.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import features as _f  # noqa: E402

WIDTH_K6 = 4099
WIDTH_K4_NO_LEN = 340  # 4 + 16 + 64 + 256
WIDTH_REGION = 26
WIDTH_K6_LEN = WIDTH_K6 + WIDTH_REGION          # 4125
WIDTH_K6_RICH = WIDTH_K6 + WIDTH_K4_NO_LEN + WIDTH_REGION  # 4465


def length_and_region_features(seqs: list[str]) -> np.ndarray:
    """26 fixed-width descriptors: length regime + 5'/mid/3'/3'-60nt GC & skew + U/CU-tracts."""
    if not seqs:
        return np.zeros((0, WIDTH_REGION), dtype=np.float32)
    rows = []
    for raw in seqs:
        s = raw.upper().replace("U", "T")
        L = len(s)
        L_safe = max(L, 1)

        def gc_sk(seg: str) -> list[float]:
            n = max(len(seg), 1)
            a, c, g, t = seg.count("A"), seg.count("C"), seg.count("G"), seg.count("T")
            gc = (g + c) / n
            at_sk = (a - t) / max(a + t, 1)
            gc_sk = (g - c) / max(g + c, 1)
            return [gc, at_sk, gc_sk, (c + t) / n]

        p5 = s[:150]
        p3 = s[-150:]
        pm = s[L // 3: 2 * L // 3]
        p60 = s[-60:]
        rows.append([
            L / 1000.0, np.log(L_safe), float(L >= 500), float(L >= 550), float(L >= 650), float(L < 450),
            *gc_sk(s), *gc_sk(p5), *gc_sk(pm), *gc_sk(p3), *gc_sk(p60),
        ])
    X = np.asarray(rows, dtype=np.float32)
    assert X.shape == (len(seqs), WIDTH_REGION)
    return X


def build_sequence_features(seqs: list[str], mode: str = "k6_4099") -> np.ndarray:
    """Build fixed-width float32 sequence matrix.

    Modes:
      - 'k6_4099': 4099 cols (exact verify/real_k6.py 6-mers + length triple)
      - 'k6_len' : 4125 cols (kmer_6_4099 + 26 length/region descriptors)
      - 'k6_rich': 4465 cols (kmer_6_4099 + kmer1_4 [340] + 26 length/region descriptors)
    """
    widths = {"k6_4099": WIDTH_K6, "k6_len": WIDTH_K6_LEN, "k6_rich": WIDTH_K6_RICH}
    if mode not in widths:
        raise ValueError(f"Unknown feature mode: {mode!r}; expected one of {sorted(widths)}")
    expected = widths[mode]
    if not seqs:
        return np.zeros((0, expected), dtype=np.float32)

    X_k6 = _f.kmer_matrix(seqs, ks=(6,), with_length=True).astype(np.float32)
    if mode == "k6_4099":
        X = X_k6
    elif mode == "k6_len":
        X = np.hstack([X_k6, length_and_region_features(seqs)]).astype(np.float32)
    else:
        X_k4 = _f.kmer_matrix(seqs, ks=(1, 2, 3, 4), with_length=False).astype(np.float32)
        X = np.hstack([X_k6, X_k4, length_and_region_features(seqs)]).astype(np.float32)

    if X.shape != (len(seqs), expected):
        raise ValueError(f"Feature width mismatch for {mode}: got {X.shape}, expected {(len(seqs), expected)}")
    if not np.isfinite(X).all():
        raise ValueError(f"Non-finite values in sequence feature matrix ({mode})")
    return X
