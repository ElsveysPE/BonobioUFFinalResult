"""Turning log2 predictions into the submitted file.

Two things this does that are easy to get wrong.

**Column names.** The organisers' own `Submission/submission_template.csv` carries
`guid,sequence,rel_mtubes,rel_tcell,rel_hepa`, and that is the authority. Our
`task_spec.md` section 3 names `ch1, ch2, ch3`, which is an abstraction of ours and
not what gets submitted. The writer reads the header the template already carries and
fills whichever spelling it finds, so a template that still used `ch*` would be
honoured. **If the template carries neither — a bare `guid, sequence` file — the
organisers' spelling is appended**, because that is what the real template ships and
a benchmark file without prediction columns is the case the inference script is
specified to accept.

**Strict positivity.** Section 3 says non-positive values are rejected, not
clipped. 2**x is positive for every finite x, so the only way to emit a
non-positive number is to let a NaN or an inf through; the writer therefore
checks the written column, not the log-space one.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.pipeline import config  # noqa: E402

# Our own abstraction, kept only so a template that uses it is still honoured.
SPEC_COLS = ["ch1", "ch2", "ch3"]

# 2**700 is still finite in float64; beyond ~1020 it is inf. A prediction that
# far out means the model broke, so the bound is a tripwire, not a clip.
LOG2_BOUND = 60.0


def resolve_columns(template: pd.DataFrame):
    """Which three column names to fill, and whether they already exist."""
    if all(c in template.columns for c in SPEC_COLS):
        return SPEC_COLS, True
    if all(c in template.columns for c in config.REL_COLS):
        return list(config.REL_COLS), True
    # Neither spelling present: append the organisers', not ours.
    return list(config.REL_COLS), False


def write(template: pd.DataFrame, y_log2: np.ndarray, out_path: str) -> pd.DataFrame:
    """Fill the prediction columns and write the file. Returns the frame."""
    if len(template) != len(y_log2):
        raise ValueError(f"{len(template)} template rows vs {len(y_log2)} predictions")

    if not np.isfinite(y_log2).all():
        n = int((~np.isfinite(y_log2)).sum())
        raise ValueError(f"{n} non-finite log2 prediction(s); refusing to write")
    over = np.abs(y_log2) > LOG2_BOUND
    if over.any():
        raise ValueError(
            f"{int(over.sum())} prediction(s) beyond |log2 r| = {LOG2_BOUND}, max "
            f"{np.abs(y_log2).max():.1f}. Exponentiating these would overflow or "
            f"underflow to zero and be rejected. The model is broken, not the bound.")

    cols, existed = resolve_columns(template)
    if not existed:
        print(f"  template carries neither {list(config.REL_COLS)} nor {SPEC_COLS}; "
              f"appending the organisers' spelling {cols}")
    print(f"  writing channels into columns {cols} (channel order: mtubes, tcell, hepa)")

    out = template.copy()
    r = np.exp2(y_log2)
    for i, c in enumerate(cols):
        out[c] = r[:, i]

    vals = out[cols].to_numpy(dtype=float)
    if not np.isfinite(vals).all() or (vals <= 0).any():
        raise ValueError("written values are not all finite and strictly positive")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"  wrote {len(out)} rows x {len(out.columns)} columns -> {out_path}")
    print(f"  ratio ranges: " + "  ".join(
        f"{c} [{vals[:, i].min():.3f}, {vals[:, i].max():.3f}]" for i, c in enumerate(cols)))
    return out
