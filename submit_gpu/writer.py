"""Submission writer with template-authority column resolution and strict positivity checks.

Verified against YP-Biotech/KSEWinOmicsHackathon2026/Submission/submission_template.csv:
official columns are `guid, sequence, rel_mtubes, rel_tcell, rel_hepa`. If a template
explicitly carries `ch1, ch2, ch3`, those columns are filled instead; if it carries
neither, `rel_mtubes, rel_tcell, rel_hepa` are appended.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

REL_COLS = ["rel_mtubes", "rel_tcell", "rel_hepa"]
SPEC_COLS = ["ch1", "ch2", "ch3"]
# Tripwire: 2**60 is astronomically above any biological ratio; prevents silent overflow/underflow.
LOG2_BOUND = 60.0
MIN_FLOAT32_POS = float(np.finfo(np.float32).tiny)


def resolve_columns(template: pd.DataFrame) -> tuple[list[str], bool]:
    if all(c in template.columns for c in REL_COLS):
        return list(REL_COLS), True
    if all(c in template.columns for c in SPEC_COLS):
        return list(SPEC_COLS), True
    return list(REL_COLS), False


def write_submission(template: pd.DataFrame, y_log2: np.ndarray, out_path: str) -> pd.DataFrame:
    y_log2 = np.asarray(y_log2, dtype=np.float64)
    if y_log2.ndim != 2 or y_log2.shape[1] != 3:
        raise ValueError(f"Expected y_log2 shape (n, 3), got {y_log2.shape}")
    if len(template) != len(y_log2):
        raise ValueError(f"Row mismatch: template has {len(template)} rows, predictions have {len(y_log2)}")

    cols, existed = resolve_columns(template)
    out = template.copy()

    # Handle header-only (0-row) templates cleanly (approach-s contract).
    if len(template) == 0:
        for c in cols:
            if c not in out.columns:
                out[c] = pd.Series(dtype=np.float64)
        os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
        out.to_csv(out_path, index=False)
        return out

    if not np.isfinite(y_log2).all():
        n_bad = int((~np.isfinite(y_log2)).sum())
        raise ValueError(f"Refusing to write: {n_bad} non-finite log2 prediction(s)")
    if (np.abs(y_log2) > LOG2_BOUND).any():
        raise ValueError(
            f"Refusing to write: prediction exceeds |log2|>{LOG2_BOUND} (max {np.abs(y_log2).max():.2f})"
        )

    ratios = np.exp2(y_log2)
    if not np.isfinite(ratios).all() or (ratios <= 0.0).any():
        raise ValueError("Refusing to write: non-positive or non-finite ratio after exp2")
    if (np.float32(ratios) <= 0.0).any():
        raise ValueError(f"Refusing to write: ratio underflows float32 (min {ratios.min():.3e} < {MIN_FLOAT32_POS:.3e})")

    for i, c in enumerate(cols):
        out[c] = ratios[:, i]

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    out.to_csv(out_path, index=False)
    action = "filled existing" if existed else "appended"
    print(f"[writer] {action} columns {cols} -> {out_path} ({len(out)} rows)", flush=True)
    for i, c in enumerate(cols):
        print(f"  {c:12s}: min={ratios[:, i].min():.4f}  med={np.median(ratios[:, i]):.4f}  max={ratios[:, i].max():.4f}", flush=True)
    return out


def write_single_channel_specialist(
    template: pd.DataFrame,
    y_log2_1d: np.ndarray,
    col_name: str,
    out_path: str,
) -> pd.DataFrame:
    """Write a single-cell-type specialist CSV (9-pt bonus) with identical positivity & float32 guards."""
    y_1d = np.asarray(y_log2_1d, dtype=np.float64).reshape(-1)
    if len(template) != len(y_1d):
        raise ValueError(f"Specialist row mismatch: template {len(template)} vs preds {len(y_1d)}")

    base_cols = [c for c in ("guid", "sequence") if c in template.columns]
    out = template[base_cols].copy()
    if len(template) == 0:
        out[col_name] = pd.Series(dtype=np.float64)
        os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
        out.to_csv(out_path, index=False)
        return out

    if not np.isfinite(y_1d).all():
        raise ValueError(f"Refusing to write specialist {col_name}: non-finite log2 prediction(s)")
    if (np.abs(y_1d) > LOG2_BOUND).any():
        raise ValueError(f"Refusing to write specialist {col_name}: |log2|>{LOG2_BOUND}")
    ratios = np.exp2(y_1d)
    if not np.isfinite(ratios).all() or (ratios <= 0.0).any() or (np.float32(ratios) <= 0.0).any():
        raise ValueError(f"Refusing to write specialist {col_name}: non-positive or float32-underflow ratio")

    out[col_name] = ratios
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    out.to_csv(out_path, index=False)
    return out
