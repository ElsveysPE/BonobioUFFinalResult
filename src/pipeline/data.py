"""Reading the training file and the benchmark template.

Two readers, deliberately separate. The training file carries labels, clusters
and families; the template carries a guid and a sequence and nothing else. Making
one function serve both is how a missing label column becomes a column of zeros.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.pipeline import config  # noqa: E402


def _read_table(path: str) -> pd.DataFrame:
    """Read csv/tsv/xlsx by sniffing the delimiter rather than trusting the suffix.

    The organisers shipped the training set as .tsv; the submission template is
    described as a CSV. A .csv that is really tab-separated reads as one column
    and every downstream check passes on garbage, so the delimiter is sniffed.
    """
    if path.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        head = fh.readline()
    delim = "\t" if head.count("\t") > head.count(",") else ","
    return pd.read_csv(path, sep=delim)


def read_training(path: str):
    """Return (seqs, y, active, groups, families).

    y is log2 of the rel_* columns with NaN where the channel is unobserved.
    Non-positive ratios are treated as unobserved rather than clipped: log2 of a
    zero is not a label, and task_spec.md section 3 rejects non-positive values
    rather than clipping them, so the symmetry is intentional.
    """
    df = _read_table(path)
    missing = [c for c in ["sequence", *config.REL_COLS] if c not in df.columns]
    if missing:
        raise ValueError(f"training file {path} is missing columns {missing}")

    seqs = df["sequence"].astype(str).str.upper().str.replace("U", "T").tolist()
    raw = df[config.REL_COLS].to_numpy(dtype=float)
    y = np.where(np.isfinite(raw) & (raw > 0), np.log2(np.where(raw > 0, raw, 1.0)), np.nan)

    if all(c in df.columns for c in config.ACTIVE_COLS):
        active = df[config.ACTIVE_COLS].to_numpy(dtype=float) > 0.5
    else:
        # RESULTS.md section 1(d): the provided active_* columns agree with y > 0
        # on all 1686 rows, 0 disagreements. So deriving them costs nothing when
        # they are absent, and this is not a silent substitution of a different
        # positive set.
        active = np.where(np.isfinite(y), y > 0, False)

    if "cluster" not in df.columns:
        raise ValueError(
            "training file has no `cluster` column. The evaluation split is "
            "group-disjoint over the organisers' own identity clusters; building "
            "a replacement from shared k-mers changes the question the score "
            "answers (see tools/groups.py). Pass a file that has it.")
    groups = df["cluster"].to_numpy()
    families = df["family"].fillna("(blank)").astype(str).to_numpy() if "family" in df else None
    return seqs, y, active, groups, families


def read_template(path: str):
    """Return (dataframe, seqs) for the benchmark template.

    The frame is returned untouched so the writer can carry every column through
    unchanged, including a `sequence` column that task_spec.md section 3 says is
    not scored but must still be present.

    The organisers' `Submission/submission_template.csv` is a SHAPE, not an
    input: header plus 271 entirely blank rows, CRLF-terminated and with no
    trailing newline, while the scoring leaflet puts the benchmark at N = 430 --
    so even its row count says nothing. So the blank template is a
    file this script must refuse, loudly, naming what to pass instead -- and the
    refusal has to be explicit rather than incidental. On pandas 3 an all-blank
    column survives `astype(str)` as NA and the run happens to die later with
    "object of type 'float' has no len()"; on pandas 2 the same column becomes
    the literal string "nan", which is 3 characters, gets 5'-padded to 300 nt by
    featurize, and produces a complete, plausible, entirely meaningless
    submission. The behaviour must not depend on which pandas is installed.
    """
    df = _read_table(path)
    if "sequence" not in df.columns:
        raise ValueError(
            f"template {path} has no `sequence` column; found {list(df.columns)}")

    # An empty frame must not borrow the blank-template message: `.all()` on an
    # empty column is True, so a header-only file used to be reported as "every
    # one of its 0 rows has an empty sequence", which names the wrong problem.
    if len(df) == 0:
        raise ValueError(
            f"{path}: the file has a header but no data rows. Nothing to predict "
            f"on. If this is the benchmark, it did not download fully.")

    raw = df["sequence"]
    blank = raw.isna() | raw.astype("string").fillna("").str.strip().isin(
        ["", "nan", "NaN", "None", "NA"])
    if bool(blank.all()):
        raise ValueError(
            f"{path}: every one of its {len(df)} rows has an empty `sequence`. "
            f"This is the organisers' blank submission_template.csv, which is a "
            f"column-shape illustration -- its row count is not the benchmark's, "
            f"and the scoring leaflet puts the benchmark at N = 430 -- not an "
            f"input. Pass the released benchmark "
            f"file with the sequences in it. Predicting on blank rows would write "
            f"430 plausible numbers that mean nothing.")
    if bool(blank.any()):
        raise ValueError(
            f"{path}: {int(blank.sum())} of {len(df)} rows have an empty `sequence` "
            f"(first at row {int(blank.idxmax()) + 2} of the file). Refusing to "
            f"invent predictions for them. Every benchmark row needs a sequence; "
            f"if the organisers really shipped blanks, decide explicitly what goes "
            f"in those rows rather than letting the featuriser pad them.")

    seqs = raw.astype(str).str.upper().str.replace("U", "T").str.strip().tolist()

    # The alphabet is ACGT only on all 1686 training rows (RESULTS.md 1(a)). A
    # row of prose, a header read as data or a truncated cell shows up here
    # rather than as a feature vector built from whatever the characters were.
    bad = {i: s[:40] for i, s in enumerate(seqs) if set(s) - set("ACGT")}
    if bad:
        first = next(iter(bad))
        raise ValueError(
            f"{path}: {len(bad)} sequence(s) contain characters outside ACGT "
            f"(row {first + 2} of the file begins {bad[first]!r}, offending "
            f"characters {sorted(set(bad[first]) - set('ACGT'))}). U is folded to "
            f"T on read, so this is not an RNA spelling. Fix the input rather than "
            f"featurising unknown symbols as if they were bases.")

    # The submission is joined to the truth by `guid` (task_spec.md section 3,
    # and src/evaluation/io.py rejects a submission whose guids do not match).
    # A duplicate guid means the organisers cannot join our rows unambiguously,
    # and nothing downstream would notice: the file would be written, accepted
    # by every check here, and scored against whichever row won the join.
    if "guid" in df.columns:
        g = df["guid"].astype(str)
        dup = g[g.duplicated(keep=False)]
        if len(dup):
            worst = dup.value_counts()
            raise ValueError(
                f"{path}: {len(dup)} rows share {len(worst)} duplicated `guid` "
                f"value(s), e.g. {worst.index[0]!r} on {int(worst.iloc[0])} rows. "
                f"The submission is joined to the truth by guid, so duplicates "
                f"would be scored against whichever row won the join. Refusing "
                f"rather than writing a file that cannot be joined.")
    return df, seqs
