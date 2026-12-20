"""Safe training and benchmark-template readers (delimiter-sniffed, schema-checked)."""
from __future__ import annotations

import csv
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd

REL_COLS = ["rel_mtubes", "rel_tcell", "rel_hepa"]
ACT_COLS = ["active_mtubes", "active_tcell", "active_hepa"]


def _sniff_delimiter(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".tsv":
        return "\t"
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        sample = fh.read(4096)
    first = sample.splitlines()[0] if sample.splitlines() else ""
    if "\t" in first and first.count("\t") >= first.count(","):
        return "\t"
    if "," in first:
        return ","
    try:
        return csv.Sniffer().sniff(sample, delimiters=",\t;").delimiter
    except csv.Error:
        return ","


def read_table(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(path)
    sep = _sniff_delimiter(path)
    return pd.read_csv(path, sep=sep)


def _is_blank(col: pd.Series) -> pd.Series:
    """True where a cell carries no sequence, however the reader spelled it.

    On pandas 2 an all-blank column read from CSV becomes the literal string
    "nan"; on pandas 3 it stays NA. Either way it must count as missing, because
    "nan" is three characters that the featuriser would happily pad to 300 nt
    and turn into a plausible, meaningless submission. See the same reasoning in
    src/pipeline/data.py:read_template.
    """
    return col.isna() | col.astype("string").fillna("").str.strip().isin(
        ["", "nan", "NaN", "None", "NA"])


def read_sequence_sidecar(path: str) -> dict:
    """guid -> sequence, from a FASTA or a table carrying `guid` and `sequence`.

    Used only when the benchmark template arrives without its sequences. The
    pipeline cannot featurise what it does not have, so the alternative to this
    is not degraded predictions, it is no predictions at all.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext in (".fa", ".fasta", ".fna", ".txt"):
        out, guid, chunks = {}, None, []
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    if guid is not None:
                        out[guid] = "".join(chunks)
                    guid, chunks = line[1:].split()[0], []
                else:
                    chunks.append(line)
        if guid is not None:
            out[guid] = "".join(chunks)
        if not out:
            raise ValueError(f"Sequence file {path} holds no FASTA records")
        return out

    df = read_table(path)
    missing = [c for c in ("guid", "sequence") if c not in df.columns]
    if missing:
        raise ValueError(
            f"Sequence file {path} is missing column(s) {missing}; found "
            f"{list(df.columns)}. Pass a FASTA, or a csv/tsv with `guid` and "
            f"`sequence` columns.")
    blank = _is_blank(df["sequence"])
    if bool(blank.any()):
        raise ValueError(
            f"Sequence file {path}: {int(blank.sum())} of {len(df)} rows have an "
            f"empty `sequence`. A sidecar exists to supply sequences, so a blank "
            f"one supplies nothing.")
    return {str(g): str(s).strip() for g, s in zip(df["guid"], df["sequence"])}


def _extract_seqs(df: pd.DataFrame, path: str, sequences_path: str = None) -> list[str]:
    """Sequences for every template row, from the template or from a sidecar.

    The organisers' committed Submission/submission_template.csv is a shape, not
    an input: a header plus blank rows. If the released benchmark arrives the
    same way, `--sequences` is the documented way through, and the failure
    without it names the flag rather than dying in the featuriser.
    """
    if "sequence" not in df.columns:
        blank = pd.Series([True] * len(df), index=df.index)
    else:
        blank = _is_blank(df["sequence"])

    if bool(blank.any()) and sequences_path:
        if "guid" not in df.columns:
            raise ValueError(
                f"File {path} has no `guid` column, so sequences from "
                f"{sequences_path} cannot be matched to its rows.")
        table = read_sequence_sidecar(sequences_path)
        guids = [str(g) for g in df["guid"].tolist()]
        absent = [g for g, b in zip(guids, blank) if b and g not in table]
        if absent:
            raise ValueError(
                f"{sequences_path} has no sequence for {len(absent)} of the "
                f"{int(blank.sum())} template rows that need one "
                f"(first: {absent[:5]}).")
        filled = [
            table[g] if b else str(s).strip()
            for g, b, s in zip(guids, blank,
                               df["sequence"] if "sequence" in df.columns else guids)
        ]
        return filled

    if bool(blank.all()) and len(df):
        raise ValueError(
            f"File {path}: every one of its {len(df)} rows has an empty "
            f"`sequence`. This is the shape of the organisers' blank "
            f"submission_template.csv, not an input -- its row count is not the "
            f"benchmark's either. Pass the released benchmark file with the "
            f"sequences in it, or pass the sequences separately with "
            f"--sequences <file.fasta|file.csv> keyed by `guid`.")
    if bool(blank.any()):
        bad = df.index[blank].tolist()[:10]
        raise ValueError(
            f"File {path} has missing/NaN sequence(s) at row(s) {bad}. Refusing "
            f"to invent predictions for them. Supply them with "
            f"--sequences <file.fasta|file.csv> keyed by `guid`, or fix the "
            f"template.")
    return [str(s).strip() for s in df["sequence"].tolist()]


def read_training(path: str):
    df = read_table(path)
    for col in ("guid", "sequence", *REL_COLS):
        if col not in df.columns:
            raise ValueError(f"Training file {path} missing required column {col!r}")
    seqs = _extract_seqs(df, path)
    guids = [str(g) for g in df["guid"].tolist()]
    raw = df[REL_COLS].to_numpy(dtype=np.float64)
    y = np.where(np.isfinite(raw) & (raw > 0.0), np.log2(np.where(raw > 0.0, raw, 1.0)), np.nan)
    if all(c in df.columns for c in ACT_COLS):
        act = df[ACT_COLS].to_numpy(dtype=np.float64) > 0.5
    else:
        act = np.isfinite(y) & (y > 0.0)
    groups = df["cluster"].to_numpy() if "cluster" in df.columns else np.arange(len(df))
    families = (
        df["family"].fillna("(blank)").replace("", "(blank)").astype(str).to_numpy()
        if "family" in df.columns
        else np.array(["(blank)"] * len(df))
    )
    ds = SimpleNamespace(seqs=seqs, guids=guids, y=y, groups=groups, source=path)
    return ds, act, families


def read_template(path: str, sequences_path: str = None) -> tuple[pd.DataFrame, list[str], list[str]]:
    df = read_table(path)
    if "sequence" not in df.columns and not sequences_path:
        raise ValueError(
            f"Template {path} missing required 'sequence' column; found "
            f"{list(df.columns)}. If the benchmark ships its sequences in a "
            f"separate file, pass it with --sequences <file.fasta|file.csv> "
            f"keyed by `guid`.")
    # The frame is returned exactly as the organisers sent it: the writer carries
    # every template column through, and a column they did not ship is not ours
    # to add. The sequences travel beside the frame, not inside it.
    seqs = _extract_seqs(df, path, sequences_path)
    guids = [str(g) for g in df["guid"].tolist()] if "guid" in df.columns else [str(i) for i in range(len(seqs))]
    return df, seqs, guids
