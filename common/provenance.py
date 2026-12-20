"""One canonical stamp, so nine branches can tell which numbers compare.

Approach C's composition baseline moved from 4.15 to 0.15 between harness
commits, and it was right to refuse to compare its new table with its old ones.
Earlier, a change in how the generator consumed its RNG silently altered every
synthetic number on the project. Only the harness can fix this, because only the
harness defines the data and the scorer.

**The commit is the wrong stamp.** It is too strict and too weak at once. Too
strict, because most commits here change docstrings and leave every number
identical, and forbidding all cross-commit comparison throws away valid
comparisons. Too weak, because the commit does not tell you whether the data
changed -- a merge, a dependency bump or an uncommitted edit can move the
numbers at a fixed revision.

So the stamp is **behavioural**: a hash of what the generator actually produces
and of what the scorer actually returns, on fixed probes. It changes when and
only when the numbers would change.

    from common.provenance import stamp_line, commensurable

    print(stamp_line())
    # base-harness@0c668f6 data:5f2a9c1e scorer:8b40d7a3

Put that line at the top of every table. Two tables are comparable when their
`data` and `scorer` fields match, whatever their commits say; when either
differs, the numbers measure different things and must not be put side by side.
`commensurable(a, b)` answers it and says which part differs.

`tools.record.log` attaches the stamp to every record automatically, so a table
built with `tools.record.table` carries it without anyone remembering.

**What the old `data:` field did not say (fixed 2026-12-19).** Until this
date the line read `data:49dcc73a`. That field is a hash of what the *synthetic
generator* produces on a fixed probe. It never looked at the file a run read,
so a run on the released training file and a run on synthetic data printed the
same `data:49dcc73a`, and every table on the project carried a stamp that could
not tell the two apart. The field is now called `synth:` (same value, same
meaning: "did the generator change"), and a separate `input:` field says what
the run actually read:

    input:real:1c05708b      the organisers' released training file, by content
    input:file:<sha8>        some other file (an edited copy, a subset, a benchmark)
    input:SYNTHETIC          rows from common.synth, no file at all
    input:MIXED(...)         both in one process; read the script before quoting it
    input:missing            a path was given and does not exist
    input:unrecorded         nothing was registered; the stamp cannot say

A script registers its input either by passing the path,
`stamp_line(input_path=path)`, or by loading through `tools.data.load_training`
(which registers the file) or `common.synth` (which registers synthetic data).

Old stamps stay readable: `parse_stamp_line` reads the legacy `data:` field as
`synth:` and sets `input` to None, and `commensurable` reports any stamp
without an `input` field as UNVERIFIED and refuses to call it comparable. The
numbers are not thrown away; they are just not evidence of which data made them.
"""
from __future__ import annotations

import hashlib
import subprocess

import numpy as np

# A fixed, cheap probe. Changing any of these invalidates every stamp ever
# written, so they are frozen: if a probe needs to change, bump PROBE_VERSION
# and say so, rather than editing a value in place.
PROBE_VERSION = 1
PROBE = dict(n_rows=120, n_groups=100, len_lo=300, len_hi=400, seed=7)

# The feature probe is deliberately two libraries, not one. This featuriser's
# width is a function of the shortest sequence in the batch, so a one-library
# probe cannot distinguish "the featuriser changed" from "the probe was short".
# 250 sits below the 29-window cap and 300 sits at it, so both the varying and
# the saturated regime are covered.
FEATURE_PROBE = dict(n_rows=24, seed=5, min_lens=(250, 300), len_span=120)

_CACHE: dict[str, str] = {}

# The released training file, hashed by `_content_sha256` (line endings
# normalised to LF, so a Windows checkout with autocrlf hashes the same as the
# CRLF file the organisers published and the LF copy a Linux checkout may make).
# Raw sha256 of the committed bytes is 5eb21485...cd4884; the file has CRLF
# line endings. Source: Data/WinOmicsHack_YP_IRES_train.tsv, commit 65ba453,
# byte-identical to YP-Biotech/KSEWinOmicsHackathon2026.
RELEASED_TRAIN_SHA256 = "1c05708b51c4821c9f56995bcb5c232025d71485f7d48ff28a1d97ba11998e7e"

# What this process has read. Filled by `note_input_file` and
# `note_synthetic`; read by `input_fingerprint` when no path is passed.
_INPUTS: dict[str, set] = {"files": set(), "synthetic": set()}
_SUPPRESS_SYNTH_NOTE = [0]   # >0 while the generator probe itself is running


def _content_sha256(path: str) -> str:
    md = hashlib.sha256()
    with open(path, "rb") as fh:
        md.update(fh.read().replace(b"\r\n", b"\n"))
    return md.hexdigest()


def _file_label(path: str) -> str:
    import os
    if not os.path.isfile(path):
        return "missing"
    try:
        h = _content_sha256(path)
    except OSError:
        return "unreadable"
    return f"real:{h[:8]}" if h == RELEASED_TRAIN_SHA256 else f"file:{h[:8]}"


def note_input_file(path: str) -> None:
    """Record that this process read `path` as training data. Never raises."""
    try:
        _INPUTS["files"].add(_file_label(str(path)))
    except Exception:
        _INPUTS["files"].add("unreadable")


def note_synthetic(regime: str = "?") -> None:
    """Record that this process generated synthetic rows. Called by common.synth."""
    if _SUPPRESS_SYNTH_NOTE[0] == 0:
        _INPUTS["synthetic"].add(str(regime))


def reset_inputs() -> None:
    """Forget what was read. For tests, and for a script that runs several arms."""
    _INPUTS["files"].clear()
    _INPUTS["synthetic"].clear()


def input_fingerprint(path: str | None = None) -> str:
    """What the run read, as one token. See the module docstring for the values.

    With `path`, hashes that file and nothing else. Without it, reports what
    loaders registered in this process. Never raises: a stamp that cannot be
    printed gets dropped from the table, which is worse than a stamp that says
    `unreadable`.
    """
    if path is not None:
        return _file_label(str(path))
    files = sorted(_INPUTS["files"])
    syn = bool(_INPUTS["synthetic"])
    if files and syn:
        return "MIXED(" + "+".join(files) + "+SYNTHETIC)"
    if syn:
        return "SYNTHETIC"
    if len(files) == 1:
        return files[0]
    if files:
        return "MIXED(" + "+".join(files) + ")"
    return "unrecorded"


def input_is_real(token: str | None) -> bool:
    """True only for the released training file, matched by content."""
    return bool(token) and str(token).startswith("real:")


def _short(h: str) -> str:
    return h[:8]


def _hash_arrays(*parts) -> str:
    md = hashlib.sha256()
    md.update(str(PROBE_VERSION).encode())
    for p in parts:
        if isinstance(p, str):
            md.update(p.encode())
        else:
            a = np.ascontiguousarray(np.asarray(p, dtype=float))
            # round before hashing, so a last-bit change from a different BLAS
            # does not read as a change in the data
            md.update(np.round(a, 10).tobytes())
    return md.hexdigest()


def data_fingerprint() -> str:
    """Hash of what the *synthetic generator* produces on the fixed probe.

    Not a hash of any data file: identical on a real run and a synthetic one.
    Printed as `synth:` since 2026-12-19; see `input_fingerprint` for the file.

    Covers the sequences and the labels of both generators, so a change to the
    latents, the constants, the prevalence solver or the order in which draws are
    consumed all show up. A docstring change does not.
    """
    if "data" in _CACHE:
        return _CACHE["data"]
    from . import synth
    parts = []
    # The probe is not the run's data: do not let it register as synthetic input.
    _SUPPRESS_SYNTH_NOTE[0] += 1
    try:
        for regime in ("composition", "motif", "pairing"):
            d = synth.make_dataset(regime, seed=PROBE["seed"], n_rows=PROBE["n_rows"],
                                   n_groups=PROBE["n_groups"], len_lo=PROBE["len_lo"],
                                   len_hi=PROBE["len_hi"])
            parts += ["".join(d.seqs), d.y, d.groups]
        di = synth.make_ires_dataset(seed=PROBE["seed"], n_rows=PROBE["n_rows"],
                                     n_groups=PROBE["n_groups"], len_lo=PROBE["len_lo"],
                                     len_hi=PROBE["len_hi"])
        parts += ["".join(di.seqs), di.y, di.groups]
    finally:
        _SUPPRESS_SYNTH_NOTE[0] -= 1
    _CACHE["data"] = _short(_hash_arrays(*parts))
    return _CACHE["data"]


def scorer_fingerprint() -> str:
    """Hash of what the scorer returns on a fixed truth and a fixed prediction.

    A change to any block, to the constants, to the active rule or to the pair
    aggregation moves this. Reported separately from the data, because a scorer
    change invalidates comparisons even when the data is identical, and the two
    have moved independently on this project.
    """
    if "scorer" in _CACHE:
        return _CACHE["scorer"]
    from . import scoring
    rng = np.random.default_rng(11)
    n = 400
    y = np.where(rng.random((n, 3)) < 0.3,
                 rng.normal(0.8, 0.5, size=(n, 3)), -2.0 + rng.normal(size=(n, 3)))
    y[:17, 2] = np.nan
    pred = y + 0.7 * rng.normal(size=(n, 3))
    vals = []
    for agg in ("spec", "defined"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tot, det = scoring.score(y, pred, detail=True, pair_aggregate=agg)
        vals += [tot, det["s1"], det["s2"], det["s3"], det["s4"]]
    vals += list(scoring.KAPPA) + list(scoring.R_HI) + [scoring.R_LO]
    _CACHE["scorer"] = _short(_hash_arrays(np.asarray(vals)))
    return _CACHE["scorer"]


def features_fingerprint() -> str:
    """Hash of the realised feature matrix on a fixed two-length reference library.

    Added because the data and scorer fingerprints did not cover the featuriser,
    and on one night three separate threads reported three different widths for
    the same function. Two of those were probes on libraries with different
    minimum lengths -- correct behaviour, read as a defect -- and one was a
    branch's own wider matrix reported under the shared function's name. None of
    them would have moved `data` or `scorer`, so the stamp said "comparable"
    while the matrices differed by hundreds of columns.

    It covers the shared entry point only. A branch that concatenates its own
    block and reports a score against that matrix has a matching fingerprint and
    a different matrix -- which is exactly the case that prompted this field, and
    the field would not have caught it. Only the width quoted beside the score
    catches that one. This makes a change to the *shared* featuriser impossible
    to miss, which is the narrower thing it is for.

    Hashes the values, not only the widths, so a change that keeps the width and
    moves the content also shows. Cheap by construction: 48 short sequences, no
    folding, no alignment. A branch whose `build_features` raises -- a missing
    dependency, usually -- fingerprints as `nofeat` rather than taking the whole
    stamp down with it, because a stamp that cannot be printed gets dropped from
    the table entirely.
    """
    if "feat" in _CACHE:
        return _CACHE["feat"]
    from . import models
    rng = np.random.default_rng(FEATURE_PROBE["seed"])
    parts, widths = [], []
    for min_len in FEATURE_PROBE["min_lens"]:
        seqs = [min_len * "A"]          # pins the minimum, hence the window count
        seqs += ["".join(rng.choice(list("ACGU"),
                                    size=int(rng.integers(min_len, min_len + FEATURE_PROBE["len_span"]))))
                 for _ in range(FEATURE_PROBE["n_rows"] - 1)]
        try:
            X = np.asarray(models.build_features(seqs), dtype=float)
        except Exception:
            _CACHE["feat"] = "nofeat"
            return _CACHE["feat"]
        widths.append(X.shape[1])
        parts += [f"minlen{min_len}w{X.shape[1]}", X]
    _CACHE["feat"] = _short(_hash_arrays(*parts))
    return _CACHE["feat"]


def feature_widths() -> list:
    """The realised widths behind the `feat` field, for reading in plain numbers."""
    from . import models
    out = []
    rng = np.random.default_rng(FEATURE_PROBE["seed"])
    for min_len in FEATURE_PROBE["min_lens"]:
        seqs = [min_len * "A"]
        seqs += ["".join(rng.choice(list("ACGU"),
                                    size=int(rng.integers(min_len, min_len + FEATURE_PROBE["len_span"]))))
                 for _ in range(FEATURE_PROBE["n_rows"] - 1)]
        try:
            out.append((min_len, int(np.asarray(models.build_features(seqs)).shape[1])))
        except Exception as e:
            out.append((min_len, f"raised: {type(e).__name__}"))
    return out


def git_rev() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=5).stdout.strip() or "?"
    except Exception:
        return "?"


def git_branch() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"],
                              capture_output=True, text=True, timeout=5).stdout.strip() or "?"
    except Exception:
        return "?"


def git_dirty() -> bool:
    try:
        out = subprocess.run(["git", "status", "--porcelain"],
                             capture_output=True, text=True, timeout=10).stdout
        return bool(out.strip())
    except Exception:
        return False


def stamp(input_path: str | None = None) -> dict:
    """The full stamp. `input`, `synth` and `scorer` decide comparability.

    `synth` is the generator fingerprint that used to be printed as `data`.
    """
    return {"branch": git_branch(), "rev": git_rev(), "dirty": git_dirty(),
            "input": input_fingerprint(input_path),
            "synth": data_fingerprint(), "scorer": scorer_fingerprint(),
            "feat": features_fingerprint(), "probe": PROBE_VERSION}


def stamp_line(s: dict | None = None, input_path: str | None = None) -> str:
    """The one canonical line to put above every table."""
    s = s or stamp(input_path)
    dirty = "+dirty" if s.get("dirty") else ""
    return (f"{s['branch']}@{s['rev']}{dirty} input:{s.get('input') or 'unrecorded'} "
            f"synth:{_synth_of(s)} scorer:{s['scorer']} feat:{s.get('feat', '-')}")


def _synth_of(s: dict):
    """The generator fingerprint, whichever name the stamp used for it."""
    return s.get("synth", s.get("data"))


def parse_stamp_line(text: str) -> dict:
    """Read a stamp line back, old format or new.

    A line written before 2026-12-19 carries `data:<hash>` and no `input:`. The
    hash is the generator fingerprint, so it is read into `synth`, and `input`
    is None: unknown, not real, not synthetic. `legacy` says which kind it was.
    """
    import re
    out: dict = {}
    m = re.match(r"\s*(\S+?)@(\S+?)(\+dirty)?(?=\s)", text + " ")
    if m:
        out.update(branch=m.group(1), rev=m.group(2), dirty=bool(m.group(3)))
    for key, val in re.findall(r"\b(input|synth|data|scorer|feat):(\S+)", text):
        out[key] = val
    out["legacy"] = "input" not in out
    if "synth" not in out and "data" in out:
        out["synth"] = out.pop("data")
    out.setdefault("input", None)
    out["probe"] = PROBE_VERSION if out["legacy"] else out.get("probe", PROBE_VERSION)
    return out


def commensurable(a: dict, b: dict) -> dict:
    """Can two sets of numbers be put side by side?

    Comparability is decided by behaviour, not by the commit: the input file,
    the generator and the scorer. Two different commits with matching
    fingerprints produce identical numbers and compare fine, which is the common
    case here because most commits change prose. A `dirty` flag on either side
    is a warning rather than a verdict.

    A stamp with no `input` -- every stamp written before 2026-12-19 -- is
    UNVERIFIED: its old `data:` field is the generator hash, the same on a real
    run and a synthetic one, so it does not say which data made the numbers.
    Such a pair is reported not comparable, with `verified` False, and the note
    says why. `unrecorded`, `missing` and `unreadable` inputs count the same way:
    two runs that both do not know what they read are not known to agree.
    """
    unknown_tokens = (None, "", "unrecorded", "missing", "unreadable", "?")
    ia, ib = a.get("input"), b.get("input")
    verified = ia not in unknown_tokens and ib not in unknown_tokens
    sa, sb = _synth_of(a), _synth_of(b)
    diff = []
    if verified and ia != ib:
        diff.append("input")
    if sa != sb:
        diff.append("synth")
    for k in ("scorer", "probe"):
        if a.get(k) != b.get(k):
            diff.append(k)
    # `feat` was added after the first tables were written. A stamp that predates
    # it carries no value, and a missing value is unknown, not equal: that is a
    # caveat on the comparison, not a verdict against it. Two present values that
    # differ is a verdict.
    feat_known = a.get("feat") is not None and b.get("feat") is not None
    if feat_known and a.get("feat") != b.get("feat"):
        diff.append("feat")
    unknown = (" The feature fingerprint is missing on one side, so the two may "
               "still be on different feature matrices; check the width printed "
               "beside each score." if not feat_known else "")
    ok = verified and not diff
    what = {"input": "the runs read different data",
            "synth": "the generator produces different data",
            "scorer": "the scorer returns different numbers",
            "feat": "the featuriser produces a different matrix",
            "probe": "the probe itself changed, so no stamp across it compares"}
    if ok:
        kind = "synthetic data" if ia == "SYNTHETIC" else f"input {ia}"
        note = (f"comparable: same {kind}, same generator output and same scorer behaviour"
                + (", though one side was recorded with uncommitted changes"
                   if a.get("dirty") or b.get("dirty") else "")
                + "." + unknown)
    elif not verified:
        sides = [n for n, v in (("first", ia), ("second", ib)) if v in unknown_tokens]
        note = ("UNVERIFIED: the " + " and ".join(sides) + " stamp does not record "
                "which data the run read (a stamp from before 2026-12-19 carries only "
                "the generator hash, identical on real and synthetic runs). The "
                "numbers are readable but not evidence; re-run with an input stamp "
                "before putting them side by side."
                + (" Also: " + "; ".join(what[k] for k in diff) + "." if diff else "")
                + unknown)
    else:
        note = ("NOT comparable: " + "; ".join(what[k] for k in diff)
                + ". Re-run one side rather than quoting both." + unknown)
    return {"comparable": bool(ok), "differs": diff, "note": note,
            "feat_known": bool(feat_known), "verified": bool(verified)}
