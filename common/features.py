"""Sequence featurisers. Each returns a dense (n, d) float array."""
from __future__ import annotations

import numpy as np

ALPHABET = "ACGT"  # U is folded onto T, so RNA and DNA spellings agree
CODE = np.full(256, -1, dtype=np.int64)
for i, ch in enumerate(ALPHABET):
    CODE[ord(ch)] = i
    CODE[ord(ch.lower())] = i
for ch in "Uu":
    CODE[ord(ch)] = 3


def encode(seq: str) -> np.ndarray:
    a = CODE[np.frombuffer(seq.encode("ascii", "ignore"), dtype=np.uint8)]
    return a[a >= 0]  # unknown symbols dropped


def kmer_counts(seq: str, k: int) -> np.ndarray:
    """Normalised k-mer frequency vector of length 4**k."""
    a = encode(seq)
    n = len(a) - k + 1
    out = np.zeros(4 ** k)
    if n <= 0:
        return out
    code = np.zeros(n, dtype=np.int64)
    for j in range(k):
        code = code * 4 + a[j:j + n]
    np.add.at(out, code, 1.0)
    return out / n


def kmer_matrix(seqs, ks=(1, 2, 3, 4, 5, 6), with_length=True, rc_fold=False) -> np.ndarray:
    """Concatenated k-mer frequencies for several k, plus length descriptors."""
    blocks = []
    for k in ks:
        m = np.stack([kmer_counts(s, k) for s in seqs])
        if rc_fold:
            m = _fold_reverse_complement(m, k)
        blocks.append(m)
    if with_length:
        # an empty sequence would send log(L) to -inf and poison the whole matrix
        L = np.array([[max(len(s), 1)] for s in seqs], dtype=float)
        blocks.append(np.hstack([L / 1000.0, np.log(L), (L / 1000.0) ** 2]))
    return np.hstack(blocks)


def _rc_code(code: int, k: int) -> int:
    out = 0
    for _ in range(k):
        out = out * 4 + (3 - (code & 3))
        code >>= 2
    return out


def _fold_reverse_complement(m: np.ndarray, k: int) -> np.ndarray:
    """Average each k-mer with its reverse complement, keeping canonical columns.

    Do not use this on RNA. The molecule is single-stranded and the assay reads
    one strand, so a k-mer and its reverse complement are different objects;
    folding them together destroys information. It is here only for the
    double-stranded case.
    """
    n_feat = 4 ** k
    rc = np.array([_rc_code(c, k) for c in range(n_feat)])
    keep = np.array([c for c in range(n_feat) if c <= rc[c]])
    return 0.5 * (m[:, keep] + m[:, rc[keep]])


def gapped_kmer_matrix(seqs, k=3, gap=1) -> np.ndarray:
    """Frequencies of k-mer pairs separated by a fixed gap (long-range-ish)."""
    d = 4 ** k
    out = np.zeros((len(seqs), d * d), dtype=np.float32)
    for i, s in enumerate(seqs):
        a = encode(s)
        n = len(a) - (2 * k + gap) + 1
        if n <= 0:
            continue
        left = np.zeros(n, dtype=np.int64)
        right = np.zeros(n, dtype=np.int64)
        for j in range(k):
            left = left * 4 + a[j:j + n]
            right = right * 4 + a[k + gap + j:k + gap + j + n]
        np.add.at(out[i], left * d + right, 1.0)
        out[i] /= n
    return out


def composition_descriptors(seqs) -> np.ndarray:
    """Cheap global descriptors: length, GC, skews, longest run, entropy."""
    rows = []
    for s in seqs:
        a = encode(s)
        L = max(len(a), 1)
        cnt = np.bincount(a, minlength=4) / L
        gc = cnt[1] + cnt[2]
        gc_skew = (cnt[2] - cnt[1]) / max(gc, 1e-9)
        at_skew = (cnt[0] - cnt[3]) / max(cnt[0] + cnt[3], 1e-9)
        runs = np.diff(np.flatnonzero(np.r_[True, a[1:] != a[:-1], True]))
        p = cnt[cnt > 0]
        rows.append([L / 1000.0, np.log(L), gc, gc_skew, at_skew,
                     runs.max() / 20.0, runs.mean(), -(p * np.log(p)).sum()])
    return np.asarray(rows, dtype=float)


# --------------------------------------------------------------- IRES-specific
# Target domain: IRES elements driving cap-independent translation of a reporter
# in circular RNA. Feature choices follow the published IRES literature:
# U-rich and polypyrimidine content dominates IRES classifiers, and the element
# must position the ribosome at a start codon immediately downstream, so
# position relative to the 3' end carries information that a global k-mer count
# throws away.

PYRIMIDINES = (1, 3)  # C, U
# Expanded after the real-data sweep on GSE178718 showed curated low-dimensional
# motif sets beating k-mer blocks at this sample size. Spelled in DNA letters;
# U is folded onto T on the way in.
ITAF_MOTIFS = {
    # PTBP1 and relatives bind pyrimidine tracts; UCUU / UCUUC is the core unit
    "ptb_ucuu": ["TCTT", "TCTTC"],
    # poly-U and poly-C tracts
    "polyu": ["TTTTT", "TTTTTT"],
    "polyc": ["CCCCC"],
    # AU-rich elements, the family enriched in circRNA IRES-like screens
    "are": ["ATTTA", "TATTTAT"],
    # PCBP / hnRNP E binds C-rich patches
    "pcbp": ["CCTCC", "CTCCC"],
    # La / SSB associates with U-rich 3' ends
    "la_urich": ["TTTGT", "GTTTT"],
    # m6A signature, reported in circRNA IRES-like hexamers
    "rrach": ["GGACT", "AGACT", "GAACT", "AAACT"],
    "cu_repeat": ["CTCTCT", "TCTCTC"],
    "u_rich_hex": ["TTTCTT", "TTCTTT", "CTTTTC"],
    "hnrnpa1": ["TAGGGA", "TAGGGT"],
    "hnrnpl_ca": ["ACACAC", "CACACA"],
    "hur_au": ["TTTATTT", "ATTTATT"],
    "gait_like": ["CCCTCCC"],
    "py_tract_long": ["CTTTCTTTC", "TTCTTTCTT"],
    "sr_like": ["GGAGGA", "GAAGAA"],
    "polypu": ["AGGAGG", "GGAGG"],
    "start_near": ["ATGG", "GCCATGG"],
}


def _count_overlapping(s: str, sub: str) -> int:
    n, start = 0, 0
    while True:
        p = s.find(sub, start)
        if p < 0:
            return n
        n += 1
        start = p + 1


def pyrimidine_tracts(seq: str):
    """Longest and total polypyrimidine tract content, overall and at the 3' end."""
    a = encode(seq)
    if len(a) == 0:
        return [0.0] * 6
    is_py = np.isin(a, PYRIMIDINES).astype(np.int8)
    # run lengths of pyrimidine stretches
    edges = np.flatnonzero(np.r_[True, is_py[1:] != is_py[:-1], True])
    runs = np.diff(edges)
    vals = is_py[edges[:-1]]
    py_runs = runs[vals == 1] if len(runs) else np.array([0])
    tail = is_py[-100:]
    return [
        float(py_runs.max()) / 20.0 if len(py_runs) else 0.0,
        float((py_runs >= 8).sum()),
        float((py_runs >= 12).sum()),
        float(is_py.mean()),
        float(tail.mean()),
        float(np.isin(a[-100:], (3,)).mean()),   # U content of the last 100 nt
    ]


# A short degenerate motif occurs often by chance, so its raw count over a 300
# to 1000 nt element is largely a length proxy. Two corrections apply. Families
# whose effect is known to saturate are counted as presence: Yang et al.,
# Cell Research 27:626-641 2017, the paper that established m6A-driven circRNA
# translation, found one m6A site sufficient to drive initiation and two sites
# giving similar efficiency. Families short enough to be chance-frequent are
# capped rather than counted.
SATURATING = {"rrach"}
CAP = {"ptb_ucuu": 4, "polyc": 3, "are": 4, "pcbp": 4, "la_urich": 4,
       "sr_like": 4, "polypu": 4, "start_near": 2}


def itaf_motif_counts(seqs, per_kb=True, saturate=True) -> np.ndarray:
    """Counts of curated ITAF-binding motifs, the drivers of cell-type differences.

    The three channels are the same reporter in three cell types, so block 4
    asks which element is relatively better where. The published mechanism for
    that is differing abundance of IRES trans-acting factors between cell types,
    which makes the presence of their binding motifs the natural feature for the
    differential rather than for the level. No mechanistic account of
    cell-type-dependent circRNA IRES activity exists in the literature, so this
    block encodes a plausible mechanism, not an established one.

    saturate: count families whose effect is known to saturate as presence and
        cap the chance-frequent short families, so the column is not a disguised
        length feature.
    """
    rows = []
    for s in seqs:
        t = s.upper().replace("U", "T")
        row = []
        for name, motifs in ITAF_MOTIFS.items():
            c = float(sum(_count_overlapping(t, m) for m in motifs))
            if saturate and name in SATURATING:
                row.append(float(c > 0))
                continue
            if saturate and name in CAP:
                c = min(c, CAP[name])
            row.append(c * (1000.0 / max(len(t), 1)) if per_kb else c)
        rows.append(row)
    return np.asarray(rows, dtype=float)


def anchored_window_kmers(seqs, k=2, n_windows=None, window=20, step=10, anchor="3prime",
                          fractional=False, with_coverage="auto", warn_clipped=True) -> np.ndarray:
    """k-mer frequencies in windows measured from one end of the element.

    Absolute windows are the biologically motivated form. Weingarten-Gabbay et
    al. 2017 found positional k-mer counts in their best IRES model with peaks
    around 50 and 150 nt upstream of the start AUG, which are absolute
    distances: the element has to place the ribosome a fixed number of
    nucleotides from the start codon, not a fixed fraction of its own length.
    The default of three 50-nt windows covers exactly that 150-nt span.

    Clipping is the trap. On a sequence shorter than n_windows * window the far
    windows are partly or wholly empty, and an empty window is a block of zeros
    that silently encodes "shorter than this", so the feature smuggles in
    length. This task declares a 300-nt minimum, so a 150-nt span never clips
    here, but any proxy dataset with shorter inserts cannot test an
    absolute-distance feature fairly. Use fractional=True to compare across
    datasets of different length, and keep with_coverage so that whatever
    length information does enter is an explicit column rather than a hidden
    one.
    """
    step = window if step is None else step
    if n_windows is None:
        shortest = min((len(x) for x in seqs), default=window)
        n_windows = max(1, min(29, (shortest - window) // step + 1))
    span = window + (n_windows - 1) * step
    out, cov, n_clipped = [], [], 0
    for s in seqs:
        a = encode(s)
        L = len(a)
        if fractional:
            edges = np.linspace(0, L, n_windows + 1).astype(int)
        parts, covs = [], []
        for w in range(n_windows):
            if fractional:
                lo, hi = (edges[n_windows - w - 1], edges[n_windows - w]) if anchor == "3prime" \
                    else (edges[w], edges[w + 1])
            elif anchor == "3prime":
                hi = L - w * step
                lo = max(hi - window, 0)
                hi = max(hi, 0)
            else:
                lo = min(w * step, L)
                hi = min(lo + window, L)
            sub = a[lo:hi] if hi > lo else np.array([], dtype=np.int64)
            n = len(sub) - k + 1
            covs.append(max(n, 0) / max(window - k + 1, 1) if not fractional else 1.0)
            v = np.zeros(4 ** k)
            if n > 0:
                code = np.zeros(n, dtype=np.int64)
                for j in range(k):
                    code = code * 4 + sub[j:j + n]
                np.add.at(v, code, 1.0)
                v /= n
            parts.append(v)
        if not fractional and L < span:
            n_clipped += 1
        out.append(np.concatenate(parts))
        cov.append(covs)
    want_cov = (n_clipped > 0) if with_coverage == "auto" else bool(with_coverage)
    if warn_clipped and n_clipped:
        import warnings
        warnings.warn(
            f"anchored_window_kmers: {n_clipped} of {len(seqs)} sequences are shorter than the "
            f"{span} nt window span, so the empty windows encode length. Use fractional=True "
            f"to compare datasets of different length.", stacklevel=2)
    X = np.asarray(out, dtype=float)
    # coverage columns are constant, and so dead, unless something clipped
    if want_cov and not fractional:
        X = np.hstack([X, np.asarray(cov, dtype=float)])
    return X


def start_codon_context(seqs) -> np.ndarray:
    """Where AUG triplets sit, especially near the 3' end, plus Kozak-like context."""
    rows = []
    for s in seqs:
        t = s.upper().replace("U", "T")
        L = max(len(t), 1)
        pos = [i for i in range(len(t) - 2) if t[i:i + 3] == "ATG"]
        last = (L - pos[-1]) / L if pos else 1.0
        rows.append([len(pos) * 1000.0 / L, last,
                     float(any(L - p < 50 for p in pos)),
                     float(_count_overlapping(t, "GCCACC"))])
    return np.asarray(rows, dtype=float)


def ires_core_matrix(seqs) -> np.ndarray:
    """Composition core: no positional windows. The cheapest defensible block.

    Approach X measured GC content alone at 4.68 against 4.12 for a tuned
    4-mer ridge and 3.30 for the windowed block on real 174-nt data, at one
    seed over three cells. If that holds, the positional windows are not
    earning their dimensions there, and a composition core is the thing to beat.
    """
    return np.hstack([
        composition_descriptors(seqs),
        np.asarray([pyrimidine_tracts(s) for s in seqs], dtype=float),
        itaf_motif_counts(seqs),
        start_codon_context(seqs),
    ])


def anchored_window_count(min_len: int, window: int = 20, step: int = 10,
                          cap: int = 29) -> int:
    """The declared function: how many windows a library of this minimum length gets.

    This is the whole of the length dependence, written down once so no consumer
    has to discover it. Three threads have hit this featuriser's width -- 83
    hard-coded, 86 reported, 403 against 499 -- and every one of those was a
    probe on a library with a different minimum length, not a change in the code.
    """
    return max(1, min(cap, (int(min_len) - window) // step + 1))


def anchored_window_layout(n_windows: int, k: int = 2, with_coverage: bool = False):
    """Column names for the anchored block, 3' end first."""
    import itertools
    alphabet = "ACGT"
    kmers = ["".join(t) for t in itertools.product(alphabet, repeat=k)]
    names = [f"win{w}_{m}" for w in range(n_windows) for m in kmers]
    if with_coverage:
        names += [f"win{w}_coverage" for w in range(n_windows)]
    return names


def ires_lowdim_layout(seqs=None, n_windows=None, window: int = 20, step: int = 10,
                       windows: bool = True, min_len: int | None = None):
    """Named column layout for `ires_lowdim_matrix`: slice by name, not by position.

    **Probing the width is not enough.** A branch that probes on a short library
    gets a narrower matrix and every positional slice it then takes is
    misaligned, which is how a plausible number comes out of a shifted matrix
    with nothing failing. Slicing by name removes the class rather than guarding
    it.

        lay = ires_lowdim_layout(seqs)
        X = ires_lowdim_matrix(seqs)
        core = X[:, lay["blocks"]["core"][0]:lay["blocks"]["core"][1]]

    Pass `seqs` or `min_len`; `min_len` lets a consumer state the library it
    expects and get an error from `check_layout` if the data disagrees.
    """
    if n_windows is None:
        if min_len is None:
            if seqs is None:
                raise ValueError("pass seqs, n_windows or min_len")
            min_len = min(len(x) for x in seqs)
        n_windows = anchored_window_count(min_len, window, step)
    if not windows:
        core = ires_core_layout()
        return {"n_windows": 0, "width": len(core), "names": core,
                "blocks": {"core": (0, len(core))}}
    anc = anchored_window_layout(n_windows, k=2)
    core = ires_core_layout()
    return {"n_windows": int(n_windows), "width": len(anc) + len(core),
            "names": anc + core,
            "blocks": {"anchored": (0, len(anc)),
                       "core": (len(anc), len(anc) + len(core))}}


def ires_core_layout():
    """Column names for the 35-column composition core, probed rather than listed."""
    probe = ["ACGT" * 80]
    widths = [("comp", composition_descriptors(probe).shape[1]),
              ("itaf", itaf_motif_counts(probe).shape[1]),
              ("start", start_codon_context(probe).shape[1])]
    total = ires_core_matrix(probe).shape[1]
    names = []
    for blk, w in widths:
        names += [f"{blk}{i}" for i in range(w)]
    # whatever the core adds beyond those three blocks, named positionally and
    # counted, so the layout always matches the matrix it describes
    names += [f"core{i}" for i in range(total - len(names))]
    return names


def check_layout(X, layout, name="matrix"):
    """Raise unless a matrix matches the layout a consumer expected.

    Call this immediately after building features and before any column slice.
    One line, and it converts the entire class of silent misalignment into an
    error at the top of the run.
    """
    import numpy as _np
    got = int(_np.asarray(X).shape[1])
    if got != layout["width"]:
        raise ValueError(
            f"{name} has {got} columns but the layout expects {layout['width']} "
            f"({layout['n_windows']} anchored windows). The window count is a "
            f"function of the SHORTEST sequence -- see anchored_window_count -- so "
            f"this usually means the layout was probed on a different library than "
            f"the matrix was built from. Never slice by position across that gap")
    return True


def ires_lowdim_matrix(seqs, n_windows=None, window=20, step=10, windows=True) -> np.ndarray:
    """Low-dimensional feature block, the recommended default.

    A complete sweep on real circular-reporter IRES data (GEO GSE178718,
    40,855 oligos subsampled to n = 1686 with group-disjoint folds over shared
    25-mer clusters) ranked feature sets monotonically against dimensionality:
    3'-anchored window dinucleotides beat composition descriptors beat curated
    motifs beat k-mer k=4 beat k=5 beat k=6.

    PROVISIONAL. This default has now been set twice on evidence that moved
    under per-model tuning, and approach X's latest real-data cells put this
    block at 3.30 against 4.68 for GC content alone, at one seed over three
    cells. Their 54-cell sweep settles it. Until then, run `ires_core_matrix`
    and `kmer_matrix` alongside this and let the data choose; `windows=False`
    gives the composition core directly.

    At 29 windows the positional block alone is 464 columns, so this matrix is
    about 500 dimensions rather than the 83 it started at. Approach X ranked
    feature sets by dimensionality, and raising the window count spends
    dimensionality to buy resolution the literature says is real. Both cannot
    be right.

    Do not read that as licence to drop global k-mers. Gritsenko et al. 2017,
    the one directly relevant published model, found positional features beating
    global ones in every sequence group but took a combination of global and
    positional counts as its best model, and approach E measured a tuned ridge
    on this block at 2.8 against 27.0 for a tuned 4-mer ridge on a
    composition-driven regime. Run both.

    Caveat carried from that sweep: its inserts are 174 nt where ours are 300
    to 1000, and k-mer counts are far sparser at 174 nt than at 650 nt, so part
    of the k-mer penalty may be a length artefact rather than a property of the
    featuriser. The direction is likely to hold because the dimension-to-sample
    ratio is what hurts, but the size of the gap is not transferable.
    """
    if not windows:
        return ires_core_matrix(seqs)
    return np.hstack([
        anchored_window_kmers(seqs, k=2, n_windows=n_windows, window=window, step=step),
        ires_core_matrix(seqs),
    ])


def ires_matrix(seqs, ks=(1, 2, 3, 4), anchored=True) -> np.ndarray:
    """Low-dimensional blocks with a global k-mer block bolted on.

    Kept for comparability with numbers already reported. Prefer
    `ires_lowdim_matrix`: the k-mer block is 343 of these 464 dimensions and
    scored worse than any low-dimensional block on real data.
    """
    blocks = [kmer_matrix(seqs, ks=ks, with_length=True),
              composition_descriptors(seqs),
              np.asarray([pyrimidine_tracts(s) for s in seqs], dtype=float),
              itaf_motif_counts(seqs),
              start_codon_context(seqs)]
    if anchored:
        blocks.append(anchored_window_kmers(seqs, k=2, n_windows=6, window=50))
    return np.hstack(blocks)
